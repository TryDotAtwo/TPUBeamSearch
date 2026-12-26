import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_stream3_admission import (
    pallas_stream3_has_writable_buffer,
    pallas_stream3_reserve_writable_buffer,
)


def test_stream3_threshold_capture_uses_vector_vmem_output():
    from tpu_beam_search.beam_stream3_preflight import _capture_threshold
    a = np.zeros((2,128),np.uint32)
    b = np.zeros_like(a)
    active = np.zeros((1,128),np.uint32)
    a[0,0],a[1,0] = 23,1
    result = _capture_threshold(*map(jnp.asarray,(a,b,active)),interpret=True)
    assert result.shape == (1,)
    assert int(result[0]) == 23

    traced = jax.make_jaxpr(lambda aa,bb,index: _capture_threshold(
        aa,bb,index,interpret=True))(
            jnp.asarray(a),jnp.asarray(b),jnp.asarray(active))
    calls = [eq for eq in traced.jaxpr.eqns if eq.primitive.name == 'pallas_call']
    assert len(calls) == 1
    assert calls[0].params['out_avals'][0].shape == (1,128)


def test_round_admission_requires_one_full_idle_sibling_per_shard():
    controls = np.zeros((2,8,128),np.uint32)
    controls[0,0,0] = 64       # A has exactly 192 free.
    controls[0,5,0] = 1        # B is processing.
    controls[1,1,0] = 64       # B has exactly 192 free.
    controls[1,4,0] = 1        # A is processing.
    got = pallas_stream3_has_writable_buffer(
        jnp.asarray(controls),capacity=256,required=192,interpret=True)
    assert int(got[0,0]) == 1

    controls[1,1,0] = 65       # One shard now misses the full-round bound.
    got = pallas_stream3_has_writable_buffer(
        jnp.asarray(controls),capacity=256,required=192,interpret=True)
    assert int(got[0,0]) == 0


def test_round_admission_rejects_busy_full_or_fatal_shards():
    controls = np.zeros((1,8,128),np.uint32)
    controls[0,0,0] = controls[0,1,0] = 256
    assert int(pallas_stream3_has_writable_buffer(
        jnp.asarray(controls),capacity=256,required=1,interpret=True)[0,0]) == 0
    controls[0,0,0] = 0
    controls[0,4,0] = controls[0,5,0] = 1
    assert int(pallas_stream3_has_writable_buffer(
        jnp.asarray(controls),capacity=256,required=1,interpret=True)[0,0]) == 0
    controls[0,4,0] = controls[0,5,0] = 0
    controls[0,7,0] = 1
    assert int(pallas_stream3_has_writable_buffer(
        jnp.asarray(controls),capacity=256,required=1,interpret=True)[0,0]) == 0


def test_round_reservation_pins_same_writable_bank_for_local_and_remote_collects():
    controls = np.zeros((2,8,128),np.uint32)
    controls[0,0,0] = 64
    controls[0,5,0] = 1   # Current B is busy; reserve A.
    controls[0,6,0] = 1
    controls[1,1,0] = 64
    controls[1,6,0] = 1   # Current B fits; keep it.
    reserved,fit = pallas_stream3_reserve_writable_buffer(
        jnp.asarray(controls),capacity=256,required=192,interpret=True)
    assert int(fit[0,0]) == 1
    np.testing.assert_array_equal(np.asarray(reserved)[:,6,0],[0,1])
    np.testing.assert_array_equal(np.asarray(reserved)[:,:6],controls[:,:6])
    np.testing.assert_array_equal(np.asarray(reserved)[:,7],controls[:,7])


@pytest.mark.parametrize('case', [
    'current-bank', 's4-claim', 'cap-plus-one', 'exhausted-source', 'outbound-only',
])
def test_multirank_round_keeps_current_bank_and_commits_only_accepted_groups(monkeypatch, case):
    from types import SimpleNamespace

    from test_beam_hash import oracle
    from tpu_beam_search import (
        beam_external_sort, beam_remote_exchange, beam_runner,
        beam_s4_s5_service, beam_s5_request, beam_stream3_preflight,
    )
    from tpu_beam_search.beam_types import pack_candidates

    capacity, receive_capacity, used_a = 128, 32, 80
    ranks = 4
    overflow = case == 'cap-plus-one'
    outbound_only = case == 'outbound-only'
    exhausted = case == 'exhausted-source'
    local_size = 0 if outbound_only or exhausted else 2
    owner_hashes = [i for i in range(256) if oracle(i, 0, 0x243f6a8885a308d3) % ranks == 0]
    source_hashes = ([i for i in range(16) if oracle(i, 0, 0x243f6a8885a308d3) % ranks == 1][:2]
                     if outbound_only else owner_hashes[:2])
    local = pack_candidates(source_hashes, [2**32 + 7, 9], [3, 1], [4, 2],
                            capacity=capacity)
    peer_sizes = [16, 0, 16 + int(overflow)]
    peers = []
    base = 2
    for source, size in enumerate(peer_sizes, start=1):
        peers.append(pack_candidates(owner_hashes[base:base + size], range(base, base + size),
                                     [2] * size, [(source << 16) | 9] * size,
                                     capacity=capacity))
        base += size
    directories = np.zeros((ranks - 1, 128), np.uint32)
    directories[:, 0] = directories[:, 1] = peer_sizes
    peers_device, peer_dirs = jnp.asarray(peers), jnp.asarray(directories)

    # Replace ICI with these counted peer snapshots while retaining the ordinary
    # round driver, local packing, collector transaction, and S4 service.
    local_mesh = SimpleNamespace(size=1)
    for module, name in (
        (beam_stream3_preflight, 'make_s5_request_call'),
        (beam_stream3_preflight, 'make_s5_histogram_call'),
        (beam_s4_s5_service, 'make_s5_request_call'),
        (beam_s5_request, 'make_s5_request_call'),
    ):
        factory = getattr(module, name)
        monkeypatch.setattr(module, name, lambda mesh, _factory=factory, **kwargs:
                            _factory(local_mesh, **kwargs))
    exact_threshold = beam_stream3_preflight.distributed_exact_threshold
    monkeypatch.setattr(beam_stream3_preflight, 'distributed_exact_threshold',
        lambda histogram, beam, prior, *, bins, ranks:
            exact_threshold(histogram, beam, prior, bins=bins, ranks=1))

    make_collect = beam_runner.make_stream3_collect_call
    pack = beam_external_sort.pack_stream3_shard_directory
    collect_groups = beam_remote_exchange._collect_stream3_groups

    def receive(wire, wire_counts, neutral, send_controls):
        np.testing.assert_array_equal(wire_counts[:, 0], [2 * int(outbound_only), 0, 0])
        return peers_device, peer_dirs

    monkeypatch.setattr(beam_remote_exchange, '_make_received_segments_call',
                        lambda *args, **kwargs: receive)
    monkeypatch.setattr(beam_external_sort, 'pack_stream3_shard_directory',
                        lambda *args, local_rank, **kwargs:
                        pack(*args, local_rank=0, interpret=True, **kwargs))
    monkeypatch.setattr(beam_remote_exchange, '_collect_stream3_groups',
                        lambda *args, **kwargs: collect_groups(*args, interpret=True, **kwargs))
    monkeypatch.setattr(beam_runner, 'make_stream3_collect_call',
                        lambda mesh, *, interpret, **kwargs:
                        make_collect(mesh, interpret=False, **kwargs))
    bank_a = pack_candidates(range(1000, 1000 + used_a), range(used_a), [4] * used_a,
                             [0] * used_a, capacity=capacity)[None]
    bank_b = np.full_like(bank_a, 29)
    controls = np.zeros((1, 8, 128), np.uint32)
    controls[0, 0, 0] = used_a
    histogram = jnp.zeros((2, 128), jnp.uint32)
    version = jnp.zeros((1, 128), jnp.uint32)
    round_state = beam_runner.StreamRoundState(
        jnp.asarray(bank_a), jnp.asarray(bank_b), jnp.asarray(controls),
        histogram.at[0, 4].set(used_a), histogram, version, jnp.zeros((4, 128), jnp.uint32),
        histogram, histogram, version)
    ready_watermark = 120 if case == 'current-bank' else used_a + local_size
    round_call = beam_runner.make_stream_round_call(
        SimpleNamespace(size=ranks), bins=8, period=8,
        clean_ready_threshold=ready_watermark, dirty_trigger=64, max_live_candidates=32,
        receive_capacity=receive_capacity, bank_capacity=capacity, interpret=True)

    neutral = jnp.asarray(pack_candidates([], [], [], [], capacity=capacity))
    lanes = jnp.arange(capacity, dtype=jnp.uint32)[None]
    valid_mask = (lanes < (0 if exhausted else 2)).astype(jnp.uint32)
    landed, error, jobs = round_call(
        round_state, jnp.asarray(local), lanes, jnp.asarray([capacity], dtype=jnp.uint32),
        histogram.at[0, 0].set(120), jnp.zeros((1,), jnp.uint32), neutral, valid_mask=valid_mask)

    expected_a, expected_b, expected_controls = bank_a.copy(), bank_b.copy(), controls.copy()
    expected_jobs = int(case in ('s4-claim', 'outbound-only'))
    if overflow:
        expected_controls[0, 7, 0] = 1
    else:
        received = np.concatenate([rows[:, :size]
                                   for rows, size in zip(peers, peer_sizes, strict=True)], axis=1)
        if expected_jobs:
            expected_a[0, :, :local_size] = local[:, :local_size]
            expected_a[0, :, local_size:used_a + local_size] = bank_a[0, :, :used_a]
            expected_b[0, :, :receive_capacity] = received
            expected_controls[0, [0, 3, 6], 0] = [used_a + local_size, receive_capacity, 1]
        else:
            end_local = used_a + local_size
            expected_a[0, :, used_a:end_local] = local[:, :local_size]
            expected_a[0, :, end_local:end_local + receive_capacity] = received
            expected_controls[0, 2, 0] = local_size + receive_capacity
    assert int(error[0, 0]) == int(overflow)
    assert int(landed.epoch[0, 0]) == expected_jobs
    np.testing.assert_array_equal(jobs[0, :, 0], [expected_jobs, 0])
    np.testing.assert_array_equal(landed.a, expected_a)
    np.testing.assert_array_equal(landed.b, expected_b)
    np.testing.assert_array_equal(landed.controls, expected_controls)


@pytest.mark.parametrize(('compact_histograms', 'shards'), [(False, 1), (True, 1), (True, 127)])
def test_request2_exact_union_update_drains_clean_banks_then_reserves_room(compact_histograms, shards):
    from types import SimpleNamespace
    from tpu_beam_search.beam_runner import StreamRoundState
    from tpu_beam_search.beam_types import pack_candidates
    from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call
    from tpu_beam_search.beam_collector import pallas_collect,pallas_collect_segments

    scores_a = [0]*200+[7]*56
    bank_a = pack_candidates(range(256),range(256),scores_a,[0]*256,capacity=256)
    bank_b = pack_candidates(range(256,512),range(256,512),[7]*256,[0]*256,capacity=256)
    a = jnp.zeros((shards, 8, 256), jnp.uint32).at[-1].set(bank_a)
    b = jnp.zeros_like(a).at[-1].set(bank_b)
    controls = np.zeros((shards,8,128),np.uint32)
    controls[-1,0,0] = controls[-1,1,0] = 256
    hist = jnp.zeros((2 * shards,384 if compact_histograms else 128),jnp.uint32)
    versions = jnp.zeros((1,256 if shards > 64 else 128),jnp.uint32)
    state = StreamRoundState(
        a,b,jnp.asarray(controls),hist,hist,versions,
        jnp.zeros((4,128),jnp.uint32),jnp.zeros((2,128),jnp.uint32),
        jnp.zeros((2,128),jnp.uint32),jnp.zeros((1,128),jnp.uint32))
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(200)
    preflight = make_stream3_preflight_call(
        SimpleNamespace(size=1),bins=8,candidate_capacity=128,
        receive_capacity=128,clean_ready_threshold=240,dirty_trigger=64,
        compact_histograms=compact_histograms,interpret=True,shard_count=shards)

    updated,admitted,error = preflight(state,beam)

    assert int(admitted) == 1
    assert int(error[0,0]) == 0
    np.testing.assert_array_equal(np.asarray(updated.controls[-1,:2,0]),[200,0])
    assert not np.any(np.asarray(updated.controls[:-1, :6, 0]))
    # A has only 56 free entries; local plus incoming (256 total) is pinned to B.
    assert int(updated.controls[-1,6,0]) == 1
    np.testing.assert_array_equal(np.asarray(updated.threshold_b)[:,0],[0,1])

    local = jnp.asarray(pack_candidates(range(1000,1064),range(64),[1]*64,
                                        [0]*64,capacity=128))
    local_count = jnp.zeros((1,128),jnp.uint32).at[0,0].set(64)
    a,b,controls,_ = pallas_collect(
        updated.a[-1:],updated.b[-1:],local,updated.controls[-1:],local_count,interpret=True)
    remote = jnp.asarray(pack_candidates(range(2000,2128),range(128),[2]*128,
                                         [1]*128,capacity=128))[None]
    remote_count = jnp.zeros((1,128),jnp.uint32).at[0,0].set(128)
    a,b,controls,remote_error = pallas_collect_segments(
        a,b,remote,remote_count,controls,max_total_count=128,interpret=True)
    assert int(remote_error[0,0]) == 0
    np.testing.assert_array_equal(np.asarray(controls[0,:4,0]),[200,0,0,192])
    assert int(controls[0,6,0]) == 1


def test_request2_retry_stays_fatal_when_exact_threshold_cannot_free_room():
    from types import SimpleNamespace
    from tpu_beam_search.beam_runner import StreamRoundState
    from tpu_beam_search.beam_types import pack_candidates
    from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call

    bank_a = pack_candidates(range(256),range(256),[0]*256,[0]*256,capacity=256)
    bank_b = pack_candidates(range(256,512),range(256,512),[0]*256,[0]*256,capacity=256)
    a,b = jnp.asarray(bank_a[None]),jnp.asarray(bank_b[None])
    controls = np.zeros((1,8,128),np.uint32)
    controls[0,0,0] = controls[0,1,0] = 256
    hist = jnp.zeros((2,128),jnp.uint32)
    state = StreamRoundState(
        a,b,jnp.asarray(controls),hist,hist,jnp.zeros((1,128),jnp.uint32),
        jnp.zeros((4,128),jnp.uint32),jnp.zeros((2,128),jnp.uint32),
        jnp.zeros((2,128),jnp.uint32),jnp.zeros((1,128),jnp.uint32))
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(512)
    preflight = make_stream3_preflight_call(
        SimpleNamespace(size=1),bins=8,candidate_capacity=128,
        receive_capacity=128,clean_ready_threshold=240,dirty_trigger=64,
        interpret=True)

    updated,admitted,error = preflight(state,beam)

    assert int(admitted) == 0
    assert int(error[0,0]) == 1
    np.testing.assert_array_equal(np.asarray(updated.controls[0,:2,0]),[256,256])
    assert int(updated.controls[0,7,0]) == 1
    np.testing.assert_array_equal(np.asarray(updated.threshold_b)[:,0],[0,1])


@pytest.mark.parametrize(("shards", "capacity", "live"), [(1, 128, 32), (2, 256, 96)])
def test_request2_on_one_rank_uses_the_other_ranks_exact_winners(monkeypatch, shards, capacity, live):
    from tpu_beam_search import beam_histogram_snapshot as snapshot
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_runner import StreamRoundState
    from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call
    from tpu_beam_search.beam_types import pack_candidates

    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('requires two CPU ranks to exercise the pressure collectives')
    mesh = Mesh(np.asarray(devices), ('core',))

    # The first shape cannot stage a full A/B pair. In the second shape
    # 128+128 just fits the 256-row score prefix, but neither sibling has
    # room for the 96+96 reservation. Exercise the ordinary policy.
    monkeypatch.delenv('TPUBS_EXPERIMENTAL_PRESSURE_CDF', raising=False)
    monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_UNION', raising=False)
    direct = snapshot.distributed_exact_score_threshold
    observed = []

    def select(indices, *args, **kwargs):
        jax.debug.callback(lambda n: observed.append(int(n)), indices.size)
        return direct(indices, *args, **kwargs)

    monkeypatch.setattr(snapshot, 'distributed_exact_score_threshold', select)

    def bank(hashes, scores):
        return pack_candidates(hashes, range(len(hashes)), scores,
                               [0] * len(hashes), capacity=capacity)

    # Only rank 0 needs pressure. Its two full siblings share every hash;
    # the 11th exact winner comes from the next score stripe on rank 1.
    a = np.stack((bank(range(128), [17] * 10 + [500] * 118),
                  bank(range(1000, 1006), [389] * 3 + [510] * 3)))[:, None]
    b = np.stack((bank(range(128), [501] * 128), bank([], [])))[:, None]
    if shards == 2:
        empty = np.stack([bank([], [])] * 2)[:, None]
        a, b = (np.concatenate((x, empty), axis=1) for x in (a, b))
    controls = np.zeros((2, shards, 8, 128), np.uint32)
    controls[:, 0, :2, 0] = [[128, 128], [6, 0]]
    controls[1, 0, 6, 0] = 1
    hist = np.zeros((2, 2 * shards, capacity + 128), np.uint32)
    version = np.zeros((2, 1, 128), np.uint32)
    threshold = np.zeros((2, 2, 128), np.uint32)
    state = StreamRoundState(a, b, controls, hist, hist, version,
                             np.zeros((2, 4, 128), np.uint32), threshold, threshold, version)
    beam = np.zeros((2, 128), np.uint32)
    beam[0, 0] = 11
    preflight = make_stream3_preflight_call(
        mesh, bins=513, candidate_capacity=128, receive_capacity=live,
        max_live_candidates=live, clean_ready_threshold=120, dirty_trigger=64,
        bank_capacity=capacity, shard_count=shards, compact_histograms=True,
        pin_write_buffer=False, interpret=True)

    def local(state, beam):
        updated, admitted, error = preflight(jax.tree.map(lambda x: x[0], state), beam)
        return jax.tree.map(lambda x: x[None], (updated, admitted, error))

    run = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(P('core'), P()),
                                out_specs=(P('core'), P('core'), P('core')), check_vma=False))
    updated, admitted, error = run(state, beam)
    np.testing.assert_array_equal(admitted, [1, 1])
    assert not np.asarray(error).any()
    jax.effects_barrier()
    assert bool(observed) == (shards == 2)
    np.testing.assert_array_equal(updated.threshold_b[:, :, 0], [[389, 1], [389, 1]])
    np.testing.assert_array_equal(updated.controls[:, 0, :2, 0], [[10, 0], [3, 0]])
    np.testing.assert_array_equal(updated.controls[:, 0, 6, 0], [0, 1])


@pytest.mark.parametrize('compact_histograms', [False, True])
def test_due_periodic_threshold_is_published_before_s3_reservation(compact_histograms):
    from types import SimpleNamespace
    from tpu_beam_search.beam_runner import StreamRoundState
    from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call

    a = jnp.zeros((1,8,256),jnp.uint32).at[:,6].set(0xffffffff)
    b = jnp.zeros_like(a).at[:,6].set(0xffffffff)
    controls = np.zeros((1,8,128),np.uint32)
    controls[0,0,0] = 256
    if compact_histograms:
        hist_a = jnp.zeros((2,384),jnp.uint32).at[0,10:20].set(1).at[0,256].set(20)
    else:
        hist_a = jnp.zeros((2,128),jnp.uint32).at[0,0].set(10).at[0,1].set(10)
    hist_b = jnp.zeros_like(hist_a)
    epoch = jnp.zeros((4,128),jnp.uint32).at[0,0].set(1)
    state = StreamRoundState(
        a,b,jnp.asarray(controls),hist_a,hist_b,jnp.zeros((1,128),jnp.uint32),
        epoch,jnp.zeros((2,128),jnp.uint32),jnp.zeros((2,128),jnp.uint32),
        jnp.zeros((1,128),jnp.uint32))
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(15)
    preflight = make_stream3_preflight_call(
        SimpleNamespace(size=1),bins=8,candidate_capacity=128,
        receive_capacity=0,clean_ready_threshold=240,dirty_trigger=64,
        period=1,compact_histograms=compact_histograms,interpret=True)

    updated,admitted,error = preflight(state,beam)

    assert int(admitted) == 1
    assert int(error[0,0]) == 0
    np.testing.assert_array_equal(np.asarray(updated.threshold_active)[:,0],[1])
    np.testing.assert_array_equal(np.asarray(updated.threshold_b)[:,0],[1,1])
    np.testing.assert_array_equal(np.asarray(updated.controls[0,6,0]),[1])
    np.testing.assert_array_equal(np.asarray(updated.epoch[:2,0]),[0,1])


def test_request2_batches_alternating_dirty_siblings(monkeypatch):
    from jax.experimental.pallas import tpu as pltpu

    from tpu_beam_search import beam_stream3_preflight as preflight
    from tpu_beam_search.beam_runner import StreamRoundState
    from tpu_beam_search.beam_types import pack_candidates

    capacity = 512
    dirty_slots = (0, 1, 0, 1)
    parents = [0x100000000 + i for i in range(131)]
    clean_hashes = list(range(128))
    dirty = pack_candidates(clean_hashes + [127, 129, 130], parents,
                            [3] * 128 + [1, 2, 15], [4] * 131, capacity=capacity)
    idle = pack_candidates([500], [16], [2], [1], capacity=capacity)
    banks = np.stack([np.stack([dirty if side == slot else idle for slot in dirty_slots])
                      for side in (0, 1)])
    controls = np.zeros((4, 8, 128), np.uint32)
    controls[:, :2, 0] = 1
    controls[np.arange(4), dirty_slots, 0] = 128
    controls[np.arange(4), np.asarray(dirty_slots) + 2, 0] = 3
    hist = np.zeros((8, capacity + 128), np.uint32)
    versions = np.zeros((1, 128), np.uint32)
    epoch, threshold = np.zeros((4, 128), np.uint32), np.zeros((2, 128), np.uint32)
    state = StreamRoundState(*map(jnp.asarray, (*banks, controls, hist, hist.copy(),
                                               versions, epoch, threshold, threshold, versions)))

    batches = []
    prepare = preflight._prepare_s4_batch_updates

    def observe(controls, versions, epoch, shard_ids, slots, *args, **kwargs):
        jax.debug.callback(lambda value: batches.append(tuple(map(int, value))), slots)
        return prepare(controls, versions, epoch, shard_ids, slots, *args, **kwargs)

    monkeypatch.setattr(preflight, '_prepare_s4_batch_updates', observe)
    result, error = preflight._drain_pair_buffers(
        state, jnp.asarray([7], jnp.uint32), bins=16, clean_ready_threshold=500,
        dirty_trigger=1, mode='dirty', canonical_bank_tail=True, compact_histograms=True,
        interpret=pltpu.InterpretParams(detect_races=True))
    jax.block_until_ready(result)
    jax.effects_barrier()

    assert batches == [dirty_slots]
    assert int(error[0, 0]) == 0
    assert int(result.epoch[0, 0]) == 4
    expected = pack_candidates(clean_hashes + [129], parents[:127] + parents[128:130],
                               [3] * 127 + [1, 2], [4] * 129, capacity=capacity)
    for shard, slot in enumerate(dirty_slots):
        occupied = 2 * shard + slot
        assert int(result.controls[shard, slot, 0]) == 129
        assert int(result.controls[shard, slot + 2, 0]) == 0
        np.testing.assert_array_equal((result.a, result.b)[slot][shard], expected)
        np.testing.assert_array_equal((result.a, result.b)[slot ^ 1][shard], idle)
        assert int(result.hist_active[0, occupied]) == 1
        assert int(result.hist_active[0, occupied ^ 1]) == 0
        np.testing.assert_array_equal(result.hist_b[occupied, :129], [1, 2] + [3] * 127)


def test_final_threshold_flush_forces_exact_ab_refresh_without_reservation(monkeypatch):
    from types import SimpleNamespace
    from tpu_beam_search import beam_s4_commit
    from tpu_beam_search.beam_runner import StreamRoundState, make_stream_round_call
    from tpu_beam_search.beam_types import pack_candidates

    capacity = 512
    bank_a = pack_candidates(range(256), range(256), [0]*200+[7]*56,
                             [0]*256, capacity=capacity)
    bank_b = pack_candidates(range(256,512), range(256,512), [7]*256,
                             [0]*256, capacity=capacity)
    controls = np.zeros((1,8,128), np.uint32)
    controls[0,:4,0] = [128,128,128,128]
    hist = jnp.zeros((2,capacity + 128), jnp.uint32)
    state = StreamRoundState(
        jnp.asarray(bank_a[None]), jnp.asarray(bank_b[None]),
        jnp.asarray(controls), hist, hist, jnp.zeros((1,128),jnp.uint32),
        jnp.zeros((4,128),jnp.uint32), jnp.zeros((2,128),jnp.uint32),
        jnp.zeros((2,128),jnp.uint32), jnp.zeros((1,128),jnp.uint32))
    beam = jnp.zeros((2,128), jnp.uint32).at[0,0].set(200)
    committed_spans = []
    original_commit = beam_s4_commit.pallas_commit_s4

    def record_commit(resident, a, b, control, records, histogram, count, **kwargs):
        jax.debug.callback(lambda _: committed_spans.append(records.shape[1]), count)
        return original_commit(resident, a, b, control, records, histogram, count, **kwargs)

    monkeypatch.setattr(beam_s4_commit, 'pallas_commit_s4', record_commit)
    round_call = make_stream_round_call(
        SimpleNamespace(size=1), bins=8, period=8,
        clean_ready_threshold=240, dirty_trigger=64,
        candidate_capacity=128, receive_capacity=0,
        canonical_bank_tail=True, compact_histograms=True, interpret=True)

    updated, error = round_call.flush_final_threshold(state, beam)

    assert int(error[0,0]) == 0
    np.testing.assert_array_equal(np.asarray(updated.threshold_active)[:,0], [1])
    np.testing.assert_array_equal(np.asarray(updated.threshold_b)[:,0], [0,1])
    # The exact flush prunes both A/B siblings to the final beam threshold.
    np.testing.assert_array_equal(np.asarray(updated.controls[0,:2,0]), [200,0])
    # Finalization must leave both buffers unreserved and quiescent for selection.
    np.testing.assert_array_equal(np.asarray(updated.controls[0,4:7,0]), [0,0,0])
    score_rows = np.where(np.asarray(updated.hist_active[0,:2,None]) == 0,
                          np.asarray(updated.hist_a), np.asarray(updated.hist_b))
    np.testing.assert_array_equal(score_rows[:,capacity], [200,0])
    neutral = pack_candidates([], [], [], [], capacity=capacity)
    np.testing.assert_array_equal(updated.a[0, :, :200], bank_a[:, :200])
    np.testing.assert_array_equal(updated.a[0, :, 200:], neutral[:, 200:])
    np.testing.assert_array_equal(updated.b[0], neutral)
    jax.effects_barrier()
    # Dirty and clean drains each commit two siblings without the neutral tail.
    assert committed_spans == [256,256,256,256]
