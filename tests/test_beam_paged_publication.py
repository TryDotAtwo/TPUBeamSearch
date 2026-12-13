import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from tpu_beam_search.beam_cube555_frontier_codec import prepare_cube555_frontier_codec
from tpu_beam_search.beam_paged_publication import (
    make_initial_paged_depth,
    publish_paged_depth,
    recover_paged_depth,
)


@pytest.mark.parametrize('disk', [False, True])
@pytest.mark.parametrize('compact', [False, True])
def test_paged_recovery_restores_cross_rank_moves_after_arena_deletion(monkeypatch, disk, compact, tmp_path):
    from dataclasses import replace

    from tpu_beam_search import beam_history, beam_paged_publication
    from tpu_beam_search.beam_history import RankHistoryStore, pack_final_history_word

    devices = jax.devices()[:2]
    if len(devices) < 2:
        pytest.skip('requires two local devices (CPU: --xla_force_host_platform_device_count=2)')
    mesh = Mesh(np.asarray(devices), ('core',))
    initial = np.arange(150, dtype=np.uint8)
    generators = np.tile(np.arange(150, dtype=np.int32), (3, 1))
    generators[0, [0, 1]] = (1, 0)
    generators[1, [1, 2]] = (2, 1)
    generators[2, [2, 3]] = (3, 2)
    codec = prepare_cube555_frontier_codec(generators, initial)
    history = RankHistoryStore(world_size=2, directory=tmp_path if disk else None)
    root = make_initial_paged_depth(initial, codec, mesh, 256, root_rank=1, history=history)
    with monkeypatch.context() as m:
        def failed_initialize(*args, **kwargs):
            def fail(*args, **kwargs):
                raise jax.errors.JaxRuntimeError('RESOURCE_EXHAUSTED: initializer HBM')
            return fail

        m.setattr(jax, 'jit', failed_initialize)
        with pytest.warns(RuntimeWarning, match='Uploading rank-local shards'):
            fallback = make_initial_paged_depth(initial, codec, mesh, 256, root_rank=1)
    for expected, actual in zip(root.storage, fallback.storage, strict=True):
        np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(root.read_rank(1, [0])[0], np.pad(initial, (0, 10)))
    assert root.read_rank(0, []).shape == (0, 160)
    with pytest.raises(IndexError, match='rank count'):
        root.read_rank(0, [0])

    # The packed arena is irrelevant to rollback. Publish production-shaped
    # checked history containing sources on both ranks and nonzero owners.
    first = np.zeros((2, 3, 256), dtype=np.uint32)
    first[0, 2, :2] = [(1 << 16) | 0, (1 << 16) | (1 << 8) | 1]
    first[1, 2, 0] = (1 << 16) | 2
    sharding = NamedSharding(mesh, P('core'))
    depth1 = publish_paged_depth(root, root.storage, [2, 1], jax.device_put(first, sharding))
    second = np.zeros_like(first)
    second[0, 2, 0] = (1 << 16) | 1
    second[1, 0, 0] = 1
    second[1, 2, :2] = [(1 << 8) | 2, 1]
    depth2 = publish_paged_depth(depth1, depth1.storage, [1, 2], jax.device_put(second, sharding))
    if compact:
        # Use the store's existing checked compact format for the same accepted
        # parent paths. The current paged writer itself retains the wide ABI.
        compact_history = RankHistoryStore(world_size=2, directory=tmp_path if disk else None)
        for depth, records, counts in ((0, first, [2, 1]), (1, second, [1, 2])):
            words = pack_final_history_word(records[:, 0], records[:, 2], world_size=2)
            by_rank = tuple(jax.device_put(words[rank:rank + 1], devices[rank]) for rank in range(2))
            compact_history = compact_history._stage_checked_device_layer(
                by_rank, target_counts=counts, depth=depth)
        depth2 = replace(depth2, history=compact_history)
    depth2.storage.arena.delete()

    def no_full_layer(*_):
        pytest.fail('recovery must not unpack or map entire canonical history layers')

    # One row per recovery batch distinguishes sparse backtracking from an
    # eager expansion of all ranks/layers, without a large test frontier.
    monkeypatch.setattr(beam_paged_publication, '_RECOVERY_ROWS', 1)
    monkeypatch.setattr(beam_history._PackedDeviceHistory, '__iter__', no_full_layer)
    monkeypatch.setattr(beam_history._DiskHistoryLayer, '__iter__', no_full_layer)
    read_many = RankHistoryStore.read_many
    queries = []

    def read_rows(store, rank, layer, indices):
        assert len(indices) <= 1
        queries.append((rank, layer, tuple(map(int, indices))))
        return read_many(store, rank, layer, indices)

    monkeypatch.setattr(RankHistoryStore, 'read_many', read_rows)

    recovered = recover_paged_depth(depth2, generators, mesh)
    assert recovered.depth == 2 and recovered.counts == (1, 2)
    assert recovered.history is depth2.history
    assert not recovered.storage.arena.is_deleted()
    expected0 = initial[generators[2]][generators[1]]
    expected1 = np.stack((initial[generators[1]][generators[2]], initial[generators[0]][generators[1]]))
    np.testing.assert_array_equal(recovered.read_rank(0, [0]), np.pad(expected0[None], ((0, 0), (0, 10))))
    np.testing.assert_array_equal(recovered.read_rank(1, [0, 1]), np.pad(expected1, ((0, 0), (0, 10))))
    assert queries == [(0, 1, (0,)), (1, 0, (0,)),
                       (1, 1, (0,)), (0, 0, (1,)),
                       (1, 1, (1,)), (0, 0, (0,))]
    if compact and disk:
        assert not list(compact_history.directory.rglob('*.wide'))
    if disk and not compact:
        assert sorted(path.stat().st_size for path in recovered.history.directory.glob('layer-*/rank-*')) == [5, 5, 10, 10]
        assert not list(recovered.history.directory.rglob('*.wide'))
    if compact and not disk:
        assert all(layer._host is None for layers in compact_history._layers for layer in layers)


@pytest.mark.parametrize('interrupted', [False, True], ids=['disk-full', 'interrupt'])
def test_paged_disk_failure_recovers_donated_arena_and_retries(tmp_path, monkeypatch, interrupted):
    import errno
    from types import SimpleNamespace

    import jax.numpy as jnp
    from tpu_beam_search import beam_history, beam_paged_publication
    from tpu_beam_search.beam_depth_driver import _finish_paged_beam_depth
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore, reconstruct_history

    devices = jax.devices('cpu')[:2]
    if len(devices) < 2:
        pytest.skip('requires two local CPU devices')
    mesh = Mesh(np.asarray(devices), ('core',))
    sharding = NamedSharding(mesh, P('core'))
    initial = np.arange(150, dtype=np.uint8)
    generators = np.tile(np.arange(150, dtype=np.int32), (3, 1))
    generators[0, [0, 1]] = (1, 0)
    generators[1, [1, 2]] = (2, 1)
    generators[2, [2, 3]] = (3, 2)
    codec = prepare_cube555_frontier_codec(generators, initial)
    history = RankHistoryStore(world_size=2, directory=tmp_path)
    root = make_initial_paged_depth(initial, codec, mesh, 128, root_rank=1, history=history)
    first = np.zeros((2, 3, 128), np.uint32)
    first[:, 2, 0] = [0x10100, 0x10001]
    depth1 = publish_paged_depth(root, root.storage, [1, 1], jax.device_put(first, sharding))
    current = recover_paged_depth(depth1, generators, mesh)
    accepted_files = {file: file.read_bytes() for file in history.directory.glob('layer-*/rank-*')}

    expected_before = np.broadcast_to(np.pad(initial, (0, 10)), (2, 160)).copy()
    expected_before[:, :4] = [[1, 0, 2, 3], [0, 2, 1, 3]]
    expected_after = np.broadcast_to(initial, (2, 150)).copy()
    expected_after[:, :4] = [[0, 2, 3, 1], [1, 2, 0, 3]]
    second = np.zeros_like(first)
    second[:, 2, 0] = [0x10002, 0x101]

    clear = jnp.zeros(2, dtype=jnp.bool_)
    targets = jnp.array([[1, 1]], dtype=jnp.uint32)
    controls = jnp.zeros((2, 1, 128), dtype=jnp.uint32)
    state = SimpleNamespace(streams=None, error=controls)
    calls = SimpleNamespace(mesh=mesh, world_size=2)

    def apply_paged(storage, *_):
        # Stand in for a successful donated device finalization. The driver
        # still writes the actual disk history and handles a post-donation error.
        left, right = (make_initial_paged_depth(row, codec, mesh, 128, root_rank=rank).storage
                       for rank, row in enumerate(expected_after))
        candidate = jax.tree.map(
            lambda l, r: jax.device_put(
                np.concatenate((np.asarray(l)[:1], np.asarray(r)[1:])), sharding),
            left, right)
        jax.tree.map(lambda value: value.delete(), storage)
        return candidate, jax.device_put(second, sharding), clear

    final = SimpleNamespace(
        prepare_paged=lambda *_: ((None,) * 5, targets, (None,) * 5),
        stage_paged=lambda *_: SimpleNamespace(error=clear),
        apply_paged=apply_paged)

    fsync = beam_history.os.fsync
    writes = 0
    recoveries = 0

    def observe_recovery(*args):
        nonlocal recoveries
        recoveries += 1
        return recover_paged_depth(*args)

    def fail_second_rank(fd):
        nonlocal writes
        writes += 1
        if writes == 2:
            if interrupted:
                raise KeyboardInterrupt('cancel history write')
            raise OSError(errno.ENOSPC, 'disk full')
        fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(beam_history.os, 'fsync', fail_second_rank)
        patch.setattr(beam_paged_publication, 'recover_paged_depth', observe_recovery)
        failure_type = KeyboardInterrupt if interrupted else OSError
        with pytest.raises(failure_type) as failed:
            _finish_paged_beam_depth(current, state, (), calls, final, generators, None,
                                    release_streams=False)
    assert writes == 2
    assert current.storage.arena.is_deleted()
    assert callable(failed.value.recover_accepted_depth)
    if interrupted:
        assert not hasattr(failed.value, 'recovered_depth') and recoveries == 0
        recovered = failed.value.recover_accepted_depth()
    else:
        assert failed.value.errno == errno.ENOSPC
        recovered = failed.value.recovered_depth
    assert recoveries == 1
    assert recovered.depth == 1 and recovered.counts == (1, 1)
    assert recovered.history is current.history
    assert {file: file.read_bytes() for file in history.directory.glob('layer-*/rank-*')} == accepted_files
    for rank, route in enumerate((0x10100, 0x10001)):
        assert recovered.history.read_entry(rank, 0, 0) == HistoryEntry(0, route)
        with pytest.raises(IndexError, match='history layer out of range'):
            recovered.history.read_entry(rank, 1, 0)
        np.testing.assert_array_equal(recovered.read_rank(rank, [0])[0], expected_before[rank])

    retry = _finish_paged_beam_depth(recovered, state, (), calls, final, generators, None,
                                   release_streams=False)
    assert retry.status == 'published'
    assert retry.published.depth == 2 and retry.published.counts == (1, 1)
    for rank, moves in enumerate(((1, 2), (0, 1))):
        entry = retry.published.history.read_entry(rank, 1, 0)
        path = reconstruct_history(entry, depth=2, world_size=2, move_count=3,
                                   read_entry=retry.published.history.read_entry)
        assert path.moves == moves
        np.testing.assert_array_equal(retry.published.read_rank(rank, [0])[0],
                                      np.pad(expected_after[rank], (0, 10)))


def test_owned_wide_paged_selection_preserves_ties_and_retires_banks_before_routing(monkeypatch):
    from types import SimpleNamespace

    from jax.experimental.pallas import tpu as pltpu
    from tpu_beam_search import beam_final_depth
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    from tpu_beam_search.beam_depth_driver import _finish_paged_beam_depth
    from tpu_beam_search.beam_final_freeze import make_final_freeze_call
    from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs
    from tpu_beam_search.beam_history import HistoryEntry
    from tpu_beam_search.beam_runner import StreamRoundState
    from tpu_beam_search.beam_types import pack_candidates

    devices = jax.devices('cpu')[:2]
    if len(devices) < 2:
        pytest.skip('requires two local CPU devices')
    mesh = Mesh(np.asarray(devices), ('core',))
    sharding = NamedSharding(mesh, P('core'))

    def ranked(value):
        return jax.device_put(value, sharding)

    initial = np.arange(150, dtype=np.uint8)
    generators = np.tile(np.arange(150, dtype=np.int32), (30, 1))
    for move in range(3):
        generators[move, move:move + 2] = (move + 1, move)
    codec = prepare_cube555_frontier_codec(generators, initial)
    root = make_initial_paged_depth(initial, codec, mesh, 128, root_rank=0)
    history = np.zeros((2, 3, 128), np.uint32)
    history[1, 2, 0] = 1
    accepted = publish_paged_depth(root, root.storage, [1, 1], ranked(history))
    accepted = recover_paged_depth(accepted, generators, mesh)

    capacity = 128
    def pack(hashes, scores, routes):
        return pack_candidates(hashes, [0] * len(hashes), scores, routes, capacity=capacity)

    banks_a = np.stack((pack([1, 2], [2, 3], [0, 0x10001]),
                        pack([3, 4], [3, 3], [0x102, 0x10100])))[:, None]
    banks_b = np.stack((pack([2], [3], [0x10002]), pack([4], [3], [0x10101])))[:, None]
    controls = np.zeros((2, 1, 8, 128), np.uint32)
    controls[:, 0, :2, 0] = (2, 1)
    zero = ranked(np.zeros((2, 1, 128), np.uint32))
    pair = ranked(np.zeros((2, 2, 128), np.uint32))
    streams = StreamRoundState(
        ranked(banks_a), ranked(banks_b), ranked(controls), ranked(np.zeros_like(pair)),
        ranked(np.zeros_like(pair)), zero, ranked(np.zeros((2, 4, 128), np.uint32)), pair, pair, zero)
    state = CandidateRoundState(streams, None, None, zero, zero)
    beam = np.zeros((2, 128), np.uint32)
    beam[0, 0] = 3

    # Force the wide-production split boundary at this small, real A/B shape.
    monkeypatch.setattr(beam_final_depth, '_FUSED_PAGED_SELECTION_LIMIT', 2)
    interpret = pltpu.InterpretParams(detect_races=True)
    freeze = make_final_freeze_call(mesh, bins=16, interpret=interpret)
    final = beam_final_depth.make_sharded_final_depth_call(
        mesh, SimpleNamespace(freeze_final_resident=freeze),
        state_specs=candidate_round_state_specs(), state_len=150, move_count=30,
        max_beam_count=3, final_birth_placement=True, paged_capacity=capacity, interpret=interpret)
    reference = jax.block_until_ready(final.prepare_paged(streams, zero, beam))
    np.testing.assert_array_equal(reference[1][0, :2], [2, 1])
    np.testing.assert_array_equal(reference[2][2][:, :2], [[1, 0], [1, 2]])
    np.testing.assert_array_equal(reference[2][3], [3, 3])
    calls = SimpleNamespace(mesh=mesh, world_size=2)

    def assert_accepted():
        assert accepted.depth == 1 and accepted.counts == (1, 1)
        assert not accepted.storage.arena.is_deleted()
        assert accepted.history.read_entry(1, 0, 0) == HistoryEntry(0, 1)
        with pytest.raises(IndexError, match='history layer out of range'):
            accepted.history.read_entry(0, 1, 0)
        for rank, move in enumerate((0, 1)):
            row = initial[generators[move]]
            np.testing.assert_array_equal(accepted.read_rank(rank, [0])[0], np.pad(row, (0, 10)))

    def fail_freeze(*_):
        raise RuntimeError('freeze load failed')

    with monkeypatch.context() as patch:
        patch.setattr(final, 'freeze_paged_resident', fail_freeze)
        with pytest.raises(RuntimeError, match='freeze load failed'):
            _finish_paged_beam_depth(accepted, state, (), calls, final, generators, beam,
                                    release_streams=True)
    assert not streams.a.is_deleted() and not streams.b.is_deleted()
    assert_accepted()

    prepare_frozen = final.prepare_frozen_paged

    def observe_prepare(frozen, beam):
        assert streams.a.is_deleted() and streams.b.is_deleted()
        result = prepare_frozen(frozen, beam)
        assert frozen.records.is_deleted()
        requests = result[0][0]
        assert requests.words.shape[1] == 4
        jax.tree.map(np.testing.assert_array_equal, result, reference)
        return result

    stage_paged = final.stage_paged

    def fail_stage(*args):
        plan = jax.block_until_ready(stage_paged(*args))
        np.testing.assert_array_equal(plan.error, False)
        np.testing.assert_array_equal(plan.local_count, [2, 1])
        np.testing.assert_array_equal(plan.outgoing, 0)
        np.testing.assert_array_equal(plan.history[0, :, :2], [[0, 0], [0, 0], [0, 0x102]])
        np.testing.assert_array_equal(plan.history[1, :, 0], [0, 0, 0x10001])
        raise RuntimeError('delivery preflight load failed')

    state = state._replace(streams=streams._replace(
        hist_a=ranked(np.zeros_like(pair)), hist_b=ranked(np.zeros_like(pair))))
    monkeypatch.setattr(final, 'prepare_frozen_paged', observe_prepare)
    monkeypatch.setattr(final, 'stage_paged', fail_stage)
    with pytest.raises(RuntimeError, match='delivery preflight load failed'):
        _finish_paged_beam_depth(accepted, state, (), calls, final, generators, beam,
                                release_streams=True)
    assert_accepted()
