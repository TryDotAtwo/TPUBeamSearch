import importlib.util
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import pytest


@pytest.mark.parametrize("capacity", [128, 8192, 16384])
def test_remote_payload_dma_tiles_cover_live_count_without_u32_overflow(capacity):
    import numpy as np
    from tpu_beam_search.beam_remote_exchange import _bounded_transfer_tiles

    counts = np.asarray(
        [0, 1, 127, 128, 129, capacity - 1, capacity, capacity + 1,
         0xffffffff],
        dtype=np.uint32,
    )
    actual = np.asarray(jax.vmap(lambda count: _bounded_transfer_tiles(
        count, capacity))(jnp.asarray(counts)))
    expected = np.minimum(
        (counts.astype(np.uint64) + 127) // 128,
        capacity // 128,
    ).astype(np.uint32)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('enable_x64',[False,True])
@pytest.mark.parametrize('capacity',[128,256,16384])
@pytest.mark.parametrize('layout', ['staged', 'direct', 'packed'])
def test_production_exchange_preserves_snapshot_and_count_abi(enable_x64, capacity, layout):
    assert importlib.util.find_spec('tpu_beam_search.beam_remote_exchange') is not None
    from tpu_beam_search.beam_remote_exchange import make_variable_exchange_call
    direct = layout != 'staged'
    packed = layout == 'packed'
    call = make_variable_exchange_call(SimpleNamespace(size=8), capacity=capacity,
                                       direct_snapshots=direct, packed_source=packed)
    source = (8, capacity + 7 * 128) if packed else (7, 8, capacity)
    shapes = ((7,128),source,(7,128),(8,capacity))
    with jax.enable_x64(enable_x64):
        traced = jax.make_jaxpr(call,axis_env=[('core',8)])(
            *(jax.ShapeDtypeStruct(s,jnp.uint32) for s in shapes))
    assert tuple(x.shape for x in traced.out_avals) == (
        (7 if direct else 9,8,capacity),(7,128))


def test_direct_s3_snapshots_with_asymmetric_multi_chunk_dma():
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_remote_exchange import make_variable_exchange_call

    devices = jax.devices('cpu')
    if len(devices) < 4:
        pytest.skip('requires four CPU devices for the TPU DMA interpreter')
    mesh = Mesh(np.asarray(devices[:4]), ('core',))
    capacity = 512
    counts = np.zeros((4, 3, 128), np.uint32)
    counts[..., 0] = [[129, 0, 257], [0, 1, 256], [128, 0, 127],
                      [0xffffffff, 0, 255]]
    # Noncanonical sender padding must travel in the partial DMA tile. Distinct
    # neutral suffixes prove untouched tiles were filled by the receiver.
    wire = np.arange(4 * 3 * 8 * capacity, dtype=np.uint32).reshape(4, 3, 8, capacity)
    wire |= np.uint32(0xa5000000)
    neutral = np.arange(4 * 8 * capacity, dtype=np.uint32).reshape(4, 8, capacity)
    neutral |= np.uint32(0x7a000000)
    exchange = make_variable_exchange_call(
        mesh, capacity=capacity, direct_snapshots=True,
        interpret=pltpu.InterpretParams(detect_races=True))

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P('core'),) * 3,
                   out_specs=(P('core'), P('core')), check_vma=False)
    def run(payload, count, empty):
        snapshots, received_counts = exchange(count[0], payload[0], count[0], empty[0])
        return snapshots[None], received_counts[None]

    actual, actual_counts = run(wire, counts, neutral)
    expected = np.repeat(neutral[:, None], 3, axis=1)
    expected_counts = np.empty_like(counts)
    for receiver in range(4):
        for epoch in range(3):
            sender = (receiver - epoch - 1) % 4
            expected_counts[receiver, epoch] = counts[sender, epoch]
            columns = min(capacity, ((int(counts[sender, epoch, 0]) + 127) // 128) * 128)
            expected[receiver, epoch, :, :columns] = wire[sender, epoch, :, :columns]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_counts, expected_counts)


@pytest.mark.parametrize(('ranks', 'peer_batch_size', 'shared_workspace'), [
    (4, None, False), (4, None, True), (8, 2, True), (8, 4, True),
])
def test_packed_s3_source_preserves_live_words_counts_and_snapshot_tails(
        ranks, peer_batch_size, shared_workspace):
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_external_sort import pallas_external_stream3_split
    from tpu_beam_search.beam_remote_exchange import make_variable_exchange_call

    devices = jax.devices('cpu')
    if len(devices) < ranks:
        pytest.skip(f'requires {ranks} CPU devices for the TPU DMA interpreter')
    mesh = Mesh(np.asarray(devices[:ranks]), ('core',))
    capacity = 1024
    if ranks == 4:
        # Rank 0 sends seven tiles in three disjoint chunks to rank 3.
        amounts = np.array([[126, 129, 0, 769], [1, 1, 257, 765],
                            [1024, 0, 0, 0], [128, 129, 0, 1]], dtype=np.uint32)
    else:
        # Distinguish each offset and include one source with no candidates.
        amounts = np.stack([np.roll([0, 127, 128, 129, 1, 0, 17, 257], rank * 3)
                            for rank in range(ranks)]).astype(np.uint32)
        amounts[2] = 0
    counts = np.zeros((ranks, 1, 128), np.uint32)
    counts[:, 0, 0] = amounts.sum(axis=1)
    rng = np.random.default_rng(151)
    words = rng.integers(0, 2**32, (ranks, 8, capacity), dtype=np.uint32)
    owners = np.full((ranks, 1, capacity), 255, np.uint32)
    routed = words.copy()
    for rank, row in enumerate(amounts):
        size = counts[rank, 0, 0]
        live_owners = rng.permutation(np.repeat(np.arange(ranks, dtype=np.uint32), row))
        owners[rank, 0, :size] = live_owners
        routed[rank, 7, :size] = (rank << 16) | (live_owners << 8) | (words[rank, 7, :size] & 255)
    neutral = np.broadcast_to(np.array([0, 0, 0, 0, 0, 0, 0xffffffff, 0], np.uint32)[None, :, None],
                              words.shape)
    exchange = make_variable_exchange_call(mesh, capacity=capacity, direct_snapshots=True,
        packed_source=True, clear_snapshot_tail=not shared_workspace, peer_batch_size=peer_batch_size,
        interpret=pltpu.InterpretParams(detect_races=True,
            dma_execution_mode='eager' if shared_workspace else 'on_wait'))
    # Distinct directory lanes identify every count DMA, even for zero payload.
    count_tags = np.arange(ranks * (ranks - 1) * 127, dtype=np.uint32).reshape(ranks, ranks - 1, 127)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P('core'),) * 5,
                   out_specs=(P('core'),) * 4, check_vma=False)
    def run(payload, owner, count, empty, tags):
        local, packed, local_count, wire_count, control = pallas_external_stream3_split(
            payload[0], owner[0], count[0], local_rank=None, world_size=ranks, packed_peer_payload=True,
            pack_local_with_peers=shared_workspace)
        assert packed.shape == (8, capacity + (ranks - 1) * 128)
        wire_count = wire_count.at[:, 1:].set(tags[0])
        snapshots, received_counts = exchange(control, packed, wire_count, empty[0])
        return local[None], local_count[None], snapshots[None], received_counts[None]

    local, local_counts, actual, actual_counts = run(words, owners, counts, neutral, count_tags)
    expected = np.repeat(neutral[:, None], ranks - 1, axis=1)
    expected_counts = np.zeros((ranks, ranks - 1, 128), np.uint32)
    for receiver in range(ranks):
        local_ids = np.flatnonzero(owners[receiver, 0] == receiver)
        np.testing.assert_array_equal(local_counts[receiver, 0, 0], local_ids.size)
        np.testing.assert_array_equal(local[receiver, :, :local_ids.size], routed[receiver][:, local_ids])
        if not shared_workspace:
            np.testing.assert_array_equal(local[receiver, :, local_ids.size:],
                                          neutral[receiver, :, local_ids.size:])
        sources = [rank for rank in range(ranks) if rank != receiver]
        for slot, sender in enumerate(sources):
            ids = np.flatnonzero(owners[sender, 0] == receiver)
            expected_counts[receiver, slot, 0] = ids.size
            send_epoch = (receiver - sender - 1) % ranks
            expected_counts[receiver, slot, 1:] = count_tags[sender, send_epoch]
            expected[receiver, slot, :, :ids.size] = routed[sender][:, ids]
            checked = ((ids.size + 127) // 128) * 128 if shared_workspace else capacity
            np.testing.assert_array_equal(actual[receiver, slot, :, :checked],
                                          expected[receiver, slot, :, :checked])
    np.testing.assert_array_equal(actual_counts, expected_counts)


def test_eight_rank_stream3_accepts_donor_s3_capacity_per_peer():
    from functools import partial
    from itertools import count
    import numpy as np
    from test_beam_hash import oracle
    from tpu_beam_search.beam_remote_exchange import _collect_stream3_groups, make_stream3_collect_call
    from tpu_beam_search.beam_s4_ready import plan_s4_ready_claims
    from tpu_beam_search.beam_stream3_capacity import (
        plan_collector_cache, uses_extent_table, uses_shard_directory,
    )

    assert callable(make_stream3_collect_call(SimpleNamespace(size=8),capacity=16384,
        receive_capacity=30720))
    with pytest.raises(ValueError,match='candidate capacity'):
        make_stream3_collect_call(SimpleNamespace(size=8),capacity=32768)

    # Same scalar extent budget on both meshes, different TensorCore limits.
    # At 16 sources a separate slot for each can still fit. At 8 even
    # the tags alone can push a full scalar-prefetch tile over capacity.
    tile = 8 * 128 * 4
    extents = 16 * 32 * 4 * 4
    roomy = dict(per_tensorcore=dict(vmem_capacity_bytes=18 * tile,
                                     smem_capacity_bytes=extents + 16 * 4))
    tight = dict(per_tensorcore=dict(vmem_capacity_bytes=2 * tile,
                                     smem_capacity_bytes=extents + 4))
    full = plan_collector_cache(32, 16, roomy)
    assert full.coalesced and (full.cache_slots, full.bank_tiles) == (16, 2)
    assert full.fits(roomy) and not full.fits(tight)
    small = plan_collector_cache(64, 8, tight)
    assert small.coalesced and (small.cache_slots, small.bank_tiles) == (1, 1)
    assert small.fits(tight) and small == plan_collector_cache(64, 8)
    assert plan_collector_cache(32, 16, tight) == small
    assert plan_collector_cache(1, 16, roomy).cache_slots == 1
    spill = plan_collector_cache(64, 8, dict(per_tensorcore=dict(smem_capacity_bytes=extents + 3)))
    assert not spill.coalesced and spill.fits(roomy) and not spill.fits(tight)
    assert not plan_collector_cache(65, 8, roomy).coalesced

    from tpu_beam_search.beam_search_geometry import (
        GeometryCapacityError, plan_permutation_search_geometry,
    )
    opts = dict(rank_count=8, move_count=4, state_width=16, shard_count=64,
                parents_per_slot=1, hbm_budget_bytes=1 << 30)
    legal = plan_permutation_search_geometry(**opts, beam_width=128, tensorcore_info=tight)
    assert legal.collector_cache == small and legal.work.extent_words > 0
    assert legal.work.scatter_plan_words == 0
    scalar_short = dict(per_tensorcore=dict(smem_capacity_bytes=extents + 3))
    split = plan_permutation_search_geometry(**opts, beam_width=128, tensorcore_info=scalar_short)
    assert split.collector_cache == spill and split.work.extent_words == 0
    assert split.work.scatter_plan_words > 0
    for request in (128, 'max'):
        with pytest.raises(GeometryCapacityError, match="S3 scatter"):
            plan_permutation_search_geometry(**dict(opts, shard_count=65),
                                             beam_width=request, tensorcore_info=tight)

    # One shard above the coalesced scatter limit. The local wire includes
    # remote padding. Two nonadjacent peers append in ascending source order.
    ranks, shards = 8, 65
    directory = uses_shard_directory(shards, ranks)
    assert directory and not uses_extent_table(shards, ranks)
    a = np.full((shards, 8, 128), 17, np.uint32)
    b = np.full_like(a, 29)
    controls = np.zeros_like(a)
    controls[-1, :2, 0] = [126, 3]
    controls[0, 7, 1] = 9
    words = np.arange(ranks * 8 * 128, dtype=np.uint32).reshape(ranks, 8, 128)
    counts = np.zeros((ranks, 128), np.uint32)
    counts[[0, 2, 7], 0] = 2
    want_a, want_b, want_controls = a.copy(), b.copy(), controls.copy()
    want_claims = np.zeros(shards, np.uint32)
    for lane, shard in enumerate((0, shards - 1)):
        h = next(i for i in count() if oracle(i, 0, 0x13198a2e03707344) % shards == shard)
        words[:, :4, lane] = [h, 0, 0, 0]
        counts[[0, 2, 7], 1 + shard] = 1
        local, peer = controls[shard, :2, 0].tolist()
        want_a[shard, :, local] = words[0, :, lane]
        want_b[shard, :, peer:peer+2] = words[[2, 7], :, lane].T
        want_controls[shard, [2, 3, 4, 6], 0] = [1, 2, 1, 1]
        want_claims[shard] = 1

    # S4 claims A after the local append, so both peers must land in B.
    claim = partial(plan_s4_ready_claims, clean_ready_threshold=128, dirty_trigger=1,
                    receive_reserve=4)
    wire = np.pad(words[0], ((0, 0), (0, (ranks - 1) * 128)), constant_values=77)
    for invalid in (False, True):
        if invalid:
            counts[7, [1, shards]] = [2, 0]  # same total, wrong span for lane 1
        votes = []
        def agree(error):
            votes.append(int(error[0, 0]))
            return error
        actual = _collect_stream3_groups(
            *map(jnp.asarray, (a, b, controls, wire, counts[:1], words[1:], counts[1:])),
            agree, receive_capacity=4, shard_directory=directory, compact_control_plan=True,
            s4_claim=claim, source_active=jnp.bool_(True), interpret=True)
        assert votes == [int(invalid)] and int(actual[3][0, 0]) == int(invalid)
        if invalid:
            want_a, want_b, want_controls = a, b, controls.copy()
            want_controls[:, 7, 0] = 1
            want_claims[:] = 0
        for result, expected in zip((*actual[:3], actual[4]),
                                    (want_a, want_b, want_controls, want_claims), strict=True):
            np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("case", ["fit", "other-sibling", "cap-plus-one",
                                  "invalid-count", "remote-rank-failed"])
def test_stream3_precommit_plans_local_and_ordered_peer_appends(case):
    import numpy as np
    from tpu_beam_search.beam_remote_exchange import _collect_stream3_groups

    capacity = 256
    shard = 1
    original_a = np.full((2,8,capacity),17,np.uint32)
    original_b = np.full((2,8,capacity),29,np.uint32)
    original_controls = np.zeros((2,8,128),np.uint32)
    # Test common refusal with otherwise valid writes to both banks.
    used_a = capacity - (2 if case in ("other-sibling", "remote-rank-failed") else 4)
    used_b = capacity - 2
    original_controls[shard,:2,0] = [used_a,used_b]
    original_controls[shard, 7, 1] = 9
    # The donor Hash128 distribution puts this hash in shard 45 of 64,
    # hence shard 1 of 2. Source-specific provenance survives in S3.
    records = np.empty((4,8),np.uint32)
    records[:,:4] = [2640924143,2560328731,1466987382,2070887813]
    records[:,4:8] = [[17,2,9,0x020203], [23,1,7,0x000205],
                      [31,3,5,0x030207], [42,4,3,0x030209]]
    # Packed sends share the local buffer with other owners. Receive buffers
    # can also contain arbitrary words outside each peer's transmitted prefix.
    local = np.full((8,128),np.uint32(0x01020304))
    local[:,0] = records[0]
    local_count = np.zeros((1,128),np.uint32)
    local_count[0,0] = 1
    segments = np.full((3,8,128),np.uint32(0x05060708))
    segments[0,:,0],segments[2,:,:2] = records[1],records[2:].T
    peer_counts = np.zeros((3,128),np.uint32)
    peer_counts[:,0] = [1,0,2 if case == "cap-plus-one" else 1]
    if case == "invalid-count":
        peer_counts[2,1] = 1

    def agree(local_error):
        assert int(local_error[0,0]) == int(case in ("cap-plus-one","invalid-count"))
        if case == "remote-rank-failed":
            return local_error.at[0,0].set(1)
        return local_error

    a,b,controls,error = _collect_stream3_groups(
        *map(jnp.asarray,(original_a,original_b,original_controls,local,local_count,
                          segments,peer_counts)),agree,receive_capacity=2,interpret=True)

    want_a,want_b = original_a.copy(),original_b.copy()
    want_controls = original_controls.copy()
    if case in ("fit","other-sibling"):
        want_a[shard,:,used_a] = records[0]
        if case == "other-sibling":
            want_b[shard,:,used_b:used_b + 2] = records[1:3].T
            want_controls[shard,[2,3,6],0] = [1,2,1]
        else:
            want_a[shard,:,used_a + 1:used_a + 3] = records[1:3].T
            want_controls[shard,2,0] = 3
        assert not np.asarray(error).any()
    else:
        want_controls[:,7,0] = 1
        assert int(error[0,0]) == 1

    np.testing.assert_array_equal(a,want_a)
    np.testing.assert_array_equal(b,want_b)
    np.testing.assert_array_equal(controls,want_controls)


@pytest.mark.parametrize('case', [
    'legacy', 'common-refusal', 'shard-directory', 'wrong-peer-directory', 'directory-overflow',
    'packed-local-capacity', 'packed-local-overflow', 'delayed-writeback', 'delayed-writeback-eager',
])
def test_stream3_coalesced_scatter_crosses_source_and_destination_tiles(case):
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu
    from test_beam_hash import oracle
    from tpu_beam_search.beam_remote_exchange import _collect_stream3_groups
    from tpu_beam_search.beam_stream3_capacity import plan_collector_cache

    rng = np.random.default_rng(872)
    bank_a, bank_b = rng.integers(0, 2**32, (2, 2, 8, 512), dtype=np.uint32)
    control = np.zeros((2, 8, 128), np.uint32)
    control[1, [0, 2], 0] = [117, 5]
    control[0, [3, 6], 0] = [3, 1]
    control[1, 7, 1] = 9
    extended = case in ('delayed-writeback', 'delayed-writeback-eager', 'directory-overflow')
    if extended:
        # Shard 1 appends A[254:385] and then B[123:385]. Each interval
        # includes full tiles and starts and ends inside a neighboring tile.
        control[1, :2, 0] = [249, 123]
        for bank, column, tag in ((bank_a, 253, 0xa100), (bank_a, 385, 0xa200),
                                  (bank_b, 122, 0xb100), (bank_b, 385, 0xb200)):
            bank[1, :, column] = tag + np.arange(8, dtype=np.uint32)
    # All nonempty sources share an aligned source tile across neighboring
    # shards, whose writes go to B then A. Shard 1's local write crosses the
    # source boundary at 128 and its first peer crosses destination 128.
    words = rng.integers(0, 2**32, (4, 8, 256), dtype=np.uint32)
    hash0 = next(i for i in range(16) if oracle(i, 0, 0x13198a2e03707344) % 2 == 0)
    shard0_hash = np.array([hash0, 0, 0, 0], np.uint32)
    words[0, :4, :125] = shard0_hash[:, None]
    words[1, :4, 0] = shard0_hash
    words[3, :4, 0] = shard0_hash
    shard1_hash = np.array([2640924143, 2560328731, 1466987382, 2070887813], np.uint32)
    full_local = extended or case == 'packed-local-capacity'
    local_count = 257 if case == 'packed-local-overflow' else 256 if full_local else 129
    peer_one, peer_three = (130, 134) if extended else (11, 3)
    for source, begin, end in ((0, 125, local_count), (1, 1, peer_one), (3, 1, peer_three)):
        words[source, :4, begin:end] = shard1_hash[:, None]
    # The packed wire can hold remote records beyond the logical candidate
    # pitch. Give that suffix valid shard-1 hashes so a wrong bound admits it.
    suffix = rng.integers(0, 2**32, (8, 3 * 128), dtype=np.uint32)
    suffix[:4] = shard1_hash[:, None]
    packed_local = np.concatenate((words[0], suffix), axis=1)
    counts = np.zeros((4, 128), np.uint32)
    counts[:, 0] = [local_count, peer_one, 0, peer_three]
    receive_limit = peer_one + peer_three - int(case == 'directory-overflow')
    interpret = pltpu.InterpretParams(
        detect_races=True, dma_execution_mode='eager' if case == 'delayed-writeback-eager' else 'on_wait')

    def collect(source_words, source_counts, *, shard_directory=False):
        local = packed_local if shard_directory else source_words[0]
        # Keep both delayed DMA modes exercised. The shard-directory
        # equivalence case retains all source tiles with one write buffer.
        info = None
        if shard_directory:
            slots = words.shape[0]
            info = dict(per_tensorcore=dict(
                vmem_capacity_bytes=(slots + (2 if extended else 1)) * 8 * 128 * 4,
                smem_capacity_bytes=4 * slots * (control.shape[0] * 4 + 1)))
        cache = plan_collector_cache(control.shape[0], words.shape[0], info)
        assert cache.bank_tiles == (2 if extended else 1)
        return _collect_stream3_groups(
            *map(jnp.asarray, (bank_a, bank_b, control, local, source_counts[:1],
                              source_words[1:], source_counts[1:])),
            lambda status: status.at[0, 0].set(1) if case == 'common-refusal' else status,
            receive_capacity=receive_limit,
            interpret=interpret, shard_directory=shard_directory, cache_plan=cache)

    if case not in ('legacy', 'common-refusal'):
        counts[:, 1:3] = [[125, local_count - 125], [1, peer_one - 1], [0, 0], [1, peer_three - 1]]
        if case == 'wrong-peer-directory':
            # Keep the wire total unchanged, but incorrectly extend shard 0
            # over the first live record of shard 1.
            counts[1, 1:3] = [2, 9]
        actual = collect(words, counts, shard_directory=True)
    else:
        actual = collect(words, counts)
    if case == 'shard-directory':
        unordered = words.copy()
        # Interleave the shards without changing the relative order within one
        # shard. The ordinary receiving path must reconstruct the same banks.
        unordered[0] = words[0][:, np.r_[125, :125, 126:256]]
        unordered[1, :, :2] = words[1, :, :2][:, ::-1]
        unordered[3, :, :2] = words[3, :, :2][:, ::-1]
        legacy_counts = counts.copy()
        legacy_counts[:, 1:] = 0
        legacy = collect(unordered, legacy_counts)
        for fast, ordinary in zip(actual, legacy, strict=True):
            np.testing.assert_array_equal(fast, ordinary)
    a, b, next_control, error = actual

    expected_a = bank_a.copy()
    expected_b = bank_b.copy()
    expected_controls = control.copy()
    reject = case in ('common-refusal', 'wrong-peer-directory', 'directory-overflow',
                      'packed-local-overflow')
    if reject:
        expected_controls[:, 7, 0] = 1
    else:
        expected_b[0, :, 3:128] = words[0, :, :125]
        expected_b[0, :, 128:130] = words[[1, 3], :, 0].T
        own = words[0, :, 125:local_count]
        incoming = np.concatenate((words[1, :, 1:peer_one], words[3, :, 1:peer_three]), axis=1)
        if extended:
            expected_a[1, :, 254:385] = own
            expected_b[1, :, 123:385] = incoming
            expected_controls[1, [2, 3, 6], 0] = [5 + own.shape[1], incoming.shape[1], 1]
        else:
            shard1_records = np.concatenate((own, incoming), axis=1)
            expected_a[1, :, 122:122 + shard1_records.shape[1]] = shard1_records
            expected_controls[1, 2, 0] = 5 + shard1_records.shape[1]
        expected_controls[0, 3, 0] = 130
    np.testing.assert_array_equal(a, expected_a)
    np.testing.assert_array_equal(b, expected_b)
    np.testing.assert_array_equal(next_control, expected_controls)
    assert int(error[0, 0]) == int(reject)


def test_stream_round_default_receive_bound_is_shared_by_reservation_and_collector(
        monkeypatch):
    import tpu_beam_search.beam_runner as runner

    observed = {}
    monkeypatch.setattr(
        runner, "make_stream3_collect_call",
        lambda mesh, **kwargs: observed.setdefault("collect", kwargs) or (lambda *args: None))
    monkeypatch.setattr(
        runner, "make_stream3_preflight_call",
        lambda mesh, **kwargs: observed.setdefault("preflight", kwargs) or (lambda *args: None))
    monkeypatch.setattr(
        runner, "make_s4_s5_service_call",
        lambda mesh, **kwargs: observed.setdefault("service", kwargs) or (lambda *args: None))

    runner.make_stream_round_call(
        SimpleNamespace(size=4), bins=307201, period=1,
        clean_ready_threshold=120, dirty_trigger=1,
        candidate_capacity=8192, max_live_candidates=7680,
        bank_capacity=32768, resident_reserve=1000)
    assert observed["collect"]["receive_capacity"] == 23040
    assert observed["preflight"]["receive_capacity"] == 23040
    assert observed["service"]["receive_reserve"] == 23040


def test_stream_round_explicit_receive_bound_is_shared_by_reservation_and_collector(
        monkeypatch):
    import tpu_beam_search.beam_runner as runner

    observed = {}
    monkeypatch.setattr(
        runner, "make_stream3_collect_call",
        lambda mesh, **kwargs: observed.setdefault("collect", kwargs) or (lambda *args: None))
    monkeypatch.setattr(
        runner, "make_stream3_preflight_call",
        lambda mesh, **kwargs: observed.setdefault("preflight", kwargs) or (lambda *args: None))
    monkeypatch.setattr(
        runner, "make_s4_s5_service_call",
        lambda mesh, **kwargs: observed.setdefault("service", kwargs) or (lambda *args: None))

    runner.make_stream_round_call(
        SimpleNamespace(size=4), bins=307201, period=1,
        clean_ready_threshold=120, dirty_trigger=1,
        candidate_capacity=8192, max_live_candidates=7680,
        receive_capacity=8192, bank_capacity=32768, resident_reserve=4097)
    assert observed["collect"]["receive_capacity"] == 8192
    assert observed["preflight"]["receive_capacity"] == 8192
    assert observed["service"]["receive_reserve"] == 8192
