import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_cube555_frontier_codec import (
    pack_cube555_frontier,
    prepare_cube555_frontier_codec,
    prepare_cube555_packed_move_plan,
    unpack_cube555_frontier,
)
from tpu_beam_search.beam_final_paged_arena import (
    _create_tpu_initial_frontier,
    _materialize_slot_blocks,
    append_paged_balance,
    create_paged_frontier,
    gather_paged_frontier,
    materialize_paged_locals,
    materialize_paged_rows,
    prepare_paged_local_schedule,
)


@pytest.mark.parametrize(('page_size', 'active'), [(128, True), (384, True), (384, False)])
def test_tiled_initial_frontier_matches_packed_layout(page_size, active):
    capacity = 2 * page_size
    packed = jnp.arange(1, 97, dtype=jnp.uint8)[None, :]
    expected = create_paged_frontier(capacity, page_size=page_size,
                                    packed=packed if active else None)
    actual = jax.jit(lambda root, is_root: _create_tpu_initial_frontier(
        capacity, page_size=page_size, packed=root, active=is_root, interpret=True))(packed, active)
    for wanted, received in zip(expected, actual, strict=True):
        assert received.dtype == wanted.dtype
        np.testing.assert_array_equal(received, wanted)


def _fixture(count):
    rng = np.random.default_rng(555)
    positions = rng.permutation(150)
    orbits = np.split(positions, (6, 30, 54, 78, 102, 126))
    initial = np.pad(rng.choice(256, size=150, replace=False).astype(np.uint8), (0, 10))
    moves = np.tile(np.arange(160, dtype=np.int32), (30, 1))
    raw = np.broadcast_to(initial, (count, 160)).copy()
    for orbit in orbits:
        for move in moves:
            move[orbit] = np.roll(orbit, rng.integers(len(orbit)))
        for row in raw:
            row[orbit] = rng.permutation(initial[orbit])
    codec = prepare_cube555_frontier_codec(moves, initial)
    return rng, raw, jnp.asarray(moves), codec


def test_full_arena_retires_shrinking_pages_before_fanout_and_appends_partial_tile():
    capacity = 384
    rng, raw, generators, codec = _fixture(capacity)
    packed = pack_cube555_frontier(raw, codec)
    arena = create_paged_frontier(capacity, packed=packed)
    assert arena.arena.size * arena.arena.dtype.itemsize == capacity * 96

    parents = np.concatenate([rng.integers(page * 128, (page + 1) * 128, size=count)
                              for page, count in enumerate((180, 40, 50))]).astype(np.int32)
    rng.shuffle(parents)
    moves = rng.integers(len(generators), size=capacity, dtype=np.int32)
    targets = rng.permutation(capacity).astype(np.int32)
    local_count = len(parents)
    schedule = jax.jit(prepare_paged_local_schedule)(
        arena, capacity, parents, moves[:local_count], targets[:local_count], local_count, capacity)
    assert not bool(schedule.error)
    np.testing.assert_array_equal(schedule.retiring, [1, 2, 0])
    np.testing.assert_array_equal(schedule.counts, [40, 50, 180])
    ordered = np.lexsort((targets[:local_count], np.array([2, 0, 1])[parents // 128]))
    np.testing.assert_array_equal(schedule.lane_moves, (parents % 128 + 128 * moves[:local_count])[ordered])

    remote_parents = rng.integers(capacity, size=capacity - local_count, dtype=np.int32)
    remote_packed = jax.jit(materialize_paged_rows)(arena, remote_parents, moves[local_count:], generators)
    moved = jax.jit(materialize_paged_locals, donate_argnums=(0,))(arena, schedule, generators)
    np.testing.assert_array_equal(moved.page_ids, [1, 2, 0])
    assert np.all(np.asarray(moved.locator)[targets[local_count:]] < 0)
    result, error = jax.jit(append_paged_balance, donate_argnums=(0,))(
        moved, remote_packed, targets[local_count:], capacity - local_count, local_count,
        target_count=capacity)
    assert not bool(error)
    output = unpack_cube555_frontier(gather_paged_frontier(result, jnp.arange(capacity)), codec)
    expected = np.empty_like(raw)
    expected[targets] = raw[np.concatenate([parents, remote_parents])[:, None], np.asarray(generators)[moves]]
    np.testing.assert_array_equal(output, expected)
    assert np.unique(result.locator).size == capacity

    # A second generation must use physical page IDs from the first writer's
    # locator instead of assuming that logical neighbors share an old page.
    last_page_parents = jnp.nonzero(result.locator // 128 == 0, size=3)[0]
    second = jax.jit(prepare_paged_local_schedule)(
        result, capacity, last_page_parents, moves[:3], jnp.asarray([2, 0, 1]), 3, 3)
    np.testing.assert_array_equal(second.retiring, [1, 2, 0])
    reused = jax.jit(materialize_paged_locals, donate_argnums=(0,))(result, second, generators)
    grandchildren = expected[np.asarray(last_page_parents)[:, None], np.asarray(generators)[moves[:3]]]
    np.testing.assert_array_equal(
        unpack_cube555_frontier(gather_paged_frontier(reused, jnp.asarray([2, 0, 1])), codec),
        grandchildren)


def test_root_padding_zero_edges_and_duplicate_append_leave_old_bytes_intact(monkeypatch):
    _, raw, generators, codec = _fixture(1)
    packed = pack_cube555_frontier(raw, codec)
    arena = create_paged_frontier(256, packed=packed)
    parent = jnp.asarray([0, 999], jnp.int32)
    moves = jnp.asarray([0, 999], jnp.int32)
    targets = jnp.asarray([1, 999], jnp.int32)
    no_edges = jax.jit(prepare_paged_local_schedule)(arena, 1, parent, moves, targets, 0, 1)
    empty = jax.jit(materialize_paged_locals)(arena, no_edges, generators)
    assert not bool(no_edges.error)
    assert np.all(np.asarray(empty.locator) == -1)

    valid = jax.jit(prepare_paged_local_schedule)(arena, 1, parent, moves, targets, 1, 2)
    assert not bool(valid.error)
    moved = jax.jit(materialize_paged_locals)(arena, valid, generators)
    np.testing.assert_array_equal(unpack_cube555_frontier(gather_paged_frontier(moved, [1]), codec),
                                  raw[:, np.asarray(generators[0])])
    rejected, error = jax.jit(append_paged_balance)(moved, packed, jnp.asarray([1]), 1, 1,
                                                   target_count=2)
    assert bool(error)
    np.testing.assert_array_equal(rejected.arena, moved.arena)
    np.testing.assert_array_equal(rejected.locator, moved.locator)

    duplicate = jax.jit(prepare_paged_local_schedule)(arena, 1, jnp.asarray([0, 0]),
                                                       moves[:1].repeat(2), targets[:1].repeat(2), 2, 2)
    assert bool(duplicate.error)
    np.testing.assert_array_equal(jax.jit(materialize_paged_locals)(arena, duplicate, generators).arena,
                                  arena.arena)

    # A real eight-rank response has 8 * 4096 fixed slots. Only the live
    # prefix needs duplicate detection, and poisoned padding must not count.
    from tpu_beam_search import beam_final_paged_arena as module

    spans_seen = []
    real_sort = module.lax.sort

    def observe_sort(values, **options):
        jax.debug.callback(lambda span: spans_seen.append(int(span)), values.shape[0])
        return real_sort(values, **options)

    monkeypatch.setattr(module.lax, 'sort', observe_sort)
    chunk_width = 8 * 4096
    incoming = jnp.broadcast_to(jnp.asarray(packed), (chunk_width, 96))
    targets = jnp.zeros((chunk_width,), jnp.int32).at[:129].set(jnp.arange(1, 130))
    append = jax.jit(lambda rows, selected, count: append_paged_balance(
        arena, rows, selected, count, 1))
    for count in (0, 1, 129):
        received, error = append(incoming, targets, jnp.int32(count))
        assert not bool(error)
        np.testing.assert_array_equal(
            gather_paged_frontier(received, jnp.arange(count + 1)),
            np.broadcast_to(packed, (count + 1, 96)))
        if count == 0:
            np.testing.assert_array_equal(received.arena, arena.arena)
            np.testing.assert_array_equal(received.locator, arena.locator)

    # The duplicate at lane 128 must remain visible across the first rung.
    received, error = append(incoming, targets.at[128].set(1), jnp.int32(129))
    assert bool(error)
    np.testing.assert_array_equal(received.arena, arena.arena)
    np.testing.assert_array_equal(received.locator, arena.locator)
    jax.effects_barrier()
    assert spans_seen == [512, 512]

    # During exchange the old parent pages and their locator are live.
    # A target can reuse an old index, but a repeated target must still
    # abort before another round, even if the actual write is deferred.
    check = jax.jit(lambda selected: append_paged_balance(
        arena, incoming, selected, 129, 1, defer_write=jnp.bool_(True)))
    for selected, rejected in ((targets.at[0].set(0), False), (targets.at[128].set(1), True)):
        staged, error = check(selected)
        assert bool(error) == rejected
        np.testing.assert_array_equal(staged.arena, arena.arena)
        np.testing.assert_array_equal(staged.locator, arena.locator)


def test_retirement_blocks_preserve_cross_block_parents_and_unwritten_pages():
    capacity = 1024
    rng, raw, generators, codec = _fixture(capacity)
    moves = np.tile(np.arange(160, dtype=np.int32), (30, 1))
    for i, row in enumerate(np.asarray(generators)):
        a = np.flatnonzero(row != np.arange(row.size))[0]
        b = row[a]
        moves[i, [a, b]] = b, a
    plan = prepare_cube555_packed_move_plan(moves)
    old = create_paged_frontier(capacity, packed=pack_cube555_frontier(raw, codec))
    order = jnp.array([3, 6, 0, 7, 5, 1, 4, 2], jnp.int32)
    slots = jnp.arange(capacity, dtype=jnp.int32)
    old = old._replace(arena=old.arena[order], page_ids=jnp.argsort(order),
                       locator=jnp.argsort(order)[slots // 128] * 128 + slots % 128)
    # Page 5 supplies children on both sides of a block boundary.
    n = 837
    parents = np.full(capacity, -1, np.int32)
    # Exercise every word offset including the two that wrap into the
    # following line. Retain repeated reads across the block boundary.
    parents[:n] = (np.repeat(np.arange(8) * 128, [0, 5, 85, 110, 0, 382, 126, 129])
                   + (np.arange(n) + 127) % 128)
    action = rng.integers(30, size=capacity, dtype=np.int32)
    targets = rng.permutation(capacity).astype(np.int32)

    def prepare(dst, absolute):
        return prepare_paged_local_schedule(old, capacity, parents, action, dst, n, capacity,
                                            absolute_slots=absolute)

    baseline = materialize_paged_locals(old, prepare(targets, False), moves, packed_move_plan=plan)
    # Three pages per block leave a final two-page tail. Its first
    # parent is on the other side of an earlier block boundary.
    run = jax.jit(lambda src, schedule: _materialize_slot_blocks(src, schedule, plan, block_rows=384))
    current = prepare(targets, True)
    assert not bool(current.error)
    result = run(old, current)
    line_result = _materialize_slot_blocks(old, current, plan, block_rows=384,
                                           line_moves=True, interpret=True)
    for got, fused, wanted in zip(result, line_result, baseline, strict=True):
        np.testing.assert_array_equal(got, wanted)
        np.testing.assert_array_equal(fused, wanted)
    labelled = raw[parents[:n, None], moves[action[:n]]]
    expected = pack_cube555_frontier(labelled, codec)
    np.testing.assert_array_equal(gather_paged_frontier(result, targets[:n]), expected)
    # Requests carry logical parents. Cover the old locator, a partial last
    # block, a repeated parent, a live invalid lane and nonzero dead inputs.
    remote = parents.astype(np.uint32)
    remote[7] = capacity
    remote[n:] = 1
    sent = materialize_paged_rows(old, remote, action.astype(np.uint32), moves,
                                   packed_move_plan=plan, count=n, register_block=384,
                                   interpret=True)
    wanted = np.zeros((capacity, 96), np.uint8)
    wanted[:n] = expected
    wanted[7] = 0
    np.testing.assert_array_equal(sent, wanted)
    targets[1] = targets[0]
    bad = prepare(targets, True)
    assert bool(bad.error)
    for got, wanted in zip(run(old, bad), old, strict=True):
        np.testing.assert_array_equal(got, wanted)


def test_counted_balance_materialization_matches_dense_with_reordered_pages_and_zero_tail():
    capacity, width = 384, 257
    rng, raw, generators, codec = _fixture(capacity)
    arena = create_paged_frontier(capacity, packed=pack_cube555_frontier(raw, codec))
    page_order = np.array([2, 0, 1], np.int32)
    logical = np.arange(capacity, dtype=np.int32)
    locator = np.argsort(page_order)[logical // 128] * 128 + logical % 128
    arena = arena._replace(arena=arena.arena[page_order], locator=jnp.asarray(locator, jnp.int32),
                           page_ids=jnp.asarray([1, 2, 0], jnp.int32))
    before = jax.tree.map(np.asarray, arena)
    parents = rng.integers(capacity, size=width, dtype=np.int32)
    parents[7] = capacity + 9  # Invalid locator lanes remain zero in both paths.
    moves = rng.integers(30, size=width, dtype=np.int32)
    plan = prepare_cube555_packed_move_plan(generators)
    dense = np.asarray(jax.jit(lambda old, p, m, plan: materialize_paged_rows(
        old, p, m, generators, packed_move_plan=plan))(arena, parents, moves, plan))
    valid = parents < capacity
    labelled = raw[parents[valid, None], np.asarray(generators)[moves[valid]]]
    np.testing.assert_array_equal(dense[valid], pack_cube555_frontier(labelled, codec))
    assert not dense[~valid].any()

    counted = jax.jit(lambda old, p, m, plan, n: materialize_paged_rows(
        old, p, m, generators, packed_move_plan=plan, count=n))
    lowered = counted.lower(arena, parents, moves, plan, jnp.int32(129))
    # One dynamic loop, rather than a whole-width packed-move intermediate
    # or Python-unrolled work for every possible tile.
    assert 'stablehlo.while' in lowered.as_text()
    compiled = lowered.compile()
    for count in (0, 128, 129, width):
        masked_parents = np.where(logical[:width] < count, parents, capacity + 17)
        masked_moves = np.where(logical[:width] < count, moves, 999)
        actual = np.asarray(compiled(arena, masked_parents, masked_moves, plan, jnp.int32(count)))
        assert actual.shape == (width, 96) and actual.dtype == np.uint8
        np.testing.assert_array_equal(actual[:count], dense[:count])
        assert not actual[count:].any()
    for actual, expected in zip(arena, before, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_paged_history_word_uses_safe_geometry_by_default(monkeypatch):
    from tpu_beam_search.beam_final_paged_delivery import compact_paged_history_enabled

    monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_HISTORY', raising=False)
    assert compact_paged_history_enabled(8, 30, 131072)
    assert compact_paged_history_enabled(4, 32, 1 << 22)
    assert not compact_paged_history_enabled(4, 32, (1 << 22) + 1)
    monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_HISTORY', '0')
    assert not compact_paged_history_enabled(8, 30, 131072)
    monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_HISTORY', '1')
    assert compact_paged_history_enabled(8, 30, 131072)
    assert compact_paged_history_enabled(8, 32, 1 << 20)
    assert not compact_paged_history_enabled(8, 30, (1 << 20) + 1)
    assert not compact_paged_history_enabled(8, 33, 131072)
    assert not compact_paged_history_enabled(9, 30, 131072)


def test_direct_balance_and_retirement_have_independent_layout_bounds():
    from types import SimpleNamespace
    from tpu_beam_search.beam_final_paged_delivery import _retirement_block_rows, _use_direct_response

    plan = SimpleNamespace(operations=jax.ShapeDtypeStruct((30, 128, 2), jnp.uint32))
    rows = 125056  # 977 pages, not divisible by 4096
    arena = jax.ShapeDtypeStruct((rows // 128, 24, 128), jnp.uint32)
    assert _retirement_block_rows(arena, rows, 30, plan, 4096) == 4096
    big = 1 << 27
    large = jax.ShapeDtypeStruct((big // 128, 24, 128), jnp.uint32)
    assert not _retirement_block_rows(large, big, 30, plan, 4096)
    assert _use_direct_response(8, rows, 4096, True, plan)
    assert _use_direct_response(4, big, 2048, True, plan)
    assert not _use_direct_response(8, rows, 384, True, plan)
    assert not _use_direct_response(8, rows, 32768, True, plan)
    assert not _use_direct_response(8, 131072, 4096, False, plan)
    assert not _use_direct_response(8, 131072, 4096, True, None)

    from tpu_beam_search.beam_final_paged_delivery import deferred_response_rows
    # One deficit rank and two possible senders. A packed row plus the
    # target uses 100 bytes, with room for an unaligned last update.
    assert deferred_response_rows(big, 3, 512) == 1024
    assert deferred_response_rows(384, 3, 512) == 384
    assert deferred_response_rows(big, 3, 512, spare_bytes=2 * 100 * 256) == 256
    assert deferred_response_rows(big, 3, 512, spare_bytes=2 * 100 * 256 - 1) == 128
    assert deferred_response_rows(big, 1, 512) == 0


def test_direct_balance_keeps_peer_order_across_chunks_and_suppresses_invalid_live():
    from tpu_beam_search.beam_final_paged_delivery import _response_chunk, _response_slots

    ranks, chunk = 8, 4096
    width = ranks * chunk
    peers = np.full(chunk + 1 + 129, 2, np.uint32)
    peers[:2 * 129:2] = 6
    requests = np.zeros((5, width), np.uint32)
    requests[3] = 0xffffffff  # malformed padding must stay inactive
    requests[3, :peers.size] = peers | (29 << 16)
    words = np.random.default_rng(555).integers(0, 2**32, (32, width), dtype=np.uint32)
    words[28:] = 0

    @jax.jit
    def send(requests, words, epoch, prior):
        peer, ordinal, live, counts, bad = _response_slots(requests, peers.size, prior, ranks)
        return _response_chunk(words, peer, ordinal, live, counts, epoch, bad, chunk)

    for epoch in (0, 1):
        payload, controls = map(np.asarray, send(requests, words, epoch, False))
        assert not controls[:, 1].any() and not controls[:, 0, 1:].any()
        for rank in range(ranks):
            indices = np.flatnonzero(peers == rank)[epoch * chunk:(epoch + 1) * chunk]
            assert controls[rank, 0, 0] == len(indices)
            np.testing.assert_array_equal(payload[rank, :, :len(indices)], words[:, indices])
            assert not payload[rank, :, len(indices):].any()

    # A bad live request in the second chunk must suppress even the first DMA.
    for prior, last in ((False, ranks), (False, 1 << 24), (True, 2)):
        requests[3, peers.size - 1] = last
        payload, controls = map(np.asarray, send(requests, words, 0, prior))
        assert np.all(controls[:, 1, 0] == 1)
        assert not payload.any() and not controls[:, 0].any()


@pytest.mark.parametrize(('packed_moves', 'compact'), [
    pytest.param(False, False, id='False'), pytest.param(True, False, id='True'),
    pytest.param(True, True, id='compact'), pytest.param(False, True, id='compact-wire'),
])
def test_paged_delivery_validates_full_intervals_then_replays_only_balance(packed_moves, compact, monkeypatch):
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search.beam_final_delivery import pallas_final_delivery_plan
    from tpu_beam_search.beam_final_delivery_exchange import pallas_prepare_delivery_exchange
    from tpu_beam_search.beam_final_paged_delivery import make_paged_final_delivery
    from tpu_beam_search.beam_history import COMPACT_HISTORY_VALID, unpack_final_history_word
    from tpu_beam_search import beam_final_delivery_exchange as delivery

    if compact:
        monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_HISTORY', raising=False)
    else:
        monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_HISTORY', '0')
    request_modes = []
    real_exchange = delivery.make_final_chunk_exchange

    def request_exchange(*args, **kwargs):
        variable = kwargs.get('variable_tiles', False)
        request_modes.append(variable)
        call = real_exchange(*args, **kwargs)
        if not variable:
            return call

        def poisoned_tail(payload, controls):
            snapshots, counts, error = call(payload, controls)
            live = jnp.arange(snapshots.shape[-1])[None, None, :] < counts[:, :1, :1]
            # The live-span transport does not define raw snapshot padding,
            # including every payload byte on common error.
            snapshots = jnp.where(live, snapshots, jnp.uint32(0xabadf00d))
            return snapshots, counts, error

        return poisoned_tail

    monkeypatch.setattr(delivery, 'make_final_chunk_exchange', request_exchange)

    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('requires two CPU devices to interpret the rank exchange')
    mesh = Mesh(np.asarray(devices), ('core',))
    sharding = NamedSharding(mesh, P('core'))
    capacity = 256
    _, raw, generators, codec = _fixture(2 * capacity)
    if compact:
        # Use real within-orbit permutations that fit the register move plan.
        moves = np.tile(np.arange(160, dtype=np.int32), (30, 1))
        bases = codec.orbit_base_by_position
        for index, row in enumerate(moves):
            a, b = np.flatnonzero(bases == bases[index])[:2]
            row[a], row[b] = b, a
        generators = jnp.asarray(moves)
    raw = raw.reshape(2, capacity, 160)
    old_counts = np.array([130, 127], np.uint32)
    local_arenas = [create_paged_frontier(capacity, packed=pack_cube555_frontier(rank, codec))
                    for rank in raw]
    frontier = jax.tree.map(lambda *arrays: jax.device_put(jnp.stack(arrays), sharding),
                            *local_arenas)

    # Owner 1's only birth interval starts with 130 locally retained rows
    # (129 below cutoff, then the first tie). The final three ties go to
    # rank 1, whose 127 local writes leave a partially filled page.
    packed = np.zeros((2, 11, capacity), np.uint32)
    owners = ((1, 125, 127, 0, 254), (0, 129, 133, 125, 256))
    for owner, (birth, less, total, less_start, equal_start) in enumerate(owners):
        lanes = np.arange(total, dtype=np.uint32)
        packed[owner, 4, :total] = lanes % old_counts[birth]
        packed[owner, 7, :total] = (birth << 16) | (owner << 8) | (lanes % 30)
        packed[owner, 8, :total] = np.r_[less_start + np.arange(less),
                                         equal_start + np.arange(total - less)]
        packed[owner, 10, :total] = 1
    counts = jnp.zeros((2, 128), jnp.uint32).at[:, :2].set(
        jnp.asarray([[125, 129], [2, 4]], jnp.uint32))
    keep = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(260)
    interpret = pltpu.InterpretParams(detect_races=True)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=P('core'), out_specs=(P('core'), P()),
                   check_vma=False)
    def prepare(packed):
        prior = jnp.zeros((1, 128), jnp.uint32)
        plan = pallas_final_delivery_plan(packed[0], keep, prior, world_size=2,
            birth_counts=counts, history_from_requests=True, interpret=interpret)
        prepared = pallas_prepare_delivery_exchange(plan, world_size=2,
            include_balance_intervals=True, interpret=interpret)
        return jax.tree.map(lambda value: value[None], prepared), plan.target_counts

    prepared, targets = prepare(jax.device_put(packed, sharding))
    np.testing.assert_array_equal(targets[0, :2], [130, 130])
    np.testing.assert_array_equal(prepared[1][:, 1, :2], [[0, 127], [133, 0]])
    np.testing.assert_array_equal(prepared[5][:, 1, :2], [[0, 0], [3, 0]])
    assert int(prepared[5][1, 0, 0]) == 130
    move_plan = (jax.device_put(prepare_cube555_packed_move_plan(generators), NamedSharding(mesh, P()))
                 if packed_moves else None)
    if compact:
        monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_RETIRE', raising=False)
    else:
        monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_RETIRE', '0')
    monkeypatch.delenv('TPUBS_EXPERIMENTAL_LINE_MOVES', raising=False)
    stage, apply = make_paged_final_delivery(mesh, capacity=capacity,
        final_chunk_width=256 if packed_moves else 128,
        move_count=30, include_balance_intervals=True, interpret=interpret, packed_move_plan=move_plan)
    monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_RETIRE', '0')
    if packed_moves:
        shape = jax.ShapeDtypeStruct(frontier.arena.shape[1:], frontier.arena.dtype)
        assert apply.retirement_block_rows(shape) == (256 if compact else 0)
        assert apply.line_moves is True
    stage_plan = stage(frontier, prepared, targets, old_counts)
    if compact:
        # Block retirement encodes an absolute slot. Ordinary retirement
        # encodes the lane in one physical page, even with compact history.
        stride = capacity if packed_moves else capacity // frontier.page_ids.shape[1]
        assert int(stage_plan.schedule.lane_moves[0].max()) // stride == 29
    np.testing.assert_array_equal(stage_plan.error, [False, False])
    np.testing.assert_array_equal(stage_plan.local_count, [130, 127])
    np.testing.assert_array_equal(stage_plan.outgoing, [3, 0])

    # A bad parent in a local-only chunk still fails the immutable stage.
    payload = prepared[0]
    bad_payload = payload._replace(words=payload.words.at[1, 0, 1].set(old_counts[0]))
    rejected = stage(frontier, (bad_payload, *prepared[1:]), targets, old_counts)
    np.testing.assert_array_equal(rejected.error, [True, True])
    if compact:
        # High parent bits and a move that would truncate to zero must
        # both fail before the compact writer sees a live target.
        for plane, value in ((1, 1), (3, 32 << 16)):
            malformed = payload._replace(words=payload.words.at[1, plane, 1].set(value))
            rejected = stage(frontier, (malformed, *prepared[1:]), targets, old_counts)
            np.testing.assert_array_equal(rejected.error, [True, True])

    # Apply must consume the balance table after a successful immutable stage.
    # Marking the discarded full table invalid also catches replaying all epochs.
    unused = prepared[1].at[:, 2, 0].set(1)
    witness = {}
    if packed_moves:
        from benchmarks.beam_cube555_scale_physical_gate import _fail_after_paged_apply

        apply = _fail_after_paged_apply(apply, witness)
    arena, history, error = apply(frontier, stage_plan, (prepared[0], unused, *prepared[2:]),
                                 targets, old_counts, generators)
    np.testing.assert_array_equal(error, [packed_moves, packed_moves])
    if packed_moves:
        assert frontier.arena.is_deleted() and witness['counts'] == (130, 130)
    for rank, (owner, rows) in enumerate((
        (1, np.arange(130)), (0, np.arange(127)),
    )):
        birth = owners[owner][0]
        parent = rows % old_counts[birth]
        move = rows % 30
        expected = raw[birth, parent[:, None], np.asarray(generators)[move]]
        expected_history = np.stack((parent, np.zeros_like(parent),
                                     (birth << 16) | (owner << 8) | move))
        if rank == 1:
            remote_rows = np.arange(130, 133)
            remote_parent = remote_rows % old_counts[0]
            remote_move = remote_rows % 30
            expected = np.concatenate((expected,
                raw[0, remote_parent[:, None], np.asarray(generators)[remote_move]]))
            expected_history = np.concatenate((expected_history, np.stack((remote_parent,
                np.zeros_like(remote_parent), (1 << 8) | remote_move))), axis=1)
        rank_arena = jax.tree.map(lambda value: value[rank], arena)
        packed_rows = gather_paged_frontier(rank_arena, jnp.arange(130))
        np.testing.assert_array_equal(unpack_cube555_frontier(packed_rows, codec), expected)
        np.testing.assert_array_equal(packed_rows, pack_cube555_frontier(expected, codec))
        if compact:
            assert history.shape == (2, 1, capacity)
            words = np.asarray(history[rank, 0])
            assert np.all(words[:130] & np.uint32(COMPACT_HISTORY_VALID))
            assert not words[130:].any()
            low, route = unpack_final_history_word(words[:130], world_size=2)
            np.testing.assert_array_equal(np.stack((low, np.zeros_like(low), route)), expected_history)
        else:
            np.testing.assert_array_equal(history[rank, :, :130], expected_history)
        if packed_moves:
            np.testing.assert_array_equal(witness['packed'][rank], packed_rows)
            np.testing.assert_array_equal(witness['history'][rank], expected_history)
    assert request_modes and all(mode == packed_moves for mode in request_modes)
