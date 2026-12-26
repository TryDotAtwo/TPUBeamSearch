import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search import (
    BeamSearchResult, ReplayedSolution, plan_permutation_search_geometry, prepare_permutation_search,
)


def test_cube555_geometry_adapts_ring_to_rank_count_and_resident_reserve():
    def plan(ranks, beam):
        return plan_permutation_search_geometry(
            rank_count=ranks, beam_width=beam, move_count=30, state_width=160)

    four = plan(4, 1 << 20)
    assert (four.parents_per_slot, four.rings_per_consume, four.final_chunk_width) == (448, 16, 4096)
    eight = plan(8, 1 << 23)
    assert (eight.parents_per_slot, eight.frontier_capacity, eight.shard_count) == (192, 1 << 20, 64)
    assert (eight.max_live_candidates, eight.receive_capacity, eight.resident_reserve) == (5760, 40320, 16384)
    assert eight.bank_capacity == 65536
    tail = plan(8, (1 << 23) + 1)
    assert tail.frontier_capacity == (1 << 20) + 128
    assert tail.parents_per_slot == 192
    assert plan(8, 1 << 24).parents_per_slot == 128
    assert plan(8, (1 << 24) + 1).bank_capacity == 65536


def test_paged_geometry_trades_a_directory_tile_for_reserve_within_budget():
    options = dict(rank_count=8, move_count=30, state_width=160, reuse_frontier=True)

    def plan(beam=1 << 20, **kwargs):
        return plan_permutation_search_geometry(beam_width=beam, **options, **kwargs)

    auto = plan()
    assert plan(rings_per_consume=16) == auto
    with pytest.raises(ValueError, match="rings_per_consume"):
        plan(rings_per_consume=32)
    assert auto == plan(shard_count=16, parents_per_slot=512)
    assert (auto.bank_capacity, auto.resident_reserve, auto.receive_capacity) == (131072, 8192, 107520)
    assert auto.max_live_candidates == 15360 and auto.candidate_capacity == 16384
    assert auto.bank_capacity == auto.resident_reserve + auto.max_live_candidates + auto.receive_capacity
    assert auto.frontier_capacity == 16 * auto.rings_per_consume * auto.parents_per_slot
    # One fewer complete window per rank still justifies the same pitch.
    # A one-parent tail keeps the aligned batch when it pads fewer slots.
    window = auto.rings_per_consume * auto.parents_per_slot * auto.rank_count
    assert plan(auto.beam_width - window).parents_per_slot == 512
    assert plan(auto.beam_width - 1).parents_per_slot == 512
    assert plan(shard_count=16, parents_per_slot=448).receive_capacity == 94080
    pinned = plan(shard_count=32)
    assert pinned == plan(parents_per_slot=256)
    assert pinned.bank_capacity == pinned.resident_reserve + pinned.max_live_candidates + pinned.receive_capacity
    assert auto.known_device_bytes_per_rank <= pinned.known_device_bytes_per_rank

    # A partly filled second directory tile can make the deeper layout
    # more expensive. Only the smaller 31-shard profile fits this budget.
    small = plan(1_000_000, shard_count=31)
    assert plan(1_000_000) == plan(1_000_000, shard_count=16, parents_per_slot=448)
    budget = small.estimated_device_peak_bytes_per_rank
    limited = plan(1_000_000, hbm_budget_bytes=budget)
    assert limited.shard_count == 31 and limited.estimated_device_peak_bytes_per_rank == budget


@pytest.mark.parametrize('solution_mode,raw_capacity', [(None, 128), ('first', 1024)])
def test_public_single_rank_uses_donor_s5_period(monkeypatch, solution_mode, raw_capacity):
    from tpu_beam_search import beam_permutation_search

    class SessionFactoryReached(Exception):
        pass

    def check_round_configuration(mesh, *, period, shard_count, **_):
        assert (mesh.size, shard_count, period) == (1, 1, 64)
        return object()

    def check_session_configuration(_calls, *, round_state_template, **_):
        assert round_state_template.solved.shape == (1, 10, raw_capacity)
        raise SessionFactoryReached

    monkeypatch.setattr(beam_permutation_search, 'make_sharded_search_calls', check_round_configuration)
    monkeypatch.setattr(beam_permutation_search, 'prepare_sharded_search_session', check_session_configuration)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    with pytest.raises(SessionFactoryReached):
        prepare_permutation_search(
            [[1, 0]], [0, 1], lambda parents, _: jnp.zeros((parents.shape[0], 1)), (),
            mesh=mesh, beam_width=4, max_steps=1, shard_count=1, score_scale=1, score_max_q=2,
            solution_mode=solution_mode)


def test_large_beam_is_checked_against_device_memory_before_ring_sizing():
    with pytest.raises(ValueError, match='two padded frontiers'):
        plan_permutation_search_geometry(
            rank_count=8, beam_width=2_000_000_000, move_count=30, state_width=160,
            hbm_budget_bytes=16 << 30)


def test_public_maximum_beam_requires_full_step_verification_before_preparation(monkeypatch):
    from tpu_beam_search import beam_permutation_search

    def unexpected_preparation(*args, **kwargs):
        pytest.fail('unverified maximum must fail before preparing device calls')

    monkeypatch.setattr(beam_permutation_search, 'make_sharded_search_calls', unexpected_preparation)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    with pytest.raises(ValueError, match='requires full-step capacity verification'):
        prepare_permutation_search(
            [[1, 0]], [0, 1], lambda parents, _: jnp.zeros((parents.shape[0], 1)), (),
            mesh=mesh, beam_width='max', max_steps=1, hbm_budget_bytes=1 << 30)


@pytest.mark.parametrize('reuse_frontier,parents,limit,budget', [
    pytest.param(False, 64, 8_388_608, 784_465_920, id='compact-history'),
    # B1M minus the complete local+peer ring reserve, over 64 shards and 8 ranks.
    pytest.param(True, 256, (1_048_576 - 8 * 30 * 256) * 64 * 8, 16 << 30,
                 id='pinned-resident-ring'),
])
def test_maximum_named_beam_fits_exactly_at_layout_limits(reuse_frontier, parents, limit, budget):
    options = dict(rank_count=8, move_count=30, state_width=160, shard_count=64,
                   parents_per_slot=parents, reuse_frontier=reuse_frontier)
    with pytest.raises(ValueError, match='requires hbm_budget_bytes'):
        plan_permutation_search_geometry(**options, beam_width='max')

    result = plan_permutation_search_geometry(**options, beam_width='max', hbm_budget_bytes=budget)
    assert result.beam_width == limit
    assert (result.shard_count, result.parents_per_slot) == (64, parents)
    with pytest.raises(ValueError, match='cannot fit') as refusal:
        plan_permutation_search_geometry(**options, beam_width=limit + 1, hbm_budget_bytes=budget)
    assert f'largest named-array estimate beam_width={limit:,}' in str(refusal.value)
    assert f'pinned axes: parents_per_slot={parents}, shard_count=64; automatic axes: none' in str(refusal.value)
    assert 'excludes XLA scratch and execution peaks' in str(refusal.value)
    if reuse_frontier:
        assert limit == 505_413_632
        automatic = plan_permutation_search_geometry(
            **(options | {'parents_per_slot': None}), beam_width=limit + 1, hbm_budget_bytes=budget)
        assert (automatic.beam_width, automatic.parents_per_slot) == (limit + 1, 192)
    else:
        # 1,048,576 compact rows/rank and 64 two-bank shards of 32,768 records.
        assert result.known_device_bytes_per_rank == budget
        with pytest.raises(ValueError, match='cannot fit') as minimum_refusal:
            plan_permutation_search_geometry(**options, beam_width=1, hbm_budget_bytes=50_000)
        assert 'largest named-array estimate' not in str(minimum_refusal.value)


def test_paged_capacity_counts_compact_history_until_first_wide_tile(monkeypatch):
    monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_HISTORY', raising=False)
    options = dict(rank_count=8, move_count=30, state_width=160, shard_count=64,
                   parents_per_slot=64, reuse_frontier=True)
    rows = 1 << 20
    # Packed arena, locator and page IDs, six words of temporary and history
    # data, and 64 pairs of banks with resident histograms.
    resident = 2 * 64 * (10 * 32768 + 256) * 4
    budget = rows * (96 + 4 + 6 * 4) + rows // 128 * 4 + resident
    limit = plan_permutation_search_geometry(**options, beam_width='max', hbm_budget_bytes=budget)
    assert (limit.beam_width, limit.known_device_bytes_per_rank) == (8 * rows, budget)
    wide = plan_permutation_search_geometry(**options, beam_width=8 * rows + 1)
    assert wide.frontier_capacity == rows + 128
    assert wide.known_device_bytes_per_rank == resident + (rows + 128) * (96 + 4 + 8 * 4) + (rows // 128 + 1) * 4
    monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_HISTORY', '0')
    control = plan_permutation_search_geometry(**options, beam_width=8 * rows)
    assert control.known_device_bytes_per_rank == budget + 8 * rows


def test_maximum_named_beam_searches_beyond_the_row_dma_layout_boundary():
    options = dict(rank_count=4, move_count=30, state_width=160, shard_count=64,
                   parents_per_slot=64, hbm_budget_bytes=5 << 29)
    boundary = 16_777_216
    with pytest.raises(ValueError, match='cannot fit'):
        plan_permutation_search_geometry(**options, beam_width=boundary)
    indexed = plan_permutation_search_geometry(**options, beam_width=boundary + 1)
    assert indexed.known_device_bytes_per_rank == 2_130_882_048

    result = plan_permutation_search_geometry(**options, beam_width='max')
    assert (result.beam_width, result.known_device_bytes_per_rank) == (23_139_328, 2_684_341_248)
    assert (result.shard_count, result.parents_per_slot) == (64, 64)
    with pytest.raises(ValueError, match='cannot fit'):
        plan_permutation_search_geometry(**options, beam_width=result.beam_width + 1)


@pytest.mark.parametrize('width, shards, bank, parents', [
    (24_000_000, 4, 1048576, 256),
    (32_000_000, 2, 2097152, 256),
    (100_000_000, 4, 4194304, 256),
    (130_000_000, 4, 4194304, 256),
    (236_978_176, 4, 8388608, 256),
])
def test_bulk_geometry_compares_larger_banks_with_more_shards(width, shards, bank, parents):
    options = dict(rank_count=8, beam_width=width, move_count=30, state_width=160)
    plan = plan_permutation_search_geometry(**options, hbm_budget_bytes=16 << 30)
    assert (plan.shard_count, plan.bank_capacity, plan.parents_per_slot) == (shards, bank, parents)
    assert plan.receive_capacity == 7 * parents * 30
    assert plan.resident_reserve + plan.max_live_candidates + plan.receive_capacity <= bank
    exact = plan_permutation_search_geometry(
        **options, shard_count=shards, parents_per_slot=parents,
        hbm_budget_bytes=plan.estimated_device_peak_bytes_per_rank)
    assert exact.known_device_bytes_per_rank == plan.known_device_bytes_per_rank
    with pytest.raises(ValueError, match='resident A/B and an aligned local and peer ring'):
        plan_permutation_search_geometry(
            **options, shard_count=shards, parents_per_slot=parents,
            hbm_budget_bytes=plan.estimated_device_peak_bytes_per_rank - 1)
    if width == 236_978_176:
        # Manual historical profiles remain available. Automatic profiles now
        # compare banks beyond1M; these choices predict work, not physical speed.
        manual = plan_permutation_search_geometry(
            **options, shard_count=64, parents_per_slot=256, hbm_budget_bytes=16 << 30)
        assert (manual.shard_count, manual.bank_capacity, manual.parents_per_slot) == (64, 524288, 256)
        assert manual.resident_reserve + manual.max_live_candidates + manual.receive_capacity == 524288
        assert manual.known_device_bytes_per_rank - plan.known_device_bytes_per_rank == 122880


def test_bulk_geometry_compares_deeper_banks_before_smaller_banks_are_full():
    limit = (524288 - 8 * 64 * 30) * 64 * 8
    options = dict(rank_count=8, move_count=30, state_width=160, hbm_budget_bytes=32 << 30)
    at_limit = plan_permutation_search_geometry(**options, beam_width=limit)
    assert (at_limit.shard_count, at_limit.bank_capacity, at_limit.parents_per_slot) == (4, 8388608, 256)
    explicit = plan_permutation_search_geometry(**options, beam_width=limit + 1, shard_count=64)
    assert (explicit.shard_count, explicit.bank_capacity) == (64, 1048576)
    above = plan_permutation_search_geometry(**options, beam_width=limit + 1)
    assert (above.shard_count, above.bank_capacity) == (4, 8388608)
    assert above.resident_reserve + above.max_live_candidates + above.receive_capacity <= above.bank_capacity


def test_paged_bulk_ranker_prefers_supported_sibling_widths_and_preserves_manual_axes():
    options = dict(rank_count=8, move_count=30, state_width=160,
                   reuse_frontier=True, hbm_budget_bytes=16 << 30)

    def layout(width, **pins):
        plan = plan_permutation_search_geometry(**options, beam_width=width, **pins)
        assert plan.resident_reserve + 8 * plan.parents_per_slot * 30 <= plan.bank_capacity
        return plan.shard_count, plan.bank_capacity, plan.parents_per_slot

    # Use the full eight-source wave; the first extra parent forces a new
    # bank size or a different shard count even after rounding to 128 rows.
    def limit(shards, bank):
        return 8 * shards * (bank - 8 * 256 * 30)

    assert layout(100_000_000) == (32, 524288, 256)
    assert layout(limit(32, 524288)) == (32, 524288, 256)
    assert layout(limit(32, 524288) + 1) == (32, 1048576, 256)
    assert layout(236_978_176, parents_per_slot=256) == (32, 1048576, 256)
    assert layout(236_978_176, shard_count=64, parents_per_slot=256) == (64, 524288, 256)
    assert layout(236_978_176, shard_count=4, parents_per_slot=256) == (4, 8388608, 256)
    assert layout(limit(32, 1048576)) == (32, 1048576, 256)
    assert layout(limit(32, 1048576) + 1) == (64, 1048576, 256)
    assert layout(300_000_000) == (64, 1048576, 448)
    assert layout(300_000_000, parents_per_slot=256) == (64, 1048576, 256)
    assert layout(300_000_000, shard_count=64, parents_per_slot=448) == (64, 1048576, 448)
    assert layout(300_001_024) == (64, 1048576, 448)
    two_waves = 8 * 64 * (1048576 - 2 * 8 * 30 * 448)
    assert layout(two_waves) == (64, 1048576, 448)
    assert layout(two_waves + 1) == (64, 1048576, 256)
    assert layout(two_waves + 1, parents_per_slot=448) == (64, 1048576, 448)
    assert layout(470_253_568) == (64, 1048576, 256)
    assert layout(limit(64, 1048576)) == (64, 1048576, 256)
    assert layout(limit(64, 1048576) + 1) == (32, 2097152, 256)
    assert layout(limit(32, 2097152)) == (32, 2097152, 256)
    assert layout(limit(32, 2097152) + 1) == (32, 2097152, 192)


def test_paged_geometry_budgets_the_selected_carrier_step_before_preparation():
    options = dict(rank_count=8, beam_width=505_413_632, move_count=30, state_width=160,
                   parents_per_slot=256, reuse_frontier=True)
    steady = plan_permutation_search_geometry(**options, shard_count=64)
    stepped = plan_permutation_search_geometry(**options, shard_count=65)
    f = 63_176_704
    arena = 100 * f + 4 * (f // 128)
    # 2*S*B crosses 2**27 at shard65. The four-plane carrier doubles,
    # while the original named bank total grows by only one shard pair.
    stable_phases, step_phases = dict(steady.device_memory_phases), dict(stepped.device_memory_phases)
    assert stable_phases['final_compact'] == arena + 4_328_522_264
    assert step_phases['final_compact'] == arena + 6_534_857_752
    assert stable_phases['final_route'] == arena + 4_294_967_296
    budget = arena + 8_589_934_592
    assert step_phases['final_route'] == budget == stepped.estimated_device_peak_bytes_per_rank
    assert stepped.known_device_bytes_per_rank < budget
    exact = plan_permutation_search_geometry(**options, shard_count=65, hbm_budget_bytes=budget)
    assert exact == stepped.__class__(**(stepped.__dict__ | {'device_memory_budget_bytes': budget}))
    with pytest.raises(ValueError, match='cannot fit'):
        plan_permutation_search_geometry(**options, shard_count=65, hbm_budget_bytes=budget - 1)
    maximum = plan_permutation_search_geometry(
        **(options | {'beam_width': 'max'}), shard_count=65, hbm_budget_bytes=budget)
    assert maximum.beam_width == 505_413_632


def test_paged_geometry_larger_bank_keeps_the_complete_resident_and_peer_reserve():
    options = dict(rank_count=8, move_count=30, state_width=160, parents_per_slot=256,
                   shard_count=32, reuse_frontier=True, hbm_budget_bytes=16 << 30)
    # One 2M sibling per selected shard: H=2M - 8*256*30.
    limit = 521_142_272
    result = plan_permutation_search_geometry(**options, beam_width=limit)
    assert (result.bank_capacity, result.resident_reserve,
            result.max_live_candidates, result.receive_capacity) == (2_097_152, 2_035_712, 7680, 53760)
    assert sum((result.resident_reserve, result.max_live_candidates,
                result.receive_capacity)) == result.bank_capacity
    # The unsorted request2 fallback is one sibling pair, not all32 shards.
    arena = 100 * result.frontier_capacity + 4 * (result.frontier_capacity // 128)
    assert dict(result.device_memory_phases)['resident_work'] == arena + 5_368_774_656 + 469_762_048
    with pytest.raises(ValueError, match='cannot fit'):
        plan_permutation_search_geometry(**options, beam_width=limit + 1)


@pytest.mark.parametrize('radius,disk,collect', [
    pytest.param(0, False, False, id='False-0'),
    pytest.param(1, False, False, id='False-1'),
    pytest.param(0, True, False, id='True-0'),
    pytest.param(1, True, False, id='True-1'),
    pytest.param(1, True, True, id='k1-disk-collect'),
])
def test_public_permutation_search_reuses_preparation_and_replays_distinct_starts(radius, disk, collect, tmp_path,
                                                                                monkeypatch):
    wide_disk = disk and radius == 0
    if wide_disk:
        # Exercise the ordinary wide-device -> packed-disk publisher at a
        # bounded test shape; the other disk cases retain uint32 compact history.
        from tpu_beam_search import beam_history
        monkeypatch.setattr(beam_history, 'COMPACT_HISTORY_PARENT_CAPACITY', 0)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    width = 9
    goal = np.arange(width, dtype=np.uint8)
    generators = np.tile(np.arange(width, dtype=np.int32), (4, 1))
    for move in range(4):
        left = 2 * move
        generators[move, left:left + 2] = (left + 1, left)

    @jax.jit
    def score_ring(parents, weights):
        assert parents.shape[1] == width
        moves, target = weights
        return jnp.sum(jnp.take(parents, moves, axis=1) != target, axis=2).astype(jnp.float32)

    session = prepare_permutation_search(
        generators, goal, score_ring, (generators, goal), mesh=mesh,
        beam_width=7, max_steps=3, touch_bfs_radius=radius,
        score_scale=1, score_max_q=width, sparse_s2=radius == 0,
        stop_on_found=not collect, interpret=True)
    expected_depth = 2 if collect else 2 - radius
    expected_status = 'depth_limit' if collect else 'stop'
    histories = []
    for moves in ((0, 1, 2), (1, 2, 3)):
        start = goal.copy()
        for move in moves:
            start = start[generators[move]]
        result, solutions = session.search(start, history_directory=tmp_path / 'history' if disk else None)
        assert isinstance(result, BeamSearchResult) and result.status == expected_status
        assert result.published.depth == result.depths_completed == expected_depth
        assert result.published.counts == ((4, 7)[expected_depth - 1],)
        assert solutions and all(isinstance(solution, ReplayedSolution) for solution in solutions)
        if collect:
            assert len(solutions) == 6
        for solution in solutions:
            assert tuple(sorted(solution.path.moves)) == moves
            assert len(solution.path.suffix_moves) == radius
            assert solution.replay.reached_goal and solution.replay.final_state == tuple(goal)
        history = result.published.history
        histories.append(history)
        previous = [start]
        for depth in range(result.depths_completed):
            count = (4, 7)[depth]
            layer = []
            for index in range(count):
                entry = history.read_entry(0, depth, index)
                layer.append(previous[entry.parent_idx][generators[entry.route_packed & 255]])
            assert len({row.tobytes() for row in layer}) == count
            previous = layer
        np.testing.assert_array_equal(result.published.frontiers[0][:len(previous), :width], previous)
    assert histories[0] is not histories[1]
    if disk:
        assert histories[0].directory != histories[1].directory
        assert all(history.directory.is_dir() for history in histories)
        if wide_disk:
            for history in histories:
                assert sorted(path.stat().st_size for path in history.directory.glob('layer-*/rank-*')) == [20, 35]
                assert not list(history.directory.rglob('*.wide'))
    else:
        assert all(history.directory is None for history in histories)

    epoch = session._session.pool.next_epoch
    if disk:
        invalid_directory = tmp_path / 'not-a-directory'
        invalid_directory.write_text('occupied')
        with pytest.raises(FileExistsError):
            session.search(goal, history_directory=invalid_directory)
        assert session._session.pool.next_epoch == epoch
    with pytest.raises(ValueError, match='integer bytes'):
        session.search([*goal[:-1], 256])
    with pytest.raises(ValueError, match='multiset'):
        session.search([*goal[:-1], 0])
    solved, paths = session.search(goal.tolist())
    assert solved.status == 'already_at_goal'
    assert len(paths) == 1 and paths[0].path.moves == () and paths[0].replay.reached_goal
    assert session._session.pool.next_epoch == epoch
    assert all(state == 'Free' for _, state in session._session.pool.snapshot())


def test_explicit_first_prefers_shorter_touch_path_and_reuses_the_session():
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    session = prepare_permutation_search(
        [[0, 1], [1, 0]], [0, 1], lambda parents, _: jnp.zeros((parents.shape[0], 2)), (),
        mesh=mesh, beam_width=4, max_steps=2, touch_bfs_radius=1, score_scale=1,
        score_max_q=2, interpret=True, solution_mode='first', stop_on_found=False)
    # Move 0 reaches a one-step neighbor. Move 1 reaches the goal directly.
    result, solutions = session.search([1, 0])
    assert result.status == 'stop' and result.depths_completed == 0
    assert result.solved.attempted_by_rank == (2,)
    assert len(solutions) == 1 and result.solved.hits == (solutions[0].path.hit,)
    assert solutions[0].path.moves == (1,) and solutions[0].replay.reached_goal
    root, solutions = session.search([0, 1])
    assert root.status == 'already_at_goal' and not root.solved.hits
    assert len(solutions) == 1 and solutions[0].path.moves == ()


def test_explicit_first_reduces_competing_ranks_after_drain_and_rejects_failed_hits(monkeypatch):
    from tpu_beam_search import beam_depth_driver as driver, beam_permutation_search as public
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import HistoryEntry

    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('requires JAX_NUM_CPU_DEVICES=2')
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    goal = np.arange(6, dtype=np.uint8)
    moves = np.array([[1, 0, 2, 3, 4, 5], [0, 1, 3, 2, 4, 5], [0, 1, 2, 3, 5, 4]], np.int32)
    start = goal[moves[0]][moves[1]]

    def prepare(*args, **kwargs):
        assert not kwargs['stop_on_found']  # keep all rings eligible until the depth vote
        return driver.make_sharded_search_calls(*args, **kwargs)

    monkeypatch.setattr(public, 'make_sharded_search_calls', prepare)
    session = prepare_permutation_search(
        moves, goal, lambda parents, _: jnp.zeros((parents.shape[0], 3)), (),
        mesh=mesh, beam_width=4, max_steps=2, score_scale=1, score_max_q=6,
        solution_mode='first', solved_capacity=128)

    # Seed two local rank roots of a second depth. Rank 0 parent 1 solves
    # via (0,1); rank 1 parent 0 solves via (1,0) and wins before route.
    old = []
    def seeded_depth(start, *, history):
        frontiers, records = [], []
        for device, prefixes in zip(devices, ((2, 0), (1,)), strict=True):
            local = np.zeros(session._session.final_state_template.frontier.shape[1:], np.uint8)
            local[:len(prefixes), :6] = start[moves[list(prefixes)]]
            frontiers.append(jax.device_put(local, device))
            records.append(tuple((idx, HistoryEntry(0, move)) for idx, move in enumerate(prefixes)))
        history.append_all_rank_layer(records, target_counts=(2, 1), depth=0)
        old.append(PublishedBeamDepth(1, tuple(frontiers), (2, 1), history))
        return old[-1]

    def drained(_calls, _pool, state, *_args, **kwargs):
        assert int(kwargs['depth'][0]) == 2
        controls = np.zeros(state.solved_control.shape, np.uint32)
        arena = np.zeros(state.solved.shape, np.uint32)
        controls[:, (0, 2), 0] = 1
        arena[0, 4, :] = 1
        arena[0, 7:9, :] = np.array([[1], [2]])
        arena[1, 7:9, 0] = (0x10100, 2)
        if status == 'solved_overflow':
            controls[0, :2, 0] = (129, 1)
        error = state.error.at[:, 0, 0].set(int(status == 'error'))
        return state._replace(solved=jnp.asarray(arena), solved_control=jnp.asarray(controls),
                              error=error), ()

    monkeypatch.setattr(session._session, '_initial_depth', seeded_depth)
    monkeypatch.setattr(driver, 'run_sharded_frontier_depth', drained)
    for status in ('error', 'solved_overflow', 'stop'):
        result, solutions = session.search(start)
        assert result.status == status and result.published is old[-1]
        assert result.solved.overflow_by_rank == (status == 'solved_overflow', False)
        assert result.solved.hits == tuple(solution.path.hit for solution in solutions)
        if status != 'stop':
            assert not solutions
    assert result.solved.attempted_by_rank == (1, 1)
    assert np.all(np.asarray(result.round_state.stop)[:, 0, 0] == 1)
    assert len(solutions) == 1 and solutions[0].path.hit.rank == 1
    assert solutions[0].path.moves == (1, 0) and solutions[0].replay.reached_goal


def test_public_bounded_collection_stops_before_publishing_the_terminal_depth():
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    goal = np.arange(8, dtype=np.uint8)
    generators = np.arange(8, dtype=np.int32).reshape(1, 8).repeat(4, axis=0)
    for move in range(4):
        left = 2 * move
        generators[move, left:left + 2] = (left + 1, left)

    @jax.jit
    def score_ring(parents, weights):
        moves, target = weights
        return jnp.sum(jnp.take(parents, moves, axis=1) != target, axis=2).astype(jnp.float32)

    session = prepare_permutation_search(
        generators, goal, score_ring, (generators, goal), mesh=mesh,
        beam_width=7, max_steps=5, touch_bfs_radius=1, score_scale=1,
        score_max_q=8, interpret=True, solution_mode='collect', max_collected_solutions=3)
    histories = []
    for scramble, expected_status, raw_hits in (
            ((0, 1), 'collection_window', 4), ((1, 2, 3), 'collection_capacity', 6)):
        start = goal
        for move in scramble:
            start = start[generators[move]]
        epoch = session._session.pool.next_epoch
        result, solutions = session.search(start)
        assert result.status == expected_status
        assert result.depths_completed == result.published.depth == 1
        assert result.published.counts == (4,)
        assert result.round_state.solved.shape[-1] == 1024
        assert result.solved.attempted_by_rank == (raw_hits,)
        assert result.solved.overflow_by_rank == (False,)
        assert result.solved.hits == tuple(solution.path.hit for solution in solutions)
        history = result.published.history
        histories.append(history)
        prefix_moves = [history.read_entry(0, 0, parent).route_packed & 255 for parent in range(4)]
        np.testing.assert_array_equal(result.published.frontiers[0][:4, :8], start[generators[prefix_moves]])
        # The donor orders same-length hits by parent index and then move.
        expected = [(0, 1), (1, 0)] if len(scramble) == 2 else [
            (prefix, move, next(item for item in scramble if item not in (prefix, move)))
            for prefix in prefix_moves if prefix in scramble
            for move in scramble if move != prefix
        ][:3]
        assert [solution.path.moves for solution in solutions] == expected
        assert all(solution.replay.reached_goal for solution in solutions)
        assert session._session.pool.next_epoch == epoch + 2
        assert all(state == 'Free' for _, state in session._session.pool.snapshot())
    assert histories[0] is not histories[1]


def test_public_scalar_child_search_uses_bn_keys_and_replays_both_paths():
    from tpu_beam_search.stream1_architecture import Stream1Architecture
    from tpu_beam_search.stream1_inference import (
        make_jitted_stream1_inference, stream1_weights_from_pytorch_state_dict,
    )

    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    goal = np.arange(8, dtype=np.uint8)
    moves = np.tile(np.arange(8, dtype=np.int32), (4, 1))
    positions = np.arange(0, 8, 2)
    moves[np.arange(4), positions], moves[np.arange(4), positions + 1] = positions + 1, positions
    start = goal[moves[0]][moves[1]][moves[2]]

    # Each active swap contributes a distinct bit to the regression score.
    first = np.zeros((4, 64), np.float32)
    first[np.arange(4), positions * 8 + positions + 1] = 1
    identity = np.eye(4, dtype=np.float32)
    checkpoint = {'output_layer.weight': np.array([[0.25, 0.5, 1, 2]], np.float32),
                  'output_layer.bias': np.zeros(1, np.float32)}
    for linear, bn, kernel, bias, mean, scale, shift in (
            ('input_layer', 'bn1', first, 3, 3, 4, 1),
            ('hidden_layer', 'bn2', identity, 2, 3, 2, 0),
            ('residual_blocks.0.fc1', 'residual_blocks.0.bn1', identity, 5, 5, 2, 0),
            ('residual_blocks.0.fc2', 'residual_blocks.0.bn2', identity, 7, 7, 2, 0)):
        checkpoint[f'{linear}.weight'] = kernel
        for key, value in ((f'{linear}.bias', bias), (f'{bn}.running_mean', mean),
                           (f'{bn}.running_var', 4), (f'{bn}.weight', scale), (f'{bn}.bias', shift)):
            checkpoint[key] = np.full(4, value, np.float32)
    architecture = Stream1Architecture.from_pytorch_state_dict(
        checkpoint, STATE_LEN=8, STATE_STORAGE_LEN=8, NUM_CLASSES=8)
    weights = stream1_weights_from_pytorch_state_dict(checkpoint, architecture, BN_EPSILON=0)
    scorer = make_jitted_stream1_inference(
        architecture, bm=128, bk_input=128, bn_input=128, bk_hidden=128, bn_hidden=128,
        bk_residual=128, bn_residual=128, bk_output=128, bn_output=128, interpret=True)
    session = prepare_permutation_search(
        moves, goal, scorer, weights, mesh=mesh, beam_width=2, max_steps=3,
        score_mode='scalar_children', score_scale=1, score_max_q=15, interpret=True,
        rings_per_consume=2)
    prepared = session._session
    frontier = np.zeros(prepared.final_state_template.frontier.shape, np.uint8)
    frontier[0, 0, :goal.size] = start
    ring = prepared.calls.frontier_calls.producer(
        jax.device_put(frontier, prepared.final_state_template.frontier.sharding),
        jnp.array([1], jnp.uint32), jnp.array([0], jnp.uint32),
        prepared.weights, prepared.generators, prepared.central, prepared.zobrist, None, None)
    np.testing.assert_array_equal(ring.batch.words[0, 6, :4], [6, 5, 3, 15])
    np.testing.assert_array_equal(ring.batch.words[0, 7, :4], np.arange(4))

    result, solutions = session.search(start)
    assert result.status == 'stop' and result.published.depth == result.depths_completed == 2
    assert result.published.counts == (2,)
    history = result.published.history
    states = [start]
    for depth, expected in enumerate(([3, 5], [1, 2])):
        entries = [history.read_entry(0, depth, i) for i in range(2)]
        states = [states[entry.parent_idx][moves[entry.route_packed & 255]] for entry in entries]
        keys = (np.asarray(states)[:, positions] != goal[positions]) @ np.array([1, 2, 4, 8])
        np.testing.assert_array_equal(np.sort(keys), expected)
    np.testing.assert_array_equal(result.published.frontiers[0][:2, :goal.size], states)
    assert {solution.path.moves for solution in solutions} == {(2, 0, 1), (2, 1, 0)}
    assert all(solution.replay.reached_goal and solution.replay.final_state == tuple(goal)
               for solution in solutions)


def test_public_scalar_child_search_rejects_q_shaped_model_output():
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    session = prepare_permutation_search(
        [[1, 0, 2], [0, 2, 1]], [0, 1, 2],
        lambda rows, _: jnp.zeros((rows.shape[0], 2), jnp.float32), (),
        mesh=mesh, beam_width=2, max_steps=2, score_mode='scalar_children', interpret=True)
    with pytest.raises(ValueError, match='scalar child scorer must return'):
        session.search([2, 0, 1])
