"""Host-level search boundaries and independent replay for the bounded API."""
import numpy as np
import pytest

from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore
from tpu_beam_search.stream1_architecture import Stream1Architecture


def fixture():
    arch = Stream1Architecture(STATE_LEN=3, STATE_STORAGE_LEN=128, NUM_CLASSES=3,
        HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    parents = np.zeros((4, 16, 128), np.uint8)
    parents[0, 0, :3] = [0, 1, 2]
    counts = np.array([1, 0, 0, 0], np.uint32)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[1, :3] = [2, 0, 1]
    central = np.zeros(128, np.uint8)
    central[:3] = [1, 2, 0]
    zobrist = np.zeros((4, 128 * 3), np.uint32)
    return arch, parents, counts, generators, central, zobrist


def test_input_validation_rejects_wrong_multiset_on_any_active_rank():
    from tpu_beam_search.beam_search_api import validate_search_inputs

    arch, parents, counts, generators, central, zobrist = fixture()
    parents[1, 0, :3] = [2, 0, 1]
    parents[3, :8, :3] = [0, 1, 2]
    parents[3, 7, :3] = [0, 0, 2]
    counts[:] = [1, 1, 0, 8]
    with pytest.raises(ValueError, match=r'multiset.*rank 3.*parent 7'):
        validate_search_inputs(parents, counts, generators, central, zobrist, arch,
            parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2)
    # The same row is padding once it is outside that rank's count.
    counts[3] = 7
    validate_search_inputs(parents, counts, generators, central, zobrist, arch,
        parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2)


def test_input_validation_accepts_repeated_values_and_256_classes_in_wide_states():
    from tpu_beam_search.beam_search_api import validate_search_inputs

    arch = Stream1Architecture(STATE_LEN=150, STATE_STORAGE_LEN=256, NUM_CLASSES=256,
        HIDDEN1=2, HIDDEN2=2, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    parents = np.zeros((4, 2, 256), np.uint8)
    central = np.zeros(256, np.uint8)
    central[:150] = np.tile(np.array([0, 7, 255], np.uint8), 50)
    parents[0, 0, :150] = central[:150][::-1]
    parents[2, 0, :150] = np.roll(central[:150], 1)
    counts = np.array([1, 0, 1, 0], np.uint32)
    generators = np.broadcast_to(np.arange(256, dtype=np.int32), (2, 256)).copy()
    zobrist = np.zeros((4, 256 * 256), np.uint32)
    options = dict(parent_batch=2, bank_capacity=128, beam_width=4, max_depth=2)
    validate_search_inputs(parents, counts, generators, central, zobrist, arch, **options)
    parents[2, 0, 149] = 255 if parents[2, 0, 149] != 255 else 7
    with pytest.raises(ValueError, match=r'multiset.*rank 2.*parent 0'):
        validate_search_inputs(parents, counts, generators, central, zobrist, arch, **options)


def test_input_validation_checks_all_chunks_of_a_large_frontier():
    from tpu_beam_search.beam_search_api import validate_search_inputs

    arch, parents, counts, generators, central, zobrist = fixture()
    parents = np.pad(parents, ((0, 0), (0, 4080), (0, 0)))
    parents[2, :3001, :3] = [0, 1, 2]
    parents[2, 3000, :3] = [0, 1, 1]
    counts[2] = 3001
    with pytest.raises(ValueError, match=r'multiset.*rank 2.*parent 3000'):
        validate_search_inputs(parents, counts, generators, central, zobrist, arch,
            parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2)


def test_input_multiset_match_does_not_claim_group_reachability():
    from tpu_beam_search.beam_search_api import validate_search_inputs

    arch, parents, counts, generators, central, zobrist = fixture()
    generators[:] = np.arange(128, dtype=np.int32)  # Both moves are identity.
    assert not np.array_equal(parents[0, 0], central)
    validate_search_inputs(parents, counts, generators, central, zobrist, arch,
        parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2)


def default_geometry_fixture(move_count, parent_capacity=128):
    """An empty search still exercises the real public geometry validation."""
    import jax.numpy as jnp
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Weights

    arch = Stream1Architecture(STATE_LEN=3, STATE_STORAGE_LEN=128, NUM_CLASSES=3,
        HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=move_count)
    parents = np.zeros((4, parent_capacity, 128), np.uint8)
    counts = np.zeros(4, np.uint32)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (move_count, 128)).copy()
    central = np.zeros(128, np.uint8)
    zobrist = np.zeros((4, 128 * 3), np.uint32)
    dense = lambda rows, cols: DenseWeights(jnp.zeros((rows, cols), jnp.bfloat16),
                                            jnp.zeros((cols,), jnp.bfloat16))
    weights = Stream1Weights(dense(9, 128), dense(128, 128), (), dense(128, move_count))
    return dict(parents=parents, counts=counts, generators=generators, central=central,
                zobrist=zobrist, weights=weights, architecture=arch,
                beam_width=4 * parent_capacity, max_depth=0)


@pytest.mark.parametrize(('move_count', 'parent_capacity'), [(3, 128), (24, 128),
                                                               (30, 127), (32, 1024)])
def test_public_search_defaults_accept_supported_move_counts_and_frontier_sizes(move_count, parent_capacity):
    from tpu_beam_search.beam_search_api import search_model_frontiers

    result = search_model_frontiers(**default_geometry_fixture(move_count, parent_capacity))
    assert result.status == 'exhausted'
    assert result.counts == (0, 0, 0, 0)


def test_public_search_auto_geometry_respects_one_explicit_dimension():
    from tpu_beam_search.beam_search_api import search_model_frontiers

    assert search_model_frontiers(**default_geometry_fixture(32), parent_batch=4).status == 'exhausted'
    assert search_model_frontiers(**default_geometry_fixture(24), bank_capacity=128,
                                  inference_batch=128).status == 'exhausted'


def test_whole_ring_geometry_reserves_all_local_and_remote_candidates():
    from tpu_beam_search.beam_search_api import _empty_depth_inputs, validate_search_inputs

    arch, parents, counts, generators, central, zobrist = fixture()
    options = dict(parent_batch=16, bank_capacity=256, beam_width=4, max_depth=2,
                   experimental_ring_slots=2)
    assert validate_search_inputs(parents, counts, generators, central, zobrist,
                                  arch, **options) == 192
    with pytest.raises(ValueError, match='reserve'):
        validate_search_inputs(parents, counts, generators, central, zobrist,
            arch, **{**options, 'bank_capacity': 128})
    arrays = _empty_depth_inputs(parents, counts, generators, central, zobrist,
        bank_capacity=256, beam_width=4, depth=1, bins=8, neutral_capacity=256)
    assert arrays[9].shape == (4, 8, 256)
    np.testing.assert_array_equal(arrays[9][:, 6], 0xffffffff)


def test_public_search_does_not_replace_explicit_invalid_geometry():
    from tpu_beam_search.beam_search_api import search_model_frontiers

    with pytest.raises(ValueError):
        search_model_frontiers(**default_geometry_fixture(24), parent_batch=16, bank_capacity=128)


@pytest.mark.parametrize('move_count', [2, 24, 32])
def test_automatic_bank_leaves_room_for_resident_records_after_reserving_a_round(move_count):
    from tpu_beam_search.beam_search_api import _resolve_search_geometry

    batch, capacity = _resolve_search_geometry(4096, move_count, 128, 1, None, None, 128)
    # A bank equal to the all-rank reserve can only admit into an empty bank.
    # As soon as both banks contain survivors, no subsequent round can fit.
    assert capacity > 4 * batch * move_count


def test_validates_permutations_padding_and_values_before_hardware_setup():
    from tpu_beam_search.beam_search_api import validate_search_inputs
    arch, parents, counts, generators, central, zobrist = fixture()
    validate_search_inputs(parents, counts, generators, central, zobrist, arch,
                           parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2)
    broken = generators.copy()
    broken[1, 0] = 0
    with pytest.raises(ValueError, match='permutation'):
        validate_search_inputs(parents, counts, broken, central, zobrist, arch,
                               parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2)
    broken = parents.copy()
    broken[0, 0, 3] = 1
    with pytest.raises(ValueError, match='padding'):
        validate_search_inputs(broken, counts, generators, central, zobrist, arch,
                               parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2)
    with pytest.raises(ValueError, match='reserve'):
        validate_search_inputs(parents, counts, generators, central, zobrist, arch,
                               parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2,
                               receive_capacity=120)


def test_two_depth_solution_uses_source_ranks_and_replays():
    from tpu_beam_search.beam_search_api import replay_solved_record
    arch, parents, _, generators, central, _ = fixture()
    history = RankHistoryStore(world_size=4)
    # Rank 2 target 0 was generated from rank 0 parent 0 by move 1.
    history.append_all_rank_layer([[], [], [(0, HistoryEntry(0, 1))], []],
                                  target_counts=[0, 0, 1, 0], depth=0)
    # The solved child is generated by rank 2 parent 0 with move 1.
    record = np.zeros(10, np.uint32)
    record[7] = (2 << 16) | 1
    record[8] = 2
    solution = replay_solved_record(record, depth=2, history=history,
                                    initial_parents=parents, initial_counts=(1, 0, 0, 0),
                                    generators=generators, central=central)
    assert (solution.origin_rank, solution.origin_parent, solution.moves) == (0, 0, (1, 1))
    record[7] = (2 << 16) | 0
    with pytest.raises(ValueError, match='replay'):
        replay_solved_record(record, depth=2, history=history,
                             initial_parents=parents, initial_counts=(1, 0, 0, 0),
                             generators=generators, central=central)


def test_larger_beam_allocates_multiple_frontier_and_history_tiles():
    from tpu_beam_search.beam_search_api import _empty_depth_inputs, validate_search_inputs
    arch, parents, counts, generators, central, zobrist = fixture()
    parents = np.pad(parents, ((0, 0), (0, 240), (0, 0)))
    validate_search_inputs(parents, counts, generators, central, zobrist, arch,
                           parent_batch=16, bank_capacity=512, beam_width=1000, max_depth=2)
    args = _empty_depth_inputs(parents, counts, generators, central, zobrist,
                               bank_capacity=512, beam_width=1000, depth=1, bins=8)
    destination = args[-1]
    assert destination.frontier.shape == (4, 256, 128)
    assert destination.history.shape == (4, 2, 5, 128)
    assert destination.response_marks.shape == (4, 1, 256)
    assert destination.history_marks.shape == (4, 1, 256)


def test_touch_configuration_builds_bounded_goal_neighborhood_and_k2_table():
    from tpu_beam_search.beam_search_api import _prepare_touch_search
    arch, _, _, generators, central, _ = fixture()
    zobrist = np.random.default_rng(11).integers(0, 2**32, (4, 128 * 3), dtype=np.uint32)
    zobrist[:, 9:] = 0
    options = dict(k1_radius=1, k2_radius=1, k1_bucket_count=8,
                   k1_max_entries=16, k2_max_count=3)
    neighborhood, suffixes = _prepare_touch_search(generators, central, zobrist, arch, **options)
    assert neighborhood.table.count > 0
    assert neighborhood.table.bucket_count == 8
    assert suffixes.count == 3 and suffixes.radius == 1
    disabled = dict(options, k1_radius=0, k2_radius=0)
    assert _prepare_touch_search(generators, central, zobrist, arch, **disabled) == (None, None)
    no_k1, k2_only = _prepare_touch_search(generators, central, zobrist, arch,
                                           **dict(options, k1_radius=0))
    assert no_k1 is None and k2_only.count == 3
    with pytest.raises(ValueError, match='suffix count'):
        _prepare_touch_search(generators, central, zobrist, arch, **dict(options, k2_max_count=2))
    with pytest.raises(ValueError, match='touch configuration'):
        _prepare_touch_search(generators, central, zobrist, arch, **dict(options, k1_max_entries=0))


@pytest.mark.parametrize(('limit', 'k1', 'k2', 'expected'), [
    (0, 5, 3, (0, 0, 0)),
    (1, 5, 3, (1, 0, 0)),
    (2, 5, 3, (1, 1, 0)),
    (4, 1, 2, (1, 1, 2)),
    (8, 2, 1, (5, 2, 1)),
    (8, 0, 0, (8, 0, 0)),
])
def test_full_path_budget_reserves_k1_and_k2(limit, k1, k2, expected):
    from tpu_beam_search.beam_search_api import _forward_depth_budget
    assert _forward_depth_budget(limit, k1, k2) == expected


@pytest.mark.parametrize(('limit', 'k1', 'k2'), [(-1, 1, 0), (2, 13, 0),
                                                   (2, 0, 4), (2, True, 0)])
def test_full_path_budget_rejects_invalid_configuration(limit, k1, k2):
    from tpu_beam_search.beam_search_api import _forward_depth_budget
    with pytest.raises(ValueError):
        _forward_depth_budget(limit, k1, k2)


def test_search_builds_touch_tables_from_effective_full_path_budget(monkeypatch):
    import jax.numpy as jnp
    import tpu_beam_search.beam_search_api as api
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Weights

    arch, parents, counts, generators, central, zobrist = fixture()
    counts[:] = 0
    dense = lambda rows, cols: DenseWeights(jnp.zeros((rows, cols), jnp.bfloat16),
                                            jnp.zeros((cols,), jnp.bfloat16))
    weights = Stream1Weights(dense(9, 128), dense(128, 128), (), dense(128, 2))
    observed = {}
    def prepare(*args, **kwargs):
        observed.update(kwargs)
        return None, None
    monkeypatch.setattr(api, '_prepare_touch_search', prepare)
    result = api.search_model_frontiers(parents=parents, counts=counts, generators=generators,
        central=central, zobrist=zobrist, weights=weights, architecture=arch,
        beam_width=4, max_depth=4, parent_batch=16, bank_capacity=128,
        k1_radius=1, k2_radius=3)
    assert result.status == 'exhausted'
    assert (observed['k1_radius'], observed['k2_radius']) == (1, 2)


def test_replay_rejects_a_complete_path_over_the_limit():
    from tpu_beam_search.beam_search_api import BeamDepthError, _replayed_solutions
    _, parents, counts, generators, central, zobrist = fixture()
    history = RankHistoryStore(world_size=4)
    history.append_all_rank_layer([[], [], [(0, HistoryEntry(0, 1))], []],
                                  target_counts=[0, 0, 1, 0], depth=0)
    solved = np.zeros((4, 10, 128), np.uint32)
    solved[2, 7, 0], solved[2, 8, 0] = (2 << 16) | 1, 2
    control = np.zeros((4, 4, 128), np.uint32)
    control[2, 0, 0] = 1
    options = dict(depth=2, history=history, initial_parents=parents,
        initial_counts=tuple(counts), generators=generators, central=central,
        zobrist=zobrist, neighborhood=None, suffixes=None, order='first')
    assert _replayed_solutions(solved, control, max_steps=2, **options)[0].moves == (1, 1)
    with pytest.raises(BeamDepthError, match='full-path limit'):
        _replayed_solutions(solved, control, max_steps=1, **options)


def test_touch_solution_selection_scans_hits_and_never_reports_a_hash_collision():
    from tpu_beam_search.beam_search_api import BeamDepthError, _select_replayed_solution
    from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
    arch, parents, counts, generators, central, zobrist = fixture()
    # Every state has hash 0. The first child is not the goal; the second is.
    central[:] = parents[0, 0][generators[1]]
    neighborhood = prepare_k1_neighborhood(central, generators, zobrist,
        state_len=arch.STATE_LEN, radius=1, max_entries=16, bucket_count=8)
    solved = np.zeros((4, 10, 128), np.uint32)
    solved[0, 8, :2] = 1
    solved[0, 7, 1] = 1
    control = np.zeros((4, 4, 128), np.uint32)
    control[0, 0, 0] = 2
    args = dict(depth=1, history=RankHistoryStore(world_size=4), initial_parents=parents,
        initial_counts=tuple(counts), generators=generators, central=central, zobrist=zobrist,
        neighborhood=neighborhood, suffixes=None)
    result = _select_replayed_solution(solved, control, **args)
    assert result.moves == (1,) and result.origin_rank == 0
    control[0, 0, 0] = 1
    with pytest.raises(BeamDepthError, match='collision'):
        _select_replayed_solution(solved, control, **args)
    control[0, 0, 0] = 0
    assert _select_replayed_solution(solved, control, **args) is None


def test_sharded_depth_passes_only_local_k1_k2_tables_and_static_counts():
    import jax.numpy as jnp
    from tpu_beam_search.beam_search_api import _make_local_depth, _prepare_touch_search
    arch, _, _, generators, central, _ = fixture()
    zobrist = np.random.default_rng(13).integers(0, 2**32, (4, 128 * 3), dtype=np.uint32)
    zobrist[:, 9:] = 0
    neighborhood, suffixes = _prepare_touch_search(generators, central, zobrist, arch,
        k1_radius=1, k2_radius=1, k1_bucket_count=8, k1_max_entries=16, k2_max_count=3)
    seen = {}

    def depth(*args, **options):
        seen.update(args=args, options=options)
        return args[0]

    local = _make_local_depth(depth, neighborhood, suffixes)
    args = tuple(jnp.asarray([[i]], dtype=jnp.uint32) for i in range(12))
    table = jnp.asarray(neighborhood.table.words[None])
    words = jnp.asarray(suffixes.words[None])
    result = local(*args, table, words)
    assert result.shape == (1, 1) and int(result[0, 0]) == 0
    assert len(seen['args']) == 12 and int(seen['args'][11][0]) == 11
    assert seen['options']['bucket_count'] == 8 and seen['options']['suffix_count'] == 3
    np.testing.assert_array_equal(seen['options']['k1_table'], neighborhood.table.words)
    np.testing.assert_array_equal(seen['options']['suffix_words'], suffixes.words)

    local = _make_local_depth(depth, None, None)
    local(*args)
    assert seen['options'] == {}

    local = _make_local_depth(depth, None, suffixes)
    local(*args, words)
    assert seen['options']['suffix_count'] == 3
    np.testing.assert_array_equal(seen['options']['suffix_words'], suffixes.words)

    seen.clear()
    local = _make_local_depth(depth, None, suffixes, k2_scan='loop_tiled')
    local(*args, words)
    assert seen['options']['k2_scan'] == 'loop_tiled'


def test_solution_selection_prefers_shorter_replayed_path_across_ranks():
    from tpu_beam_search.beam_search_api import _select_replayed_solution
    from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
    arch, parents, counts, generators, central, _ = fixture()
    central[:] = parents[0, 0][generators[1]]
    parents[1, 0] = parents[0, 0]
    counts[1] = 1
    zobrist = np.random.default_rng(29).integers(0, 2**32, (4, 128 * 3), dtype=np.uint32)
    zobrist[:, 9:] = 0
    neighborhood = prepare_k1_neighborhood(central, generators, zobrist,
        state_len=arch.STATE_LEN, radius=1, max_entries=16, bucket_count=8)
    solved = np.zeros((4, 10, 128), np.uint32)
    # Rank 0 move 0 reaches K1 and needs one more move. Rank 1 move 1
    # reaches the goal immediately. Both have beam depth one.
    for rank, move in ((0, 0), (1, 1)):
        child = parents[rank, 0][generators[move]]
        solved[rank, :4, 0] = np.bitwise_xor.reduce(
            zobrist[:, np.arange(128) * arch.NUM_CLASSES + child], axis=1)
        solved[rank, 7, 0] = (rank << 16) | (rank << 8) | move
        solved[rank, 8, 0] = 1
    control = np.zeros((4, 4, 128), np.uint32)
    control[:2, 0, 0] = 1
    result = _select_replayed_solution(solved, control, depth=1, history=RankHistoryStore(world_size=4),
        initial_parents=parents, initial_counts=tuple(counts), generators=generators,
        central=central, zobrist=zobrist, neighborhood=neighborhood, suffixes=None)
    assert (result.origin_rank, result.moves) == (1, (1,))


def test_equal_length_solutions_use_native_parent_index_tie_break():
    from tpu_beam_search.beam_search_api import _select_replayed_solution
    _, parents, counts, generators, central, zobrist = fixture()
    central[:] = parents[0, 0][generators[1]]
    parents[0, 2] = parents[0, 0]
    counts[0] = 3
    solved = np.zeros((4, 10, 128), np.uint32)
    solved[0, 4, :2] = [2, 0]
    solved[0, 7, :2] = 1
    solved[0, 8, :2] = 1
    control = np.zeros((4, 4, 128), np.uint32)
    control[0, 0, 0] = 2
    result = _select_replayed_solution(solved, control, depth=1, history=RankHistoryStore(world_size=4),
        initial_parents=parents, initial_counts=tuple(counts), generators=generators,
        central=central, zobrist=zobrist, neighborhood=None, suffixes=None)
    assert result.origin_parent == 0 and result.moves == (1,)


def test_collect_replays_and_orders_each_rank_before_deduplicating_paths():
    from tpu_beam_search.beam_search_api import _replayed_solutions, _SolutionCollector
    _, parents, counts, generators, central, zobrist = fixture()
    central[:] = parents[0, 0][generators[1]]
    parents[0, 2] = parents[0, 0]
    parents[1, 0] = parents[0, 0]
    counts[:] = [3, 1, 0, 0]
    solved = np.zeros((4, 10, 128), np.uint32)
    # Rank 0 records are deliberately out of parent order and include a duplicate.
    solved[0, 4, :3] = [2, 0, 2]
    solved[0, 7, :3] = 1
    solved[0, 8, :3] = 1
    solved[1, 7, 0] = (1 << 16) | (1 << 8) | 1
    solved[1, 8, 0] = 1
    control = np.zeros((4, 4, 128), np.uint32)
    control[:2, 0, 0] = [3, 1]
    paths = _replayed_solutions(solved, control, depth=1, history=RankHistoryStore(world_size=4),
        initial_parents=parents, initial_counts=tuple(counts), generators=generators,
        central=central, zobrist=zobrist, neighborhood=None, suffixes=None, order='collect')
    assert [(p.origin_rank, p.origin_parent, p.moves) for p in paths] == [
        (0, 0, (1,)), (0, 2, (1,)), (0, 2, (1,)), (1, 0, (1,))]
    collector = _SolutionCollector(extra_depths=1, max_solutions=3)
    collector.add_depth(1, paths)
    assert [(p.origin_rank, p.origin_parent) for p in collector.solutions] == [(0, 0), (0, 2), (1, 0)]
    assert collector.stop_reason(1) == 'capacity_reached'


def test_collect_window_counts_extra_layers_and_keeps_shortest_replayed_path():
    from tpu_beam_search.beam_search_api import _replayed_solutions, _SolutionCollector
    _, parents, counts, generators, central, zobrist = fixture()
    central[:] = parents[0, 0][generators[1]]
    history = RankHistoryStore(world_size=4)
    solved = np.zeros((4, 10, 128), np.uint32)
    solved[0, 7, 0] = 1
    solved[0, 8, 0] = 1
    control = np.zeros((4, 4, 128), np.uint32)
    control[0, 0, 0] = 1
    replay = dict(initial_parents=parents, initial_counts=tuple(counts), generators=generators,
                  central=central, zobrist=zobrist, neighborhood=None, suffixes=None, order='collect')
    collector = _SolutionCollector(extra_depths=1, max_solutions=10)
    collector.add_depth(1, _replayed_solutions(solved, control, depth=1, history=history, **replay))
    assert collector.stop_reason(1) is None
    history.append_all_rank_layer([[], [], [(0, HistoryEntry(0, 0))], []],
                                  target_counts=[0, 0, 1, 0], depth=0)
    solved[:] = 0
    solved[2, 7, 0] = (2 << 16) | (2 << 8) | 1
    solved[2, 8, 0] = 2
    control[:] = 0
    control[2, 0, 0] = 1
    collector.add_depth(2, _replayed_solutions(solved, control, depth=2, history=history, **replay))
    assert [p.moves for p in collector.solutions] == [(1,), (0, 1)]
    assert collector.best.moves == (1,)
    assert collector.stop_reason(2) == 'window_reached'


def test_collect_controls_validate_and_zero_extra_stops_on_hit():
    from tpu_beam_search.beam_search_api import BeamSolution, _SolutionCollector, _validate_solution_options
    for options in [('collect', -1, 1), ('collect', 2**32, 1),
                    ('collect', 0, 0), ('first', 0, 1_000_001), ('other', 0, 1),
                    ('collect', True, 1)]:
        with pytest.raises(ValueError):
            _validate_solution_options(*options)
    _validate_solution_options('collect', 0, 1)
    collector = _SolutionCollector(extra_depths=0, max_solutions=2)
    collector.add_depth(1, [BeamSolution((1,), 0, 0)])
    assert collector.stop_reason(1) == 'window_reached'


@pytest.mark.parametrize('fatal', [False, True])
@pytest.mark.parametrize('overflow', ['none', 'flag', 'count'])
def test_first_mode_replays_from_published_history_without_publishing_partial_depth(monkeypatch, fatal, overflow):
    """A globally agreed hit needs no current-depth materialization."""
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    import tpu_beam_search.beam_search_api as api
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Weights

    arch, parents, counts, generators, central, zobrist = fixture()
    central[:] = parents[0, 0][generators[1]]
    dense = lambda rows, cols: DenseWeights(jnp.zeros((rows, cols), jnp.bfloat16),
                                            jnp.zeros((cols,), jnp.bfloat16))
    weights = Stream1Weights(dense(9, 128), dense(128, 128), (), dense(128, 2))
    zeros = np.zeros((4, 1, 128), np.uint32)
    stop = zeros.copy()
    stop[:, 0, 0] = 1
    error = zeros.copy()
    error[:, 0, 0] = int(fatal)
    solved = np.zeros((4, 10, 128), np.uint32)
    solved[0, 7, :], solved[0, 8, :] = 1, 1
    control = np.zeros((4, 4, 128), np.uint32)
    control[0, 0, 0] = 1 if overflow == 'none' else 129
    control[0, 1, 0] = int(overflow == 'flag')
    # A rejected/unpublished destination is intentionally unusable.
    candidates = SimpleNamespace(error=error, stop=stop, solved=solved, solved_control=control)
    attempt = SimpleNamespace(candidates=candidates, final=SimpleNamespace(error=np.ones_like(zeros)),
        response_error=np.ones_like(zeros), history_error=np.ones_like(zeros),
        target_counts=np.full((4, 4), 999, np.uint32))

    class FakeDevice:
        platform = 'tpu'
        device_kind = 'TPU v5e'
    devices = tuple(FakeDevice() for _ in range(4))
    transfers = []
    def fake_device_get(value):
        transfers.append(value)
        return value
    def solved_reads():
        return sum(any(leaf is solved for leaf in jax.tree.leaves(value)) for value in transfers)
    fake_jax = SimpleNamespace(tree=jax.tree, process_count=lambda: 1,
        sharding=SimpleNamespace(Mesh=lambda *a: object(), PartitionSpec=lambda *a: a,
                                NamedSharding=lambda *a: object()),
        device_put=lambda x, *a: x, device_get=fake_device_get,
        shard_map=lambda *a, **k: lambda *a: attempt, jit=lambda f: f)
    monkeypatch.setattr(api, 'jax', fake_jax)
    options = {}
    def make_depth(*args, **kwargs):
        options.update(kwargs)
        return None
    monkeypatch.setattr(api, 'make_model_score_depth_call', make_depth)
    def unexpected_publish(*args, **kwargs):
        pytest.fail('first solution must not publish the partial current depth')
    monkeypatch.setattr(api, 'split_sharded_final_epoch_states', unexpected_publish)
    kwargs = dict(parents=parents, counts=counts, generators=generators,
        central=central, zobrist=zobrist, weights=weights, architecture=arch,
        beam_width=4, max_depth=2, parent_batch=16, bank_capacity=128, devices=devices,
        solved_capacity=128)
    if fatal:
        with pytest.raises(api.BeamDepthError):
            api.search_model_frontiers(**kwargs)
        assert solved_reads() == 0
        return
    result = api.search_model_frontiers(**kwargs)
    assert solved_reads() == 1
    assert options['stop_on_found'] is True
    assert options['experimental_depth_stop'] is True
    assert result.status == 'solved' and result.depth == 1
    assert result.solution.moves == (1,) and result.counts == tuple(counts)
    assert result.solved_overflow_ranks == (() if overflow == 'none' else (0,))
    assert result.solved_attempted_counts == ((1 if overflow == 'none' else 129), 0, 0, 0)
    assert result.published.depth == 0
    api.search_model_frontiers(**kwargs, experimental_depth_stop=False)
    assert options['experimental_depth_stop'] is False
    api.search_model_frontiers(**{**kwargs, 'bank_capacity': 256}, experimental_ring_slots=2)
    assert options['experimental_ring_slots'] == 2
    assert options['stream3_batch_candidates'] == 64
    assert options['recv_slot_capacity'] == 192
    api.search_model_frontiers(**{**kwargs, 'bank_capacity': 256}, experimental_ring_slots=2,
                               inference_batch=48, experimental_live_schedule=True,
                               experimental_tiled_transport=True, experimental_pipeline_tiles=True,
                               experimental_overlap_local_transport=True,
                               experimental_independent_s2=True, experimental_independent_s4=True)
    assert options['experimental_ring_slots'] == 2 and options['inference_batch'] == 48
    assert options['experimental_live_schedule'] is True
    assert options['experimental_tiled_transport'] is True
    assert options['experimental_pipeline_tiles'] is True
    assert options['experimental_overlap_local_transport'] is True
    assert options['experimental_independent_s2'] is True
    assert options['experimental_independent_s4'] is True
    assert options['experimental_prefetch_score_groups'] is False
    api.search_model_frontiers(**{**kwargs, 'bank_capacity': 256}, experimental_ring_slots=2,
                               inference_batch=64, experimental_prefetch_score_groups=True,
                               experimental_scatter_histogram=True)
    assert options['experimental_prefetch_score_groups'] is True
    assert options['experimental_scatter_histogram'] is True
    api.search_model_frontiers(**{**kwargs, 'bank_capacity': 256}, experimental_ring_slots=2,
                               inference_batch=64, experimental_prefetch_score_groups=True,
                               experimental_tiled_transport=True, experimental_independent_s2=True,
                               experimental_split_peer_transport=True,
                               experimental_overlap_local_transport=True,
                               experimental_split_peer_score_overlap=True,
                               experimental_split_peer_s2_overlap=True,
                               experimental_s2_ready_rings=3)
    assert options['experimental_split_peer_s2_overlap'] is True
    assert options['experimental_s2_ready_rings'] == 3
    assert options['experimental_overlap_local_transport'] is True
    api.search_model_frontiers(**{**kwargs, 'bank_capacity': 256}, experimental_ring_slots=2,
                               experimental_tiled_transport=True,
                               experimental_split_peer_transport=True,
                               experimental_overlap_local_transport=True,
                               experimental_s4_during_peer_dma=True)
    assert options['experimental_s4_during_peer_dma'] is True
    with pytest.raises(ValueError, match='S2/peer overlap requires'):
        api.search_model_frontiers(**kwargs, experimental_split_peer_s2_overlap=True)
    with pytest.raises(ValueError, match='multiple S2 ready rings require'):
        api.search_model_frontiers(**kwargs, experimental_s2_ready_rings=2)
    with pytest.raises(ValueError, match='multiple S2 ready rings require'):
        api.search_model_frontiers(**{**kwargs, 'bank_capacity': 256},
                                   experimental_ring_slots=2, inference_batch=64,
                                   experimental_tiled_transport=True,
                                   experimental_prefetch_score_groups=True,
                                   experimental_split_peer_transport=True,
                                   experimental_split_peer_score_overlap=True,
                                   experimental_split_peer_s2_overlap=True,
                                   experimental_s2_ready_rings=5,
                                   experimental_independent_s2=True)
    with pytest.raises(ValueError, match='S2/peer overlap requires'):
        api.search_model_frontiers(**kwargs, experimental_split_peer_s2_overlap=True,
                                   experimental_independent_s2=True,
                                   experimental_split_peer_score_overlap=True,
                                   experimental_split_peer_transport=True,
                                   experimental_prefetch_score_groups=True,
                                   experimental_tiled_transport=True, experimental_ring_slots=2,
                                   inference_batch=64, experimental_depth_stop=False)
    with pytest.raises(ValueError, match='scatter_histogram must be bool'):
        api.search_model_frontiers(**kwargs, experimental_scatter_histogram=1)
    with pytest.raises(ValueError, match='aligned'):
        api.search_model_frontiers(**{**kwargs, 'bank_capacity': 256}, experimental_ring_slots=2,
                                   inference_batch=48, experimental_prefetch_score_groups=True)
    with pytest.raises(ValueError, match='requires an S3 ring'):
        api.search_model_frontiers(**kwargs, experimental_independent_s2=True)
    with pytest.raises(ValueError, match='independent S4 requires an S3 ring'):
        api.search_model_frontiers(**kwargs, experimental_independent_s4=True)
    with pytest.raises(ValueError, match='independent S4 requires an S3 ring'):
        api.search_model_frontiers(**kwargs, experimental_independent_s4=1)
    with pytest.raises(ValueError, match='requires tiled transport'):
        api.search_model_frontiers(**kwargs, experimental_overlap_local_transport=True)
    with pytest.raises(ValueError, match='S4 during peer DMA requires'):
        api.search_model_frontiers(**kwargs, experimental_s4_during_peer_dma=True)


@pytest.mark.parametrize('async_history', [False, True])
@pytest.mark.parametrize('s2_overlap', [False, True])
@pytest.mark.parametrize(('extra', 'cap', 'limit', 'last_counts', 'expected_depth', 'expected_reason', 'paths'), [
    (1, 10, 3, (0, 0, 1, 0), 2, 'window_reached', [(1,), (0, 1)]),
    (5, 1, 3, (0, 0, 1, 0), 1, 'capacity_reached', [(1,)]),
    (5, 10, 2, (0, 0, 1, 0), 2, 'depth_limit', [(1,), (0, 1)]),
    (5, 10, 3, (0, 0, 0, 0), 2, 'exhausted', [(1,), (0, 1)]),
    (0, 10, 3, (0, 0, 1, 0), 2, 'first_empty_then_hit', [(0, 1)]),
    (5, 1, 3, (0, 0, 1, 0), 0, 'overflow_flag', []),
    (5, 1, 3, (0, 0, 1, 0), 0, 'overflow_count', []),
])
def test_search_collection_runs_across_depths_with_stubbed_device_results(
        monkeypatch, extra, cap, limit, last_counts, expected_depth, expected_reason, paths,
        async_history, s2_overlap):
    """Exercise the real host loop and replay, substituting only device/publication boundaries."""
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    import tpu_beam_search.beam_search_api as api
    from tpu_beam_search.beam_final_publication import (
        PendingBeamDepth, PublishedBeamDepth, resolve_final_publication,
    )
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Weights

    arch, parents, counts, generators, central, zobrist = fixture()
    central[:] = parents[0, 0][generators[1]]
    dense = lambda rows, cols: DenseWeights(jnp.zeros((rows, cols), jnp.bfloat16),
                                            jnp.zeros((cols,), jnp.bfloat16))
    weights = Stream1Weights(dense(9, 128), dense(128, 128), (), dense(128, 2))

    def attempt(depth, target):
        solved = np.zeros((4, 10, 128), np.uint32)
        rank = 0 if depth == 1 else 2
        solved[rank, 7, 0] = (rank << 16) | (rank << 8) | 1
        solved[rank, 8, 0] = depth
        control = np.zeros((4, 4, 128), np.uint32)
        control[rank, 0, 0] = 1
        zeros = np.zeros((4, 1, 128), np.uint32)
        candidates = SimpleNamespace(error=zeros, stop=zeros, solved=solved, solved_control=control)
        return SimpleNamespace(candidates=candidates, final=SimpleNamespace(error=zeros),
            response_error=zeros, history_error=zeros,
            target_counts=np.broadcast_to(np.asarray(target, np.uint32), (4, 4)).copy())

    first_attempt = attempt(1, (0, 0, 1, 0))
    if expected_reason == 'overflow_flag':
        first_attempt.candidates.solved_control[2, 1, 0] = 1
    if expected_reason == 'overflow_count':
        first_attempt.candidates.solved_control[2, 0, 0] = 129
    if expected_reason == 'first_empty_then_hit':
        first_attempt.candidates.solved_control[0, 0, 0] = 0
    second_attempt = attempt(2, last_counts)
    attempts = iter([first_attempt, second_attempt])
    calls = []
    def run_depth(*args):
        calls.append(args)
        return next(attempts)

    class FakeDevice:
        platform = 'tpu'
        device_kind = 'TPU v5e'
    devices = tuple(FakeDevice() for _ in range(4))
    # A whole-tree placement creates new weight buffers, as a host-to-device
    # transfer would.  This makes repeated placements observable in this test.
    def fake_device_put(value, *args):
        if isinstance(value, tuple) and len(value) >= 12 and isinstance(value[5], Stream1Weights):
            return (*value[:5], jax.tree.map(lambda x: np.array(x, copy=True), value[5]), *value[6:])
        return value

    empty_depth_calls = []
    original_empty_depth_inputs = api._empty_depth_inputs
    def empty_depth_inputs(*args, **kwargs):
        empty_depth_calls.append(kwargs['depth'])
        return original_empty_depth_inputs(*args, **kwargs)

    monkeypatch.setattr(api, '_empty_depth_inputs', empty_depth_inputs)
    transfers = []
    def fake_device_get(value):
        transfers.append(value)
        return value
    def solved_reads(attempt):
        return sum(any(leaf is attempt.candidates.solved for leaf in jax.tree.leaves(value))
                   for value in transfers)
    fake_jax = SimpleNamespace(tree=jax.tree, process_count=lambda: 1,
        sharding=SimpleNamespace(Mesh=lambda *a: object(), PartitionSpec=lambda *a: a,
                                NamedSharding=lambda *a: object()),
        device_put=fake_device_put, device_get=fake_device_get,
        shard_map=lambda *a, **k: run_depth, jit=lambda f: f,
        make_array_from_single_device_arrays=lambda shape, sharding, shards: np.concatenate(shards))
    monkeypatch.setattr(api, 'jax', fake_jax)
    depth_options = {}
    def make_depth(*args, **options):
        depth_options.update(options)
        return None
    monkeypatch.setattr(api, 'make_model_score_depth_call', make_depth)
    monkeypatch.setattr(api, 'split_sharded_final_epoch_states', lambda *a, **k: None)
    def publish(previous, *, states_by_rank, target_counts, move_count):
        if previous.depth == 0:
            previous.history.append_all_rank_layer([[], [], [(0, HistoryEntry(0, 0))], []],
                target_counts=[0, 0, 1, 0], depth=0)
        return PublishedBeamDepth(previous.depth + 1, previous.frontiers,
                                  tuple(map(int, target_counts)), previous.history)
    monkeypatch.setattr(api, 'commit_final_epoch_states', publish)
    def submit(previous, *, states_by_rank, target_counts, move_count, executor):
        future = executor.submit(lambda: publish(resolve_final_publication(previous),
            states_by_rank=states_by_rank, target_counts=target_counts, move_count=move_count))
        return PendingBeamDepth(previous.depth + 1, previous.frontiers,
                                tuple(map(int, target_counts)), future)
    monkeypatch.setattr(api, 'submit_final_epoch_states', submit)
    def run():
        extra_options = (dict(experimental_ring_slots=2, experimental_tiled_transport=True,
            experimental_split_peer_transport=True, experimental_prefetch_score_groups=True,
            experimental_split_peer_score_overlap=True, experimental_independent_s2=True,
            experimental_split_peer_s2_overlap=True, experimental_depth_stop=False)
            if s2_overlap else {})
        return api.search_model_frontiers(parents=parents, counts=counts, generators=generators,
            central=central, zobrist=zobrist, weights=weights, architecture=arch, beam_width=4,
            max_depth=limit, parent_batch=16, bank_capacity=256 if s2_overlap else 128,
            devices=devices, inference_batch=64 if s2_overlap else 32,
            solution_mode='collect', collect_extra_depths=extra, max_collected_solutions=cap,
            solved_capacity=128, experimental_async_history=async_history, **extra_options)
    if expected_reason.startswith('overflow'):
        with pytest.raises(api.BeamDepthError, match='solved-record capacity'):
            run()
        assert len(calls) == 1
        assert solved_reads(first_attempt) == 0
        return
    result = run()
    assert solved_reads(first_attempt) == (0 if expected_reason == 'first_empty_then_hit' else 1)
    assert solved_reads(second_attempt) == (1 if expected_depth == 2 else 0)
    assert empty_depth_calls == [1]
    if expected_depth == 2:
        for index in (0, 2, 3, 4, 5, 8, 9, 10, 11):
            assert calls[0][index] is calls[1][index]
        np.testing.assert_array_equal(calls[1][6].reshape(-1), [0, 0, 1, 0])
        np.testing.assert_array_equal(calls[1][7].reshape(-1), [2, 2, 2, 2])
    assert depth_options['inference_batch'] == (64 if s2_overlap else 32)
    assert depth_options['experimental_split_peer_s2_overlap'] is s2_overlap
    assert result.status == 'solved' and result.depth == expected_depth
    assert result.collection_status == ('window_reached' if expected_reason == 'first_empty_then_hit'
                                         else expected_reason) and len(calls) == expected_depth
    assert [p.moves for p in result.solutions] == paths
    assert result.solution.moves == ((0, 1) if expected_reason == 'first_empty_then_hit' else (1,))
