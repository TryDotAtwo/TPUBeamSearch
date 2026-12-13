import numpy as np
import pytest


def test_k2_suffix_decoder_preserves_source_bfs_ids_and_move_order():
    from tpu_beam_search.beam_suffix_table import (
        decode_k2_suffix_moves,
        prepare_k2_suffix_table,
    )

    table = prepare_k2_suffix_table(move_count=2, radius=2)
    assert decode_k2_suffix_moves(table, 0) == ()
    assert decode_k2_suffix_moves(table, 1) == (0,)
    assert decode_k2_suffix_moves(table, 2) == (1,)
    assert decode_k2_suffix_moves(table, 3) == (0, 0)
    assert decode_k2_suffix_moves(table, 4) == (0, 1)
    assert decode_k2_suffix_moves(table, 5) == (1, 0)
    assert decode_k2_suffix_moves(table, 6) == (1, 1)


def test_solved_path_reconstruction_appends_suffix_after_history_prefix():
    from tpu_beam_search.beam_depth_driver import (
        SolvedExtraction,
        SolvedHit,
        reconstruct_solved_paths,
    )
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore
    from tpu_beam_search.beam_solution import replay_move_sequence
    from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table

    history = RankHistoryStore(world_size=2)
    history.append_rank_layer(
        0, [], target_count=0)
    history.append_rank_layer(
        1, [(0, HistoryEntry(0, 0))], target_count=1)
    hit = SolvedHit(
        rank=1,
        solution_hash=(11, 12, 13, 14),
        parent=HistoryEntry(0, (1 << 16) | (1 << 8) | 1),
        depth=2,
        suffix_id=4,
    )
    solved = SolvedExtraction((hit,), (1, 0), (False, False))

    paths = reconstruct_solved_paths(
        solved, history,
        prepare_k2_suffix_table(move_count=2, radius=2),
        world_size=2, move_count=2)

    assert paths[0].prefix.moves == (0, 1)
    assert paths[0].suffix_moves == (0, 1)
    assert paths[0].moves == (0, 1, 0, 1)
    initial = np.array([0, 1, 2, 3], np.uint8)
    generators = np.array([[1, 2, 0, 3], [0, 2, 1, 3]], np.int32)
    replay = replay_move_sequence(initial, generators, paths[0].moves, initial)
    assert replay.reached_goal
    assert replay.final_state == tuple(int(value) for value in initial)


def test_solution_replay_uses_stream2_source_index_permutation_direction():
    from tpu_beam_search.beam_solution import replay_move_sequence

    initial = np.array([0, 1, 2, 3], np.uint8)
    # Stream2 computes child[position] = parent[generator[move, position]].
    generators = np.array([[1, 2, 0, 3]], np.int32)
    goal = np.array([1, 2, 0, 3], np.uint8)

    result = replay_move_sequence(initial, generators, (0,), goal)

    assert result.final_state == (1, 2, 0, 3)
    assert result.reached_goal


@pytest.mark.parametrize(
    "moves,goal,expected",
    [((0,), np.array([0, 1, 2, 3], np.uint8), False),
     ((1,), np.array([1, 2, 0, 3], np.uint8), False)],
)
def test_solution_replay_reports_non_goal_and_rejects_bad_moves(moves, goal, expected):
    from tpu_beam_search.beam_solution import replay_move_sequence

    initial = np.array([0, 1, 2, 3], np.uint8)
    generators = np.array([[1, 2, 0, 3], [0, 1, 2, 3]], np.int32)
    result = replay_move_sequence(initial, generators, moves, goal)
    assert result.reached_goal is expected

    with pytest.raises(ValueError):
        replay_move_sequence(initial, generators, (2,), goal)


def test_suffix_decoder_rejects_bad_id_and_corrupt_packed_entry():
    from tpu_beam_search.beam_suffix_table import (
        K2SuffixTable,
        decode_k2_suffix_moves,
        prepare_k2_suffix_table,
    )

    table = prepare_k2_suffix_table(move_count=2, radius=1)
    with pytest.raises(ValueError):
        decode_k2_suffix_moves(table, table.count)

    words = table.words.copy()
    words[0, 1] |= np.uint32(1 << 10)
    bad = K2SuffixTable(words, table.count, table.move_count, table.radius)
    with pytest.raises(ValueError):
        decode_k2_suffix_moves(bad, 1)
