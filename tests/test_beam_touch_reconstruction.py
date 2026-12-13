"""K1/K2 hits must decode to an actually replayable solution."""
import numpy as np
import pytest

from tpu_beam_search.beam_history import RankHistoryStore
from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table


def fixture():
    goal = np.zeros(128, np.uint8)
    goal[:3] = [0, 1, 2]
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[0, :3] = [1, 0, 2]
    generators[1, :3] = [2, 0, 1]
    zobrist = np.random.default_rng(11).integers(0, 2**32, (4, 128 * 3), dtype=np.uint32)
    zobrist[:, 9:] = 0
    neighborhood = prepare_k1_neighborhood(goal, generators, zobrist, state_len=3,
                                           radius=1, max_entries=6, bucket_count=8)
    suffixes = prepare_k2_suffix_table(move_count=2, radius=1)
    parents = np.zeros((4, 1, 128), np.uint8)
    parents[0, 0, :3] = [1, 2, 0]
    counts = (1, 0, 0, 0)
    return goal, generators, zobrist, neighborhood, suffixes, parents, counts


def test_k2_hit_followed_by_k1_suffix_replays_to_goal():
    from tpu_beam_search.beam_touch_reconstruction import replay_touch_record
    goal, gen, z, neighborhood, suffixes, parents, counts = fixture()
    # First move 0 takes the parent outside K1. K2 suffix 0 returns to that
    # parent; K1 then supplies move 1 to the goal.
    projected = parents[0, 0][gen[0]][gen[0]]
    key = np.bitwise_xor.reduce(z[:, np.arange(128) * 3 + projected], axis=1)
    record = np.zeros(10, np.uint32)
    record[:4], record[8], record[9] = key, 1, 1
    result = replay_touch_record(record, depth=1, history=RankHistoryStore(world_size=4),
        initial_parents=parents, initial_counts=counts, generators=gen, central=goal,
        zobrist=z, neighborhood=neighborhood, suffixes=suffixes)
    assert result.moves == (0, 0, 1)
    assert (result.origin_rank, result.origin_parent) == (0, 0)


def test_touch_reconstruction_rejects_hash_and_suffix_corruption():
    from tpu_beam_search.beam_touch_reconstruction import replay_touch_record
    goal, gen, z, neighborhood, suffixes, parents, counts = fixture()
    record = np.zeros(10, np.uint32)
    record[8], record[9] = 1, suffixes.count
    args = dict(depth=1, history=RankHistoryStore(world_size=4), initial_parents=parents,
                initial_counts=counts, generators=gen, central=goal, zobrist=z,
                neighborhood=neighborhood, suffixes=suffixes)
    with pytest.raises(ValueError, match='suffix'):
        replay_touch_record(record, **args)
    record[9] = 1
    with pytest.raises(ValueError, match='hash'):
        replay_touch_record(record, **args)


def test_k1_hash_collision_is_not_published_as_a_solution():
    from tpu_beam_search.beam_touch_reconstruction import TouchHashCollision, replay_touch_record
    goal, gen, z, _, _, parents, counts = fixture()
    z[:] = 0
    neighborhood = prepare_k1_neighborhood(goal, gen, z, state_len=3,
                                           radius=1, max_entries=6, bucket_count=8)
    record = np.zeros(10, np.uint32)
    record[8] = 1
    with pytest.raises(TouchHashCollision, match='replay'):
        replay_touch_record(record, depth=1, history=RankHistoryStore(world_size=4),
            initial_parents=parents, initial_counts=counts, generators=gen, central=goal,
            zobrist=z, neighborhood=neighborhood)


def test_k2_suffix_can_reach_the_exact_goal_without_a_k1_table():
    from tpu_beam_search.beam_touch_reconstruction import replay_touch_record
    goal, gen, z, _, suffixes, parents, counts = fixture()
    parents[0, 0] = goal[gen[1]]
    assert not np.array_equal(parents[0, 0][gen[1]], goal)
    record = np.zeros(10, np.uint32)
    record[:4] = np.bitwise_xor.reduce(z[:, np.arange(128) * 3 + goal], axis=1)
    record[7], record[8], record[9] = 1, 1, 2
    result = replay_touch_record(record, depth=1, history=RankHistoryStore(world_size=4),
        initial_parents=parents, initial_counts=counts, generators=gen, central=goal,
        zobrist=z, neighborhood=None, suffixes=suffixes)
    assert result.moves == (1, 1) and result.origin_rank == 0
