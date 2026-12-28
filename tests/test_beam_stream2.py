import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_stream2 import (
    _pack_zobrist_gather_tiles,
    pallas_hash_goal,
)


def test_zobrist_gather_tiles_pad_and_preserve_150_by_150_table():
    table = np.arange(4 * 150 * 150, dtype=np.uint32).reshape(4, 150, 150)

    tiles = np.asarray(_pack_zobrist_gather_tiles(
        jnp.asarray(table.reshape(4, -1)), width=150))

    assert tiles.shape == (150, 2, 4, 128)
    for plane, position, category in ((0, 0, 0), (3, 127, 127),
                                      (2, 129, 9), (1, 149, 149)):
        assert tiles[position, category // 128, plane, category % 128] == table[
            plane, position, category]
    assert not tiles[:, 1, :, 150 - 128:].any()


def test_hash_goal_150_state_and_class_axes_match_numpy_oracle():
    width = classes = 150
    rng = np.random.default_rng(4150)
    central = np.arange(width, dtype=np.uint8)
    parents = np.stack((central, central[::-1])).astype(np.uint8)
    generators = np.stack(
        [np.arange(width, dtype=np.int32)]
        + [rng.permutation(width).astype(np.int32) for _ in range(29)])
    table = rng.integers(0, 2**32, (4, width * classes), dtype=np.uint32)

    hashes, goals, valid = pallas_hash_goal(
        jnp.asarray(parents), jnp.asarray(generators), jnp.asarray(central),
        jnp.asarray(table), jnp.asarray([2], jnp.uint32), interpret=True)

    expected_hashes = np.zeros((4, 128), np.uint32)
    expected_goals = np.zeros((1, 128), np.uint32)
    for parent in range(2):
        for move in range(generators.shape[0]):
            child = parents[parent, generators[move]]
            candidate = parent * generators.shape[0] + move
            addresses = np.arange(width, dtype=np.int64) * classes + child
            expected_hashes[:, candidate] = np.bitwise_xor.reduce(
                table[:, addresses], axis=1)
            expected_goals[0, candidate] = np.array_equal(child, central)

    np.testing.assert_array_equal(hashes, expected_hashes)
    np.testing.assert_array_equal(goals, expected_goals)
    np.testing.assert_array_equal(valid, (np.arange(128) < 60)[None, :])


@pytest.mark.parametrize('count', [0, 1, 3])
@pytest.mark.parametrize('sparse', [False, True])
def test_candidate_identity_hash_and_exact_goal_with_tail(count, sparse):
    # The goal matches parent 0 / move 1, but not parent 0 / move 0.
    parents = np.array([[0, 1, 2, 0], [2, 0, 1, 0], [1, 2, 0, 0]], np.uint8)
    generators = np.array([[1, 0, 2, 3], [2, 0, 1, 3]], np.int32)
    central = np.array([2, 0, 1, 0], np.uint8)
    rng = np.random.default_rng(981)
    table = rng.integers(0, 2**32, (4, 4, 3), dtype=np.uint32)
    table[:, 3] = 0
    count_device = jnp.array([count], jnp.uint32)
    if sparse:
        from tpu_beam_search.beam_stream2_sparse import (
            pallas_sparse_hash_goal,
            prepare_sparse_hash_inputs,
        )

        plan = prepare_sparse_hash_inputs(generators, central, table.reshape(4, -1))
        out = pallas_sparse_hash_goal(jnp.array(parents), plan, count_device, interpret=True)
    else:
        out = pallas_hash_goal(jnp.array(parents), jnp.array(generators), jnp.array(central),
                               jnp.array(table.reshape(4, -1)), count_device, interpret=True)
    hashes, goals, valid = map(np.asarray, out)
    expected = np.zeros((4, 128), np.uint32)
    goal = np.zeros((1, 128), np.uint32)
    for parent in range(count):
        for move in range(2):
            child = parents[parent, generators[move]]
            index = parent * 2 + move
            expected[:, index] = np.bitwise_xor.reduce(table[:, np.arange(4), child], axis=1)
            goal[0, index] = np.array_equal(child, central)
    np.testing.assert_array_equal(hashes, expected)
    np.testing.assert_array_equal(goals, goal)
    np.testing.assert_array_equal(valid, (np.arange(128) < count * 2)[None, :])


def test_hash_collision_does_not_report_goal_and_padding_is_compared():
    parents = jnp.array([[0, 1, 2, 9]], jnp.uint8)
    generators = jnp.array([[0, 1, 2, 3]], jnp.int32)
    central = jnp.array([0, 1, 2, 0], jnp.uint8)
    table = jnp.zeros((4, 4 * 10), jnp.uint32)
    h, goal, valid = pallas_hash_goal(parents, generators, central, table,
                                     jnp.array([1], jnp.uint32), interpret=True)
    assert np.all(h == 0)
    assert np.all(goal == 0)
    assert int(valid[0, 0]) == 1


def test_immediate_hash_preserves_identity_padding_beyond_byte_indices():
    logical_width, width = 256, 272
    central = np.pad(np.arange(logical_width, dtype=np.uint8), (0, width - logical_width))
    move = np.arange(width, dtype=np.int32)
    move[254:256] = (255, 254)
    parents = np.stack((central[move], central[move]))
    parents[1, 256] = 17
    rng = np.random.default_rng(42)
    table = rng.integers(0, 1 << 32, (4, width, logical_width), dtype=np.uint32)
    table[:, logical_width:] = 0

    hashes, goals, valid = pallas_hash_goal(
        jnp.asarray(parents), jnp.asarray(move[None]), jnp.asarray(central),
        jnp.asarray(table.reshape(4, -1)), jnp.array([2], jnp.uint32), interpret=True)

    children = parents[:, move]
    np.testing.assert_array_equal(
        hashes[:, :2], np.bitwise_xor.reduce(table[:, np.arange(width), children], axis=2))
    np.testing.assert_array_equal(goals[0, :2], [1, 0])
    np.testing.assert_array_equal(valid[0, :2], [1, 1])


def test_immediate_hash_uses_wide_sources_and_destinations_across_move_groups():
    # The last action crosses both the 128-action tile and byte-address limits.
    # Positions 256 and 507 must not alias 0 and 251 or become identity rows.
    logical, width = 508, 512
    positions = np.arange(width, dtype=np.int32)
    moves = np.tile(positions, (129, 1))
    moves[:128, :128] = (positions[:128] + positions[:128, None]) % 128
    moves[128, [1, 256, 507]] = (256, 507, 1)
    rng = np.random.default_rng(73)
    parents = np.zeros((2, width), np.uint8)
    parents[:, :logical] = rng.integers(256, size=logical, dtype=np.uint8)
    parents[:, [0, 1, 251, 256, 507]] = (61, 42, 2, 197, 255)
    parents[1, 507] = 254  # Only the high destination 256 differs after action 128.
    goal = parents[0, moves[128]]
    table = rng.integers(0, 1 << 32, (4, width, 256), dtype=np.uint32)
    table[:, logical:] = 0

    hashes, goals, valid = pallas_hash_goal(
        jnp.asarray(parents), jnp.asarray(moves), jnp.asarray(goal),
        jnp.asarray(table.reshape(4, -1)), jnp.array([2], jnp.uint32), interpret=True)

    children = parents[:, moves].reshape(-1, width)
    expected = np.bitwise_xor.reduce(table[:, positions[:logical], children[:, :logical]], axis=2)
    lanes = np.arange(hashes.shape[1])
    np.testing.assert_array_equal(hashes[:, :len(children)], expected)
    np.testing.assert_array_equal(goals[0], lanes == 128)
    np.testing.assert_array_equal(valid[0], lanes < len(children))
    assert not np.asarray(hashes[:, len(children):]).any()


@pytest.mark.parametrize('classes', [17, 128, 150, 256, 257])
def test_hash_uses_the_byte_class_bank_and_zeroes_unrepresented_keys(classes):
    rng = np.random.default_rng(731)
    parents = np.array([[0, 16, 17, 127, 128, 149, 150, 255]], np.uint8)
    width = parents.shape[1]
    move = np.roll(np.arange(width, dtype=np.int32), 3)
    goal = parents[0, move]
    table = rng.integers(0, 1 << 32, (4, width, classes), dtype=np.uint32)
    hashes, goals, valid = pallas_hash_goal(
        jnp.asarray(parents), jnp.asarray(move[None]), jnp.asarray(goal),
        jnp.asarray(table.reshape(4, -1)), jnp.array([1], jnp.uint32),
        interpret=True)

    present = goal < classes
    expected = np.bitwise_xor.reduce(table[:, np.flatnonzero(present), goal[present]],
                                     axis=1)
    np.testing.assert_array_equal(hashes[:, 0], expected)
    np.testing.assert_array_equal(goals, (np.arange(128) == 0)[None, :])
    np.testing.assert_array_equal(valid, goals)
    assert not np.asarray(hashes[:, 1:]).any()


@pytest.mark.parametrize("tile_candidates", [128, 256])
def test_immediate_hash_reads_parent_blocks_and_masks_last_group(tile_candidates):
    rng = np.random.default_rng(2718)
    width, classes, live_parents = 8, 32, 417
    parents = rng.integers(classes, size=(448, width), dtype=np.uint8)
    moves = np.array([np.roll(np.arange(width), shift) for shift in (0, 1, 3)], np.int32)
    table = rng.integers(0, 1 << 32, size=(4, width, classes), dtype=np.uint32)
    goal = parents[384, moves[2]]
    hashes, goals, valid = pallas_hash_goal(
        jnp.asarray(parents), jnp.asarray(moves), jnp.asarray(goal),
        jnp.asarray(table.reshape(4, -1)), jnp.array([live_parents], jnp.uint32),
        tile_candidates=tile_candidates, interpret=True)
    children = parents[:live_parents, moves].reshape(-1, width)
    keys = table[:, np.arange(width), children]
    count = len(children)
    np.testing.assert_array_equal(hashes[:, :count], np.bitwise_xor.reduce(keys, axis=2))
    np.testing.assert_array_equal(goals[0, :count], np.all(children == goal, axis=1))
    np.testing.assert_array_equal(valid[0, :count], np.ones(count, np.uint32))
    assert not np.asarray(hashes[:, count:]).any()
    assert not np.asarray(goals[:, count:]).any()
    assert not np.asarray(valid[:, count:]).any()


def test_wide_permutation_search_and_hamming_replay():
    import jax
    from tpu_beam_search import prepare_graph_search
    from tpu_beam_search.beam_hamming import hamming_q, hamming_targets

    # Two disjoint swaps, both using positions beyond a byte. Neither
    # changes just the bytes at the low aliases of the two high positions.
    goal = (np.arange(508) % 251).astype(np.uint8)
    moves = np.tile(np.arange(goal.size, dtype=np.int32), (3, 1))
    for action, (a, b) in zip(moves, ((1, 256), (17, 507), (3, 341)), strict=True):
        action[a], action[b] = b, a
    start = goal[moves[0]][moves[1]]
    weights = hamming_targets(moves, goal)
    assert weights.columns.dtype == np.uint16
    assert weights.work(len(goal))["table_bytes"] == sum(x.nbytes for x in jax.tree.leaves(weights))
    np.testing.assert_array_equal(hamming_q(jnp.asarray(start[None, :]), weights),
                                  np.count_nonzero(start[moves] != goal, axis=-1)[None, :])
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    session = prepare_graph_search(moves, goal, mesh=mesh, beam_width=3,
                                   max_steps=2, sparse_s2=False, interpret=True)
    result, paths = session.search(start)
    assert result.status == "stop" and result.published.counts == (3,)
    assert paths and all(path.replay.reached_goal and sorted(path.path.moves) == [0, 1]
                         for path in paths)
    assert session.verify_frontier(start, result.published)["checked_links"] == 3


def test_stream2_rejects_mismatched_tables():
    with pytest.raises(ValueError):
        pallas_hash_goal(jnp.zeros((1, 4), jnp.uint8), jnp.zeros((2, 5), jnp.int32),
                         jnp.zeros(4, jnp.uint8), jnp.zeros((4, 12), jnp.uint32),
                         jnp.array([1], jnp.uint32), interpret=True)
