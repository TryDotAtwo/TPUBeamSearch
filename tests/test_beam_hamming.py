"""Exact Hamming on quotients with nonuniform coordinate multiplicities."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_hamming import HammingTargets, hamming_q, hamming_targets


def test_hamming_multiplicities_match_expanded_coordinates():
    # Distinct weights across orbits, constant within each. Include a
    # non-involution, a repeated move and an identity with padded deltas.
    goal = np.arange(64, dtype=np.uint8)
    copies = np.repeat(np.arange(1, 17, dtype=np.uint32), 4)
    copies[:4] = 300
    local = np.tile(goal.astype(np.int32), (8, 1))
    for i in range(7):
        block = local[i, 4*i:4*i + 3]
        block[:] = np.roll(block, 1)
    wide = np.roll(goal.reshape(-1, 4), 1, axis=1).reshape(1, -1)
    states = np.stack((goal, goal[np.argsort(local[0])], goal[local[1]], goal[::-1]))
    expanded_goal = np.repeat(goal, copies)
    for method, moves in (
        ("dense", wide),
        ("column_delta", local),
        ("mixed", np.concatenate((local[:4], wide, local[4:], local[:1]))),
    ):
        weights = hamming_targets(moves, goal, multiplicities=copies)
        assert isinstance(weights, HammingTargets)
        work = weights.work(len(goal))
        assert work["method"] == method
        assert work["table_bytes"] == sum(x.nbytes for x in jax.tree.leaves(weights))
        assert work["dense_comparisons"] == work["targets"] * len(goal)
        children = np.repeat(states[:, moves], copies, axis=-1)
        expected = np.count_nonzero(children != expanded_goal, axis=-1)
        actual = jax.jit(hamming_q)(jnp.asarray(states), weights)
        assert actual.dtype == jnp.uint32
        np.testing.assert_array_equal(actual, expected)


def test_hamming_multiplicities_validate_before_target_deduplication():
    # These moves produce identical target labels, but swapping the
    # positions would change the cost of a mismatch with unequal weights.
    goal = np.zeros(2, np.uint8)
    moves = np.array([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="preserve"):
        hamming_targets(moves, goal, multiplicities=np.array([1, 2], np.uint32))
    for invalid in ([1, 0], [1], [1, np.iinfo(np.int32).max]):
        with pytest.raises(ValueError, match="multiplicities"):
            hamming_targets(moves[:1], goal, multiplicities=np.array(invalid, np.uint32))
