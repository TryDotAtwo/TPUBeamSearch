import jax.numpy as jnp
import numpy as np
import pytest

from test_beam_k1_neighborhood import inputs


def test_ring_producer_preserves_per_slot_scores_and_candidate_identity():
    from tpu_beam_search.beam_ring_producer import prepare_stream2_ring_batches
    from tpu_beam_search.beam_stream2_batch import pallas_stream2_batch

    central, generators, zobrist = inputs()
    parents = np.tile(central, (2, 2, 1))
    parents[0, 0, :3] = [1, 0, 2]
    parents[0, 1, :3] = [0, 2, 1]
    parents[1, 0, :3] = [2, 1, 0]
    counts = np.zeros((1, 128), np.uint32)
    counts[0, :2] = [2, 1]
    bases = np.zeros((2, 2), np.uint32)
    bases[:, 0] = [0, 2]
    scores = np.zeros((2, 1, 128), np.uint32)
    scores[0, 0, :4] = [11, 13, 17, 19]
    scores[1, 0, :4] = [23, 29, 31, 37]

    actual = prepare_stream2_ring_batches(
        jnp.asarray(parents), jnp.asarray(generators), jnp.asarray(central),
        jnp.asarray(zobrist), jnp.asarray(counts), jnp.asarray(scores),
        jnp.asarray(bases), parent_batch=2, move_count=2, interpret=True)

    expected = tuple(pallas_stream2_batch(
        jnp.asarray(parents[slot]), jnp.asarray(generators), jnp.asarray(central),
        jnp.asarray(zobrist), jnp.asarray(counts[0, slot:slot + 1]),
        jnp.asarray(scores[slot]), jnp.asarray(bases[slot]),
        jnp.asarray([slot * 4], jnp.uint32), interpret=True)
        for slot in range(2))

    assert len(actual) == 2
    for actual_slot, expected_slot in zip(actual, expected, strict=True):
        for actual_field, expected_field in zip(actual_slot, expected_slot, strict=True):
            np.testing.assert_array_equal(actual_field, expected_field)

    np.testing.assert_array_equal(actual[0].payload[0, :4], [0, 1, 2, 3])
    np.testing.assert_array_equal(actual[1].payload[0, :4], [4, 5, 0, 0])
    np.testing.assert_array_equal(actual[0].words[6, :4], scores[0, 0, :4])
    np.testing.assert_array_equal(actual[1].words[6, :2], scores[1, 0, :2])


def test_ring_producer_rejects_scores_with_the_wrong_slot_capacity():
    from tpu_beam_search.beam_ring_producer import prepare_stream2_ring_batches

    central, generators, zobrist = inputs()
    with pytest.raises(ValueError, match='ring producer geometry'):
        prepare_stream2_ring_batches(
            jnp.asarray(np.tile(central, (2, 2, 1))), jnp.asarray(generators),
            jnp.asarray(central), jnp.asarray(zobrist),
            jnp.zeros((1, 128), jnp.uint32), jnp.zeros((2, 1, 256), jnp.uint32),
            jnp.zeros((2, 2), jnp.uint32), parent_batch=2, move_count=2,
            interpret=True)
