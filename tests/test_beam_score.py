import jax.numpy as jnp
import numpy as np
import pytest


def test_pallas_score_keys_match_cuda_round_even_and_pad_invalid_tail():
    from tpu_beam_search.beam_score import pallas_score_keys

    scores = jnp.asarray([[-1.0, 0.0, 1.5 / 1024.0],
                          [2.5 / 1024.0, 300.5, 301.0]], jnp.float32)
    keys, error = pallas_score_keys(
        scores, jnp.asarray([2], jnp.uint32), score_scale=1024,
        score_max_q=300.0, interpret=True)

    expected = np.full((1, 128), 307200, np.uint32)
    expected[0, :6] = [0, 0, 2, 2, 307200, 307200]
    np.testing.assert_array_equal(np.asarray(keys), expected)
    np.testing.assert_array_equal(np.asarray(error)[:, 0], [0, 0xffffffff])


def test_pallas_score_keys_fail_closed_on_nonfinite_live_scores_only():
    from tpu_beam_search.beam_score import pallas_score_keys

    scores = jnp.asarray([[1.0, jnp.nan], [jnp.inf, 3.0]], jnp.float32)
    keys, error = pallas_score_keys(
        scores, jnp.asarray([1], jnp.uint32), score_scale=1024,
        score_max_q=300.0, interpret=True)

    expected = np.full((1, 128), 307200, np.uint32)
    expected[0, 0] = 1024
    np.testing.assert_array_equal(np.asarray(keys), expected)
    np.testing.assert_array_equal(np.asarray(error)[:, 0], [1, 1])


def test_pallas_score_keys_accept_bfloat16_stream1_outputs():
    from tpu_beam_search.beam_score import pallas_score_keys

    scores = jnp.asarray([[0.25, 0.5], [300.0, 0.0]], jnp.bfloat16)
    keys, error = pallas_score_keys(
        scores, jnp.asarray([2], jnp.uint32), score_scale=1024,
        score_max_q=300.0, interpret=True)

    expected = np.full((1, 128), 307200, np.uint32)
    expected[0, :4] = [256, 512, 307200, 0]
    np.testing.assert_array_equal(np.asarray(keys), expected)
    np.testing.assert_array_equal(np.asarray(error)[:, 0], [0, 0xffffffff])


def test_float_score_key_ceiling_must_be_inside_histogram_bins():
    from tpu_beam_search.beam_score import pallas_score_keys

    scores = jnp.asarray([[300.0]], jnp.float32)
    parent_count = jnp.asarray([1], jnp.uint32)
    with pytest.raises(ValueError, match="score_max_key must be below score_bins"):
        pallas_score_keys(
            scores, parent_count, score_scale=1024, score_max_q=300.0,
            score_bins=307200, interpret=True)
    keys, error = pallas_score_keys(
        scores, parent_count, score_scale=1024, score_max_q=300.0,
        score_bins=307201, interpret=True)
    assert int(keys[0, 0]) == 307200
    assert int(error[0, 0]) == 0
