"""Exact score counts for the experimental TPU scatter histogram."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize('bins,n,count,pattern', [
    (1, 128, 0, 'same'),
    (128, 256, 256, 'same'),
    (257, 256, 7, 'edges'),
    (307201, 8192, 8192, 'random'),
    (307201, 8192, 3177, 'random'),
])
def test_scatter_histogram_matches_independent_numpy(bins, n, count, pattern):
    from tpu_beam_search.beam_s4_histogram_scatter_experimental import score_histogram_scatter
    rng = np.random.default_rng(20261116)
    words = np.zeros((8, n), np.uint32)
    if pattern == 'same':
        words[6] = 0
    elif pattern == 'edges':
        words[6, :7] = [0, 0, 128, 256, 257, 0xffffffff, 128]
    else:
        words[6] = rng.integers(0, bins + 2, n, dtype=np.uint32)
        words[6, :16] = [0, bins - 1, bins, 0xffffffff] * 4
    actual = jax.jit(lambda w, c: score_histogram_scatter(w, c, bins=bins))(
        jnp.asarray(words), jnp.array([count], dtype=jnp.uint32))
    scores = words[6, :count]
    valid = scores[scores < bins]
    width = (bins + 127) // 128 * 128
    expected = np.bincount(valid.astype(np.int64), minlength=width).astype(np.uint32)[None, :]
    np.testing.assert_array_equal(actual, expected)


def test_scatter_histogram_rejects_wrong_abi():
    from tpu_beam_search.beam_s4_histogram_scatter_experimental import score_histogram_scatter
    with pytest.raises(ValueError):
        score_histogram_scatter(jnp.zeros((8, 129), jnp.uint32), jnp.zeros((1,), jnp.uint32), bins=128)
