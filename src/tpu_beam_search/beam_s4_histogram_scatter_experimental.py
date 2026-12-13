"""Experimental exact histogram; not wired into the S4 publication path."""
import jax.numpy as jnp


def score_histogram_scatter(words, count, *, bins):
    """Count valid score keys, keeping the baseline histogram ABI.

    This deliberately remains a separate experiment until TPU scatter behavior,
    device memory, and the complete S4 A/B publication path are validated.
    Invalid entries are dropped, not clamped into a legal score bin.
    """
    if words.ndim != 2 or words.shape[0] != 8 or words.dtype != jnp.uint32:
        raise ValueError('metadata must be uint32 [8,N]')
    n = words.shape[1]
    if n < 128 or n > 16384 or n & (n - 1):
        raise ValueError('histogram baseline capacity must be power of two 128..16384')
    if count.shape != (1,) or count.dtype != jnp.uint32 or not 0 < bins < 0xffffffff:
        raise ValueError('invalid histogram count/bins')
    width = (bins + 127) // 128 * 128
    scores = words[6]
    valid = (jnp.arange(n, dtype=jnp.uint32) < count[0]) & (scores < bins)
    indices = jnp.where(valid, scores, jnp.uint32(width))
    output = jnp.zeros((width,), dtype=jnp.uint32).at[indices].add(
        valid.astype(jnp.uint32), mode='drop')
    return output[None, :]
