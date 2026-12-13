"""Bounded exact score histogram on device; no publication side effect."""
from jax import lax
import jax.numpy as jnp

from .beam_stream3_capacity import MAX_BANK_CAPACITY


def score_histogram_width(*, bins, bank_capacity, compact=False):
    """Width of a dense histogram row or a score row with its count tile."""
    return bank_capacity + 128 if compact else (bins + 127) // 128 * 128


def pallas_score_histogram(words,count,*,bins,interpret=False):
    """Return uint32 [1,ceil128(bins)] with zero padding.

    Reads only count valid clean records and ignores scores >= bins. A direct
    on-device bincount avoids the full-capacity Pallas gather used by the old
    sorted-range search, which Mosaic cannot lower for large source arrays.
    Caller must publish only after this output completes.
    """
    score, keep = _live_scores(words, count, bins)
    width = score_histogram_width(bins=bins, bank_capacity=words.shape[1])
    safe_score = jnp.where(keep,score,jnp.uint32(0)).astype(jnp.int32)
    histogram = jnp.bincount(safe_score,weights=keep.astype(jnp.uint32),
                              length=width)
    return histogram[None,:]


def compact_score_histogram(words, count, *, bins):
    """Sorted live keys followed by an aligned count tile for the S4 commit."""
    score, keep = _live_scores(words, count, bins)
    sorted_keys = lax.sort(jnp.where(keep, score, jnp.uint32(0xffffffff)), is_stable=False)
    live = jnp.sum(keep, dtype=jnp.uint32)
    count_tile = jnp.zeros((128,), jnp.uint32).at[0].set(live)
    return jnp.concatenate((sorted_keys, count_tile))[None, :]


def _live_scores(words, count, bins):
    if words.ndim != 2 or words.shape[0] != 8 or words.dtype != jnp.uint32:
        raise ValueError('metadata must be uint32 [8,N]')
    n = words.shape[1]
    if n < 128 or n > MAX_BANK_CAPACITY or n&(n-1):
        raise ValueError(f'histogram capacity must be a power of two in [128,{MAX_BANK_CAPACITY}]')
    if count.shape != (1,) or count.dtype != jnp.uint32 or not 0 < bins < 0xffffffff:
        raise ValueError('invalid histogram count/bins')
    index = jnp.arange(n,dtype=jnp.uint32)
    score = words[6]
    keep = (index < count[0]) & (score < jnp.uint32(bins))
    return score, keep
