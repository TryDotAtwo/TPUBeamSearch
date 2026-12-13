"""Exact global order statistic over the frozen, merged FINAL prefixes."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_histogram_pair_sum import inclusive_count_pairs
from .beam_s5_histogram_exchange import make_s5_histogram_call
from .config import BeamConfig


FINAL_SCORE_BINS = int(BeamConfig.SCORE_MAX_Q) * BeamConfig.SCORE_SCALE + 1
_UNBOUNDED = 0xffffffff


def _bucket_counts(scores, clean, prefix, *, bins, shift, interpret):
    """Count the next seven score bits within the selected high-bit prefix."""
    shards, capacity = scores.shape
    mask = _UNBOUNDED & ~((1 << (shift + 7)) - 1)

    def kernel(s, counts, selected, hist):
        shard, tile = pl.program_id(0), pl.program_id(1)
        @pl.when((shard == 0) & (tile == 0))
        def initialize():
            hist[...] = jnp.zeros((2, 128), jnp.uint32)
        lanes = jnp.arange(128, dtype=jnp.uint32)
        score = s[0, 0, :]
        # A dynamic scalar VMEM load need not be 128-lane aligned on TPU.
        # Select the single count from the aligned vector instead; signed
        # reduction preserves its uint32 bit pattern because only one lane is set.
        shard_count = jnp.sum(jnp.where(lanes == jnp.uint32(shard % 128),
            counts[0, :], jnp.uint32(0)).astype(jnp.int32)).astype(jnp.uint32)
        live = (jnp.uint32(tile) * 128 + lanes < shard_count)
        match = live & (score < jnp.uint32(bins)) & ((score & jnp.uint32(mask)) == selected[0])
        bucket = (score >> jnp.uint32(shift)) & jnp.uint32(127)
        # Avoid transposing the vector-lane axis into a 128x1 predicate: TPU
        # vector layout cannot represent that shape cast. Each iteration
        # reduces one bucket and writes its count to the matching lane.
        def count_bucket(index, totals):
            count = jnp.sum(((bucket == jnp.uint32(index)) & match).astype(jnp.int32)).astype(jnp.uint32)
            return jnp.where(lanes == jnp.uint32(index), count, totals)
        additions = jax.lax.fori_loop(0, 128, count_bucket, jnp.zeros((128,), jnp.uint32))
        hist[0, :] = hist[0, :] + additions

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((2, 128), jnp.uint32),
        in_specs=(pl.BlockSpec((1, 1, 128), lambda s, t: (s, 0, t)),
                  pl.BlockSpec((1, 128), lambda s, t: (0, s // 128)),
                  pl.BlockSpec((1,), lambda s, t: (0,))),
        out_specs=pl.BlockSpec((2, 128), lambda s, t: (0, 0)), grid=(shards, capacity // 128),
        interpret=interpret, name='beam_final_radix_histogram')(scores[:, None, :], clean, prefix)


def pallas_final_bucket_choice(histogram, prefix, remaining, *, shift, interpret=False):
    """Choose the global bucket and subtract all earlier counts from uint64 K."""
    if (histogram.shape != (2, 128) or prefix.shape != (1,) or remaining.shape != (2, 128)
            or shift not in (0, 7, 14, 21, 28)
            or any(x.dtype != jnp.uint32 for x in (histogram, prefix, remaining))):
        raise ValueError('invalid final radix bucket controls')
    def kernel(h, previous, target, selected, residual):
        lanes = jnp.arange(128, dtype=jnp.int32)
        low, high = inclusive_count_pairs(h[0, :], h[1, :])
        reached = (high > target[1, 0]) | ((high == target[1, 0]) & (low >= target[0, 0]))
        bucket = jnp.min(jnp.where(reached, lanes, jnp.int32(128)))
        # Each masked reduction selects at most one uint32 bit pattern.
        before = lanes == bucket - 1
        before_low = jnp.sum(jnp.where(before, low, 0).astype(jnp.int32)).astype(jnp.uint32)
        before_high = jnp.sum(jnp.where(before, high, 0).astype(jnp.int32)).astype(jnp.uint32)
        new_prefix = previous[0] | (bucket.astype(jnp.uint32) << jnp.uint32(shift))
        cutoff = jnp.where((bucket < 128) & (previous[0] != jnp.uint32(_UNBOUNDED)),
                           new_prefix, jnp.uint32(_UNBOUNDED))
        selected[0, :] = jnp.where(lanes == 0, cutoff, jnp.uint32(0))
        residual[0, :] = jnp.where(lanes == 0, target[0, 0] - before_low, jnp.uint32(0))
        borrow = (target[0, 0] < before_low).astype(jnp.uint32)
        residual[1, :] = jnp.where(lanes == 0, target[1, 0] - before_high - borrow, jnp.uint32(0))

    next_prefix, next_remaining = pl.pallas_call(kernel,
        out_shape=(jax.ShapeDtypeStruct((1, 128), jnp.uint32), jax.ShapeDtypeStruct((2, 128), jnp.uint32)),
        interpret=interpret, name='beam_final_radix_choice')(histogram, prefix, remaining)
    return next_prefix[:, 0], next_remaining


def make_final_threshold_call(mesh, *, bins=FINAL_SCORE_BINS, interpret=False):
    """Return the first exact global score CDF >= K, or UINT32_MAX if underfull.

    Every rank supplies the same uint64 K in low/high lane zero. Each radix
    pass exchanges 128 exact bucket counts. For the CUDA score range 0..307200
    this takes three passes regardless of resident capacity. A zero beam
    selects score zero, even for empty ranks. CUDA histograms omit keys >= bins.
    """
    if type(bins) is not int or not 1 <= bins <= _UNBOUNDED:
        raise ValueError('invalid final histogram score range')
    exchange = make_s5_histogram_call(mesh, width=128, interpret=interpret,
                                      explicit_hbm_output=True)
    digit_shifts = range(0, max(1, (bins - 1).bit_length()), 7)

    def call(scores, clean, beam):
        if (scores.ndim != 2 or not scores.shape[0] or not scores.shape[1]
                or scores.shape[1] % 128 or scores.size >= 0xffffffff
                or clean.shape != (1, (scores.shape[0] + 127) // 128 * 128)
                or beam.shape != (2, 128)
                or any(x.dtype != jnp.uint32 for x in (scores, clean, beam))):
            raise ValueError('invalid final threshold ABI')
        prefix = jnp.zeros((1,), jnp.uint32)
        remaining = beam
        for shift in reversed(digit_shifts):
            local = _bucket_counts(scores, clean, prefix, bins=bins, shift=shift, interpret=interpret)
            prefix, remaining = pallas_final_bucket_choice(exchange(local), prefix, remaining,
                shift=shift, interpret=interpret)
        return prefix

    return call
