"""Pallas conversion from Stream1 float scores to MultiGPUBeamSearch keys."""
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_final_error_summary import pallas_final_error_summary


def pallas_score_keys(scores, parent_count, *, score_scale, score_max_q,
                      score_bins=None, interpret=False):
    """Quantize parent-major model scores using the CUDA score-key contract.

    Live scores are clamped to [0, score_max_q], multiplied in float32, and
    rounded to nearest-even. Padded lanes receive SCORE_MAX_KEY. A live NaN or
    infinity receives SCORE_MAX_KEY and marks the batch invalid so it cannot
    be admitted to S3. Nonfinite values in inactive parents are ignored.
    """
    if (scores.ndim != 2 or min(scores.shape) <= 0
            or not jnp.issubdtype(scores.dtype, jnp.floating)):
        raise ValueError('scores must be a nonempty floating [parents,moves] matrix')
    if parent_count.shape != (1,) or parent_count.dtype != jnp.uint32:
        raise ValueError('parent_count must be uint32 [1]')
    if type(score_scale) is not int or score_scale <= 0:
        raise ValueError('score_scale must be a positive integer')
    if score_scale > 0xffffffff:
        raise ValueError('score_scale exceeds uint32')
    if (not isinstance(score_max_q, (int, float))
            or not math.isfinite(float(score_max_q)) or score_max_q < 0):
        raise ValueError('score_max_q must be finite and nonnegative')
    max_product = float(score_max_q) * score_scale
    if max_product > 0xffffffff:
        raise ValueError('maximum score key exceeds uint32')
    score_max_key = int(round(max_product))
    if score_bins is not None:
        if type(score_bins) is not int or not 0 < score_bins < 0xffffffff:
            raise ValueError('score_bins must be a positive uint32 bin count')
        if score_max_key >= score_bins:
            raise ValueError('quantized score_max_key must be below score_bins')

    parent_capacity, move_count = scores.shape
    flat_count = parent_capacity * move_count
    padded_count = ((flat_count + 127) // 128) * 128
    if padded_count > 0x7fffffff:
        raise ValueError('score capacity exceeds Pallas error-summary range')
    flat_scores = scores.astype(jnp.float32).reshape((1, flat_count))
    if padded_count != flat_count:
        flat_scores = jnp.pad(flat_scores, ((0, 0), (0, padded_count-flat_count)))

    def kernel(values, count, keys, reasons):
        lane = pl.program_id(0).astype(jnp.uint32) * jnp.uint32(128) + jnp.arange(128, dtype=jnp.uint32)
        parent = lane // jnp.uint32(move_count)
        count_ok = count[0] <= jnp.uint32(parent_capacity)
        live = ((lane < jnp.uint32(flat_count)) & count_ok
                & (parent < count[0]))
        q = values[0].astype(jnp.float32)
        finite = jnp.isfinite(q)
        safe_q = jnp.where(finite, q, jnp.float32(0.0))
        clipped = jnp.clip(safe_q, jnp.float32(0.0), jnp.float32(score_max_q))
        rounded = jnp.rint(clipped * jnp.float32(score_scale)).astype(jnp.uint32)
        keys[0, :] = jnp.where(live & finite, rounded, jnp.uint32(score_max_key))
        bad_score = live & ~finite
        bad_count = (count[0] > jnp.uint32(parent_capacity)) & (lane == 0)
        reasons[...] = (bad_score | bad_count)[None, :].astype(jnp.uint32)

    tile = pl.BlockSpec((1, 128), lambda i: (0, i))
    keys, reasons = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((1, padded_count), jnp.uint32),
                   jax.ShapeDtypeStruct((1, padded_count), jnp.uint32)),
        in_specs=(tile, pl.BlockSpec((1,), lambda i: (0,))),
        out_specs=(tile, tile),
        grid=(padded_count // 128,),
        interpret=interpret,
        name='beam_stream1_score_keys',
    )(flat_scores, parent_count)
    return keys, pallas_final_error_summary(reasons, interpret=interpret)
