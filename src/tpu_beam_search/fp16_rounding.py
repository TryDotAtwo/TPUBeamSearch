"""Explicit IEEE binary16 rounding in float32 using integer bit operations.

This is experimental until checked on the physical target. It is separate
from JAX's float16 round trip because a TPU compilation may remove that
rounding inside a larger fused computation.
"""
import jax
import jax.numpy as jnp


def round_fp16_to_float32(value):
    """Round FP32 to binary16, including subnormals, then widen exactly."""
    if value.dtype != jnp.float32:
        raise ValueError('expected float32')
    bits = jax.lax.bitcast_convert_type(value, jnp.uint32)
    sign = bits & jnp.uint32(0x80000000)
    magnitude = bits & jnp.uint32(0x7fffffff)

    # For normal half values, keep ten mantissa bits and apply ties-to-even.
    rounded = (magnitude + jnp.uint32(0x00000fff)
               + ((magnitude >> jnp.uint32(13)) & jnp.uint32(1))) & jnp.uint32(0xffffe000)
    rounded = jnp.where(rounded >= jnp.uint32(0x47800000),
                        jnp.uint32(0x7f800000), rounded)

    # FP16 subnormals are integer multiples of 2^-24, not flushed to zero.
    absolute = jax.lax.bitcast_convert_type(magnitude, jnp.float32)
    subnormal = jnp.rint(absolute * jnp.float32(2**24)) * jnp.float32(2**-24)
    sub_bits = jax.lax.bitcast_convert_type(subnormal, jnp.uint32)
    rounded = jnp.where(magnitude < jnp.uint32(0x38800000), sub_bits, rounded)
    rounded = jnp.where(magnitude >= jnp.uint32(0x7f800000), magnitude, rounded)
    return jax.lax.bitcast_convert_type(sign | rounded, jnp.float32)
