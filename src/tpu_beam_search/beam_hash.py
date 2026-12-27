"""Original Hash128 routing with explicit modulo-2**64 uint32 pair arithmetic.

Constants and mixing order: D:/100XH100/src/hash.hpp. No lossy conversion,
native uint64 TPU operation, or owner assignment before dedup is required.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import numpy as np


_OWNER_SALT = 0x243f6a8885a308d3
_SHARD_SALT = 0x13198a2e03707344
_MIX_INCREMENT = 0x9e3779b97f4a7c15
_MIX_MULTIPLIERS = (0xbf58476d1ce4e5b9, 0x94d049bb133111eb)


def host_distributions(words):
    """The two exact unsigned words before owner/shard modulo on the host.

    Use native uint64 only here. TPU code below continues to use the
    four physical uint32 planes. No JAX dispatch is needed for planning.
    """
    def mix(x):
        x = (x ^ (x >> 30)) * np.uint64(_MIX_MULTIPLIERS[0])
        x = (x ^ (x >> 27)) * np.uint64(_MIX_MULTIPLIERS[1])
        return x ^ (x >> 31)

    a, b, c, d = np.asarray(words, dtype=np.uint64)
    lo, hi = a | (b << 32), c | (d << 32)
    value = lo ^ d ^ (c << 32) ^ mix(hi + np.uint64(_MIX_INCREMENT))
    return mix(value ^ np.uint64(_OWNER_SALT)), mix(value ^ np.uint64(_SHARD_SALT))


def _xor(a, b):
    return a[0] ^ b[0], a[1] ^ b[1]


def _shr(a, shift):
    return (a[0] >> shift) | (a[1] << (32 - shift)), a[1] >> shift


def _constant(value):
    return jnp.uint32(value & 0xffffffff), jnp.uint32(value >> 32)


def _mul_constant(a, value):
    # Four 16-bit products recover the high word without mulhi/uint64.
    b0, b1 = _constant(value)
    x0, x1 = a[0] & jnp.uint32(65535), a[0] >> 16
    y0, y1 = b0 & jnp.uint32(65535), b0 >> 16
    p0 = x0 * y0
    t = x1 * y0 + (p0 >> 16)
    t2 = x0 * y1 + (t & jnp.uint32(65535))
    low = (t2 << 16) | (p0 & jnp.uint32(65535))
    high = x1 * y1 + (t >> 16) + (t2 >> 16) + a[0] * b1 + a[1] * b0
    return low, high


def _mix(a):
    a = _mul_constant(_xor(a, _shr(a, 30)), _MIX_MULTIPLIERS[0])
    a = _mul_constant(_xor(a, _shr(a, 27)), _MIX_MULTIPLIERS[1])
    return _xor(a, _shr(a, 31))


def _distribution(words, salt):
    lo = (words[0], words[1])
    hi = (words[2], words[3])
    c = _constant(_MIX_INCREMENT)
    added_lo = hi[0] + c[0]
    added = added_lo, hi[1] + c[1] + (added_lo < hi[0]).astype(jnp.uint32)
    return _mix(_xor(_xor(_xor(lo, (hi[1], hi[0])), _constant(salt)), _mix(added)))


def _byte_reduction(modulus):
    """Exact constant division of the folded unsigned distribution.

    Write x as eight bytes and replace each positional weight by its
    residue. For 0 <= s <= bound < 2**p the quotient formed with the
    truncated reciprocal floor(2**p / m) is exact or one too small:
    the error *before* flooring is strictly less than s/2**p or zero.
    Require even the largest possible product to fit one uint32. The
    generic routing API also accepts larger, non-ABI moduli.
    """
    m = int(modulus)
    coefficients = tuple(pow(256, i, m) for i in range(8))
    bound = 255 * sum(coefficients)
    p = bound.bit_length()
    reciprocal = (1 << p) // m
    if p >= 32 or bound * reciprocal >= 1 << 32:
        return None
    return coefficients, p, reciprocal


def modulo_lane_work(modulus):
    """Count lane operations for a static modulus, not hardware cycles."""
    if not modulus & (modulus - 1):
        return 1
    plan = _byte_reduction(modulus)
    if plan is None:
        return 64  # lower bound of one dependent update per bit
    coefficients, _, _ = plan
    # Extract each byte (no shift on the low, no mask on the high),
    # multiply a non-unit residue, balance seven additions, then
    # multiply/shift, multiply/subtract and compare/subtract/select.
    extraction = 2 * (3 + 3)
    return extraction + sum(c != 1 for c in coefficients) + 7 + 7


def _mod(a, modulus):
    if modulus & (modulus - 1) == 0:
        return a[0] & jnp.uint32(modulus - 1)
    m = jnp.uint32(modulus)
    plan = _byte_reduction(modulus)
    if plan is not None:
        coefficients, p, reciprocal = plan
        terms = []
        for i, coefficient in enumerate(coefficients):
            shift = (i % 4) * 8
            digit = a[i // 4]
            if shift:
                digit = digit >> shift
            if shift != 24:
                digit = digit & jnp.uint32(255)
            terms.append(digit if coefficient == 1 else digit * jnp.uint32(coefficient))
        while len(terms) > 1:
            terms = [x + y for x, y in zip(terms[::2], terms[1::2])]
        folded = terms[0]
        q = (folded * jnp.uint32(reciprocal)) >> p
        rem = folded - q * m
        return jnp.where(rem >= m, rem - m, rem)

    def bit_step(i, rem):
        bit = jnp.where(i < 32, (a[1] >> (31 - i)) & 1,
                        (a[0] >> (63 - i)) & 1)
        doubled = (rem << 1) | bit
        return jnp.where(((rem >> 31) != 0) | (doubled >= m), doubled - m, doubled)
    return jax.lax.fori_loop(0, 64, bit_step, jnp.zeros_like(a[0]))


def hash128_owner(words, world_size):
    """Route four uint32 Hash128 planes with the donor owner salt."""
    return _mod(_distribution(words, _OWNER_SALT), world_size)


def hash128_shard(words, shard_count):
    """Route four uint32 Hash128 planes with the donor shard salt."""
    return _mod(_distribution(words, _SHARD_SALT), shard_count)


def pallas_route_hashes(words, *, world_size, shard_count, tile_candidates=128, interpret=False):
    if words.ndim != 2 or words.shape[0] != 4 or words.dtype != jnp.uint32:
        raise ValueError('hash words must be uint32 [4,N]')
    if not isinstance(world_size, int) or not 1 <= world_size <= 256:
        raise ValueError('world_size must be in [1,256]')
    if not isinstance(shard_count, int) or not 1 <= shard_count <= 0xffffffff:
        raise ValueError('shard_count must fit a positive uint32')
    n = words.shape[1]
    if (not isinstance(tile_candidates, int) or tile_candidates <= 0
            or tile_candidates % 128 or n <= 0 or n % tile_candidates):
        raise ValueError('tile must be a positive multiple of 128 dividing N')
    def kernel(h, out):
        values = h[...]
        owner = hash128_owner(values, world_size)
        shard = hash128_shard(values, shard_count)
        out[...] = jnp.stack((owner, shard))
    return pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((2, n), jnp.uint32),
        in_specs=(pl.BlockSpec((4, tile_candidates), lambda i: (0, i)),),
        out_specs=pl.BlockSpec((2, tile_candidates), lambda i: (0, i)),
        grid=(n // tile_candidates,), interpret=interpret,
        name='beam_hash128_owner_shard_u32',
    )(words)
