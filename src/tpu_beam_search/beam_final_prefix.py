"""Exact rank-major phase prefixes from already exchanged local counts."""
from jax import lax
import jax.numpy as jnp


def pallas_final_prefixes(counts,*,world_size,interpret=False):
    """counts uint32[2,128]: less/equal counts indexed by source rank.

    Return bases[4,128] (less low/high, adjusted equal low/high) and totals
    [4,128] (global less low/high, global equal low/high) in lane0 only.
    Input must be a globally agreed rank-ordered snapshot; no collective here.
    Padding is ignored. Local phase counts fit uint32; world<=128.
    """
    if counts.shape != (2,128) or counts.dtype != jnp.uint32 or not 1<=world_size<=128:
        raise ValueError('invalid final prefix ABI')
    def add(x,y):
        lo = x[0]+y[0]
        return lo,x[1]+y[1]+(lo<x[0]).astype(jnp.uint32)
    lanes = jnp.arange(128,dtype=jnp.int32)
    valid = lanes<world_size

    less_values = jnp.where(valid,counts[0,:],jnp.uint32(0))
    less_lo,less_hi = lax.associative_scan(
        add,(less_values,jnp.zeros_like(less_values)))
    less_exlo = less_lo-less_values
    less_exhi = less_hi-(less_lo<less_values).astype(jnp.uint32)
    less_total = (less_lo[-1],less_hi[-1])

    equal_values = jnp.where(valid,counts[1,:],jnp.uint32(0))
    equal_lo,equal_hi = lax.associative_scan(
        add,(equal_values,jnp.zeros_like(equal_values)))
    equal_exlo = equal_lo-equal_values
    equal_exhi = equal_hi-(equal_lo<equal_values).astype(jnp.uint32)
    equal_exlo,equal_exhi = add((equal_exlo,equal_exhi),less_total)
    equal_total = (equal_lo[-1],equal_hi[-1])

    bases = jnp.stack((
        jnp.where(valid,less_exlo,jnp.uint32(0)),
        jnp.where(valid,less_exhi,jnp.uint32(0)),
        jnp.where(valid,equal_exlo,jnp.uint32(0)),
        jnp.where(valid,equal_exhi,jnp.uint32(0)),
    ))
    totals = jnp.stack((
        jnp.where(lanes==0,less_total[0],jnp.uint32(0)),
        jnp.where(lanes==0,less_total[1],jnp.uint32(0)),
        jnp.where(lanes==0,equal_total[0],jnp.uint32(0)),
        jnp.where(lanes==0,equal_total[1],jnp.uint32(0)),
    ))
    return bases,totals
