"""Lossless little-endian response bytes <-> uint32 SoA transport adapter.

Routing, validity and record counts stay separate. This diagnostic adapter
preserves padding too; it does not authorize invalid rows for transmission.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _wire_tile_to_planes(tile):
    # Use a 32-bit transpose on v5e. Widen and narrow full rectangles so
    # neither operation has to change the rank of an individual byte column.
    columns = tile.astype(jnp.uint32).T
    # TPU bitcast packs the second-minor axis, lowest byte first. The four
    # consecutive bytes in each record now occupy one word in its output lane.
    return pltpu.bitcast(columns.astype(jnp.uint8), jnp.uint32)


def pallas_wire_to_planes(wire, *, interpret=False):
    if (wire.ndim != 2 or wire.dtype != jnp.uint8 or not wire.shape[0]
            or wire.shape[0] % 128 or not wire.shape[1] or wire.shape[1] % 128):
        raise ValueError('expected aligned uint8 response rows')
    n, width = wire.shape

    def kernel(src, dst):
        dst[...] = _wire_tile_to_planes(src[...])

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((width // 4, n), jnp.uint32),
        in_specs=(pl.BlockSpec((128, 128), lambda row, col: (row, col)),),
        out_specs=pl.BlockSpec((32, 128), lambda row, col: (col, row)),
        grid=(n // 128, width // 128), interpret=interpret, name='beam_final_wire_to_planes')(wire)


def pallas_planes_to_wire(planes, *, interpret=False):
    if (planes.ndim != 2 or planes.dtype != jnp.uint32 or not planes.shape[0]
            or planes.shape[0] % 32 or not planes.shape[1] or planes.shape[1] % 128):
        raise ValueError('expected aligned uint32 response planes')
    words, n = planes.shape

    def kernel(src, dst):
        # Keep byte extraction in uint32 and narrow only a complete rectangle.
        # Narrow column stores require an unsupported TPU rank-changing cast.
        columns = jnp.arange(128, dtype=jnp.uint32)[None, :]
        shifts = (columns % 4) * 8
        tile = jnp.zeros((128,128), jnp.uint32)
        for word in range(32):
            values = src[word:word+1, :].T
            extracted = (values >> shifts) & jnp.uint32(255)
            tile |= jnp.where(columns // 4 == word, extracted, jnp.uint32(0))
        dst[...] = tile.astype(jnp.uint8)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((n, words * 4), jnp.uint8),
        in_specs=(pl.BlockSpec((32,128), lambda i,w: (w,i)),),
        out_specs=pl.BlockSpec((128,128), lambda i,w: (i,w)),
        grid=(n//128,words//32), interpret=interpret, name='beam_final_planes_to_wire')(planes)
