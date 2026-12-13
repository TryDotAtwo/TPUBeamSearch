"""Lossless little-endian response bytes <-> uint32 SoA transport adapter.

Routing, validity and record counts stay separate. This diagnostic adapter
preserves padding too; it does not authorize invalid rows for transmission.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def pallas_wire_to_planes(wire, *, interpret=False):
    if (wire.ndim != 2 or wire.dtype != jnp.uint8 or not wire.shape[0]
            or wire.shape[0] % 128 or not wire.shape[1] or wire.shape[1] % 128):
        raise ValueError('expected aligned uint8 response rows')
    n, width = wire.shape
    # Mosaic Pallas rejects width-changing bitcasts. Keep this reinterpretation
    # in ordinary JAX/XLA; it stays device-side and avoids numeric byte casts.
    byte_groups = wire.reshape((n, width // 4, 4))
    packed = jax.lax.bitcast_convert_type(byte_groups, jnp.uint32)
    return jnp.transpose(packed, (1, 0))


def pallas_planes_to_wire(planes, *, interpret=False):
    if (planes.ndim != 2 or planes.dtype != jnp.uint32 or not planes.shape[0]
            or planes.shape[0] % 32 or not planes.shape[1] or planes.shape[1] % 128):
        raise ValueError('expected aligned uint32 response planes')
    words, n = planes.shape

    def kernel(src, dst):
        # Read each complete uint32 tile before splitting its byte lanes.
        values = src[...]
        byte_words = jnp.stack(tuple(
            (values >> jnp.uint32(byte * 8)) & jnp.uint32(255)
            for byte in range(4)), axis=1)
        tile = jnp.transpose(byte_words, (2, 0, 1)).reshape((128, 128))
        dst[...] = tile.astype(jnp.uint8)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((n, words * 4), jnp.uint8),
        in_specs=(pl.BlockSpec((32,128), lambda i,w: (w,i)),),
        out_specs=pl.BlockSpec((128,128), lambda i,w: (i,w)),
        grid=(n//128,words//32), interpret=interpret, name='beam_final_planes_to_wire')(planes)
