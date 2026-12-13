"""K2 projection using 128-column rank-2 gathers.

Inputs require validated move IDs, suffix lengths <= 3 and source-index
generators whose values are in range.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def pallas_tiled_suffix_projection(generators, words, *, count, interpret=False):
    if (generators.ndim != 2 or not 1 <= generators.shape[0] <= 255
            or not generators.shape[1] or generators.shape[1] % 128
            or generators.dtype != jnp.int32 or words.ndim != 2
            or words.shape[0] != 3 or not words.shape[1] or words.shape[1] % 128
            or words.dtype != jnp.uint32 or not 1 <= count <= words.shape[1]):
        raise ValueError('invalid aligned K2 projection ABI')
    moves, width = generators.shape
    bits_per_move = 5 if moves <= 32 else 8
    move_mask = (1 << bits_per_move) - 1
    capacity = words.shape[1]

    def kernel(g, w, out):
        lane = pl.program_id(0) * 128 + jnp.arange(128, dtype=jnp.int32)
        packed, length = w[0], w[2].astype(jnp.int32)
        rows = jnp.arange(moves, dtype=jnp.int32)[:, None]

        def position(p, _):
            source = jnp.full((128,), p, jnp.int32)
            for reverse_index in range(3):
                step = jnp.maximum(length - 1 - reverse_index, 0)
                move = ((packed >> (bits_per_move * step).astype(jnp.uint32))
                        & jnp.uint32(move_mask)).astype(jnp.int32)
                indices = jnp.broadcast_to((source % 128)[None, :], (moves, 128))
                projected = jnp.zeros((128,), jnp.int32)
                for tile in range(width // 128):
                    values = jnp.take_along_axis(g[:, tile * 128:(tile + 1) * 128],
                                                 indices, axis=1, mode='promise_in_bounds')
                    selected = jnp.sum(jnp.where(rows == move[None, :], values,
                                                 jnp.int32(0)), axis=0, dtype=jnp.int32)
                    projected = jnp.where(source // 128 == tile, selected, projected)
                source = jnp.where(reverse_index < length, projected, source)
            out[p, :] = jnp.where(lane < count, source, jnp.int32(0))

        jax.lax.fori_loop(0, width, position, None)

    return pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((width, capacity), jnp.int32),
        in_specs=(pl.BlockSpec(generators.shape), pl.BlockSpec((3, 128), lambda i: (0, i))),
        out_specs=pl.BlockSpec((width, 128), lambda i: (0, i)), grid=(capacity // 128,),
        interpret=interpret, name='beam_k2_suffix_projection_tiled')(generators, words)
