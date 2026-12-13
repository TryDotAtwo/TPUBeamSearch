"""Bounded-graph K2 diagnostic: one loop body instead of per-suffix unrolling.

This is an opt-in implementation.  Its multiple device operations per suffix
do not reproduce CUDA's fused Stream2 performance.  Physical TPU compilation,
execution, and throughput remain to be verified before making it the default.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_stream2 import pallas_hash_goal
from .beam_stream2_k1 import pallas_hash_k1_goal
from .beam_suffix_projection import pallas_suffix_projection


def pallas_compose_selected_suffix(generators, selected, *, interpret=False):
    """Compute generators[:, selected] using 128-column source tiles.

    selected is int32 [1,width]; values must be valid source positions.  Each
    gather reads one 128-column source tile, including when width exceeds 128.
    """
    if (generators.ndim != 2 or not 1 <= generators.shape[0] <= 255
            or not generators.shape[1] or generators.shape[1] % 128
            or generators.dtype != jnp.int32
            or selected.shape != (1, generators.shape[1]) or selected.dtype != jnp.int32):
        raise ValueError('invalid selected suffix composition')
    moves, width = generators.shape

    def kernel(g, p, out):
        positions = p[0, :]
        indices = jnp.broadcast_to((positions % 128)[None, :], (moves, 128))
        result = jnp.zeros((moves, 128), jnp.int32)
        for tile in range(width // 128):
            values = jnp.take_along_axis(g[:, tile * 128:(tile + 1) * 128], indices,
                                         axis=1, mode='promise_in_bounds')
            result = jnp.where((positions // 128 == tile)[None, :], values, result)
        out[...] = result

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((moves, width), jnp.int32),
        in_specs=(pl.BlockSpec(generators.shape), pl.BlockSpec((1, 128), lambda i: (0, i))),
        out_specs=pl.BlockSpec((moves, 128), lambda i: (0, i)),
        grid=(width // 128,), interpret=interpret,
        name='beam_immediate_then_selected_suffix')(generators, selected)


def pallas_hash_k2_goal_loop(parents, generators, central, zobrist_words, count,
                             table, suffix_words, *, bucket_count, suffix_count,
                             interpret=False, projection_fn=None):
    """Return immediate hashes, found, valid, solved hashes, first suffix IDs.

    As in the unrolled diagnostic, suffix ID zero denotes the immediate child,
    and valid inputs and suffix/generator contents must be checked by the
    caller.  Search visits nonempty suffixes in CUDA BFS order.  Loop state is
    fixed-size so the lowered graph does not grow with the number of suffixes.
    """
    if type(suffix_count) is not int or not 1 <= suffix_count <= suffix_words.shape[1]:
        raise ValueError('invalid suffix count')
    if projection_fn is None:
        projection_fn = pallas_suffix_projection
    projection = projection_fn(generators, suffix_words, count=suffix_count,
                               interpret=interpret)

    def find_hits(permutations):
        if table is None:
            return pallas_hash_goal(parents, permutations, central, zobrist_words, count,
                                    interpret=interpret)
        return pallas_hash_k1_goal(parents, permutations, central, zobrist_words, count,
                                   table, bucket_count=bucket_count, interpret=interpret)

    immediate, first_hit, valid = find_hits(generators)

    def visit(suffix_id, state):
        solved_hash, found, ids = state
        chosen = jax.lax.dynamic_index_in_dim(projection, suffix_id, axis=1, keepdims=False)
        composed = pallas_compose_selected_suffix(generators, chosen[None, :],
                                                   interpret=interpret)
        projected_hash, projected_hit, _ = find_hits(composed)
        take = (valid != 0) & (found == 0) & (projected_hit != 0)
        return (jnp.where(take, projected_hash, solved_hash),
                jnp.where(take, jnp.uint32(1), found),
                jnp.where(take, jnp.asarray(suffix_id, dtype=jnp.uint32), ids))

    solved_hash, found, ids = jax.lax.fori_loop(
        1, suffix_count, visit, (immediate, first_hit, jnp.zeros_like(first_hit)))
    return immediate, found, valid, solved_hash, ids
