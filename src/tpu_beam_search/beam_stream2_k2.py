"""K1/K2 Stream2 with ordered suffix probing on the device."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_stream2_k1 import pallas_hash_k1_goal
from .beam_suffix_projection import pallas_suffix_projection
from .beam_suffix_hit import pallas_merge_suffix_hit
from .tpu_layout import TPU_COL_ALIGNMENT, pad_to_multiple


def _pallas_compose_suffix(generators, permutation, *, interpret):
    """Compose one selected suffix using single-vreg source gathers."""
    tile = TPU_COL_ALIGNMENT
    move_count, width = generators.shape
    column_gather = jax.lax.GatherDimensionNumbers(
        offset_dims=(), collapsed_slice_dims=(1,), start_index_map=(1,),
        operand_batching_dims=(0,), start_indices_batching_dims=(0,),
    )

    def compose(g, p, out):
        positions = p[...]
        columns = jnp.broadcast_to(positions % tile, out.shape)
        result = jnp.zeros(out.shape, jnp.int32)
        for start in range(0, width, tile):
            values = jax.lax.gather(g[:, start:start + tile], columns[..., None],
                                    column_gather, (1, 1), mode='promise_in_bounds')
            result = jnp.where(positions // tile == start // tile, values, result)
        out[...] = result

    return pl.pallas_call(compose,
        out_shape=jax.ShapeDtypeStruct(generators.shape, jnp.int32),
        in_specs=(pl.BlockSpec(generators.shape), pl.BlockSpec((1, tile), lambda i: (0, i))),
        out_specs=pl.BlockSpec((move_count, tile), lambda i: (0, i)), grid=(width // tile,),
        interpret=interpret, name='beam_immediate_then_suffix')(generators, permutation)


def pallas_hash_k2_goal(parents, generators, central, zobrist_words, count,
                        table, suffix_words, *, bucket_count, suffix_count,
                        interpret=False):
    """Return immediate hashes, found, valid, solution hashes, suffix IDs.

    Enabled K1 table must include central. Suffix table uses validated source
    BFS ordering, count includes empty suffix zero. Each nonempty suffix
    reuses one projection, hash and lookup loop body. Beam hashes belong to
    the immediate children, even when a suffix supplies a solution hash.
    """
    width = generators.shape[1] if generators.ndim == 2 else 0
    aligned_width = pad_to_multiple(width, TPU_COL_ALIGNMENT)
    projection_generators = generators
    if aligned_width != width:
        # Only the permutation tiles need the extra identity columns.
        identity_tail = jnp.arange(width, aligned_width, dtype=generators.dtype)
        identity_tail = jnp.broadcast_to(identity_tail, (generators.shape[0], aligned_width - width))
        projection_generators = jnp.concatenate((generators, identity_tail), axis=1)
    projection = pallas_suffix_projection(projection_generators,suffix_words,
                                        count=suffix_count,interpret=interpret)
    immediate,found,valid = pallas_hash_k1_goal(
        parents,generators,central,zobrist_words,count,table,
        bucket_count=bucket_count,interpret=interpret)
    ids = jnp.zeros_like(found)

    def probe(suffix, current):
        solution, found, ids = current
        permutation = jax.lax.dynamic_index_in_dim(projection, suffix, axis=1, keepdims=False)
        composed = _pallas_compose_suffix(projection_generators, permutation[None, :],
                                          interpret=interpret)
        if aligned_width != width:
            composed = composed[:, :width]
        projected,hit,_ = pallas_hash_k1_goal(
            parents,composed,central,zobrist_words,count,table,
            bucket_count=bucket_count,interpret=interpret)
        return pallas_merge_suffix_hit(solution,found,ids,
            projected,hit,valid,suffix_id=suffix.astype(jnp.uint32),interpret=interpret)

    solution, found, ids = jax.lax.fori_loop(1, suffix_count, probe, (immediate, found, ids))
    return immediate,found,valid,solution,ids
