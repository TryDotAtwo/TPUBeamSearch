"""Diagnostic multi-dispatch K1/K2 Stream2, not a production suffix scan."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_stream2 import pallas_hash_goal
from .beam_stream2_k1 import pallas_hash_k1_goal
from .beam_suffix_projection import pallas_suffix_projection
from .beam_suffix_hit import pallas_merge_suffix_hit
from .beam_stream2_k2_loop import pallas_compose_selected_suffix


def pallas_compose_immediate_suffix(generators, projection, *, suffix_id, interpret=False):
    """Compose each immediate source permutation with one projected suffix.

    Exposed separately so a native compiler abort can be isolated without
    changing the expression used by the full K2 scan.
    """
    if (generators.ndim != 2 or projection.ndim != 2
            or generators.shape[1] != projection.shape[0]
            or generators.dtype != jnp.int32 or projection.dtype != jnp.int32
            or type(suffix_id) is not int or not 0 <= suffix_id < projection.shape[1]):
        raise ValueError('invalid immediate/suffix composition')

    selected = projection[:, suffix_id][None, :]
    return pallas_compose_selected_suffix(generators, selected, interpret=interpret)


def pallas_hash_k2_goal(parents, generators, central, zobrist_words, count,
                        table, suffix_words, *, bucket_count, suffix_count,
                        interpret=False):
    """Return immediate hashes, found, valid, solution hashes, suffix IDs.

    When K1 is enabled, its table must include central; without K1, suffix
    hits use exact goal bytes. Suffix table uses validated source BFS ordering,
    count includes empty suffix zero. Static dispatch expansion
    intentionally diagnoses semantics, not scalable production throughput.
    No child-state arrays, host tensor arithmetic, or solved queue are used.
    """
    projection = pallas_suffix_projection(generators,suffix_words,
                                        count=suffix_count,interpret=interpret)
    def find_hits(permutations):
        if table is None:
            return pallas_hash_goal(parents,permutations,central,zobrist_words,count,
                                    interpret=interpret)
        return pallas_hash_k1_goal(parents,permutations,central,zobrist_words,count,
                                   table,bucket_count=bucket_count,interpret=interpret)
    immediate,found,valid = find_hits(generators)
    solution = immediate
    def zero(out):
        out[...] = jnp.zeros(out.shape,jnp.uint32)
    ids = pl.pallas_call(zero,out_shape=jax.ShapeDtypeStruct(found.shape,jnp.uint32),
                         interpret=interpret,name='beam_suffix_zero_ids')()
    for suffix in range(1,suffix_count):
        composed = pallas_compose_immediate_suffix(
            generators, projection, suffix_id=suffix, interpret=interpret)
        projected,hit,_ = find_hits(composed)
        solution,found,ids = pallas_merge_suffix_hit(solution,found,ids,
            projected,hit,valid,suffix_id=suffix,interpret=interpret)
    return immediate,found,valid,solution,ids
