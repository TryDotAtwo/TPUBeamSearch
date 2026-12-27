"""Checked S2 batch composition; diagnostic K2, not a complete depth runner."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .beam_adjacency import GraphTransitions, transition_metadata
from .beam_candidate_metadata import pallas_candidate_metadata
from .beam_stream2 import pallas_hash_goal
from .beam_stream2_k1 import pallas_hash_k1_goal
from .beam_stream2_k2 import pallas_hash_k2_goal
from .beam_stream2_sparse import SparseHashPlan, pallas_sparse_hash_goal


class Stream2Batch(NamedTuple):
    words: jax.Array
    # An assembled frontier window may encode ties by physical lane instead.
    payload: jax.Array | None
    count: jax.Array
    error: jax.Array
    found: jax.Array
    solution_hashes: jax.Array | None
    suffix_ids: jax.Array | None


def pallas_stream2_batch(parents, generators, central, zobrist, parent_count,
                         scores, parent_base, payload_base, *, k1_table=None,
                         bucket_count=0, suffix_words=None, suffix_count=0,
                         score_bins=None, emit_payload=True, interpret=False,
                         sparse_hash_goal=None):
    """Preserve ordinary child identity separately from K1/K2 solution identity.

    Supplied scores are uint32 keys. No score threshold filters solved flags.
    A malformed batch rejects both channels; the caller must propagate error
    into coordinated fatal handling. Tables retain their existing validated
    host preparation contract. No solved queue, global stop or DMA drain is
    implemented here. K2 checks the suffix table in a device loop. Sparse
    window callers may supply hash/goal/valid arrays masked for this slot's count.
    """
    if parent_count.shape != (1,) or parent_count.dtype != jnp.uint32:
        raise ValueError('parent_count must be uint32 [1]')
    if k1_table is None and (bucket_count or suffix_words is not None or suffix_count):
        raise ValueError('K2 requires an enabled K1 table')
    if k1_table is not None and (type(bucket_count) is not int or bucket_count <= 0):
        raise ValueError('enabled K1 requires bucket_count')
    if (suffix_words is None) != (suffix_count == 0):
        raise ValueError('suffix words/count must be supplied together')
    sparse = isinstance(zobrist, SparseHashPlan)
    if sparse and k1_table is not None:
        raise ValueError('sparse S2 requires immediate-child goal checking')
    if sparse_hash_goal is not None and not sparse:
        raise ValueError('precomputed sparse hash/goal requires a sparse S2 plan')

    # Bound all S2 consumers before lookup. Metadata validation still sees the
    # original count and the safe S2 validity, so it diagnoses the rejected input.
    safe_count = jnp.where(parent_count <= parents.shape[0], parent_count,
                           jnp.uint32(0))
    args = (parents, generators, central, zobrist, safe_count)
    if isinstance(generators, GraphTransitions):
        if (k1_table is not None or not score_bins or scores.dtype != jnp.uint32
                or scores.shape != (parents.shape[0], generators.move_count)):
            raise ValueError("graph expansion requires checked vertex codes and immediate goals")
        hashes, found, valid, scores = transition_metadata(
            scores, generators, central, zobrist, safe_count)
        solution = hashes
        ids = jnp.zeros_like(found)
    elif suffix_words is not None:
        hashes, found, valid, solution, ids = pallas_hash_k2_goal(
            *args, k1_table, suffix_words, bucket_count=bucket_count,
            suffix_count=suffix_count, interpret=interpret)
    else:
        if sparse:
            if zobrist.move_count != generators.shape[0]:
                raise ValueError('sparse S2 plan does not match move count')
            if sparse_hash_goal is None:
                sparse_hash_goal = pallas_sparse_hash_goal(
                    parents, zobrist, safe_count, interpret=interpret)
            hashes, found, valid = sparse_hash_goal
        elif k1_table is None:
            hashes, found, valid = pallas_hash_goal(*args, interpret=interpret)
        else:
            hashes, found, valid = pallas_hash_k1_goal(
                *args, k1_table, bucket_count=bucket_count, interpret=interpret)
        solution = hashes
        ids = jnp.zeros_like(found)
    # The scheduler's scorer ABI is [parents,moves]. Floating scores are
    # quantized before this function, while exact uint32 replay keys bypass
    # quantization. Flatten those keys into the candidate-major S2 ABI and
    # pad only the inactive tail required by the hash kernel's 128-wide tiles.
    if scores.dtype == jnp.uint32 and scores.shape == (
            parents.shape[0], generators.shape[0]):
        scores = scores.reshape((1, -1))
        padding = hashes.shape[1] - scores.shape[1]
        if padding < 0:
            raise ValueError('score matrix exceeds the padded S2 candidate capacity')
        if padding:
            scores = jnp.pad(
                scores, ((0, 0), (0, padding)),
                constant_values=jnp.uint32(0xffffffff))
    words, payload, count, error = pallas_candidate_metadata(
        hashes, scores, valid, parent_count, parent_base, payload_base,
        move_count=generators.shape[0], score_bins=score_bins, emit_payload=emit_payload,
        interpret=interpret)

    found = jnp.where((error[0, 0] == 0) & (valid == 1), found, jnp.uint32(0))
    return Stream2Batch(words, payload, count, error, found, solution, ids)
