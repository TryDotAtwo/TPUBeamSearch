"""Build the existing S2 batches for every slot in one TPU S3 ring."""
import jax.numpy as jnp

from .tpu_layout import BEAM_MAX_MOVES, pad_to_multiple


def prepare_stream2_ring_batches(chunks, generators, central, zobrist, counts,
                                 scores, bases, *, parent_batch, move_count,
                                 k1_table=None, bucket_count=0, suffix_words=None,
                                 suffix_count=0, k2_scan='unrolled', interpret=False):
    """Prepare the current Pallas S2 output for each slot of a logical ring.

    This is an extraction of the per-slot producer used by the fixed-depth
    search. It retains the current parent offsets, score tiles, solution
    handling and ring-local S3 payload IDs; it does not create an outer host
    ring pool or change producer/consumer overlap.
    """
    if (type(parent_batch) is not int or parent_batch <= 0
            or type(move_count) is not int or not 1 <= move_count <= BEAM_MAX_MOVES
            or chunks.ndim != 3 or chunks.shape[0] <= 0
            or chunks.shape[0] > 128 or chunks.shape[1] != parent_batch
            or chunks.dtype != jnp.uint8
            or generators.shape != (move_count, chunks.shape[2])
            or generators.dtype != jnp.int32
            or central.shape != (chunks.shape[2],) or central.dtype != jnp.uint8
            or zobrist.ndim != 2 or zobrist.dtype != jnp.uint32
            or counts.shape != (1, 128) or counts.dtype != jnp.uint32
            or scores.shape != (chunks.shape[0], 1,
                                pad_to_multiple(parent_batch * move_count, 128))
            or scores.dtype != jnp.uint32
            or bases.shape != (chunks.shape[0], 2) or bases.dtype != jnp.uint32
            or chunks.shape[0] * parent_batch * move_count > 0x1_0000_0000):
        raise ValueError('invalid ring producer geometry')

    # Resolve the S2 entry point at call time so instrumentation and existing
    # wrappers remain attached to the canonical stream2 module.
    from .beam_stream2_batch import pallas_stream2_batch

    slots = chunks.shape[0]
    return tuple(pallas_stream2_batch(
        chunks[slot], generators, central, zobrist,
        counts[0, slot:slot + 1], scores[slot], bases[slot],
        jnp.asarray([slot * parent_batch * move_count], jnp.uint32),
        k1_table=k1_table, bucket_count=bucket_count, suffix_words=suffix_words,
        suffix_count=suffix_count, k2_scan=k2_scan, interpret=interpret)
        for slot in range(slots))
