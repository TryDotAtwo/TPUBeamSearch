"""Experimental S2 slot construction feeding one complete S3 ring.

This is an explicitly serialized correctness path. Each slot enters the same
solved/error collectives on every rank, and a hit does not cancel later slots.
The outer scheduler supplies complete aligned rings and preserves the
depth-wide stop boundary in the opt-in search_model_frontiers path.
"""
import jax.numpy as jnp

from .beam_candidate_round import CandidateRoundState
from .beam_ring_round import make_ring_stream_round_call
from .beam_solved_service import make_solved_batch_service
from .beam_stream2_batch import Stream2Batch, pallas_stream2_batch
from .tpu_layout import BEAM_MAX_BATCH_CANDIDATES, BEAM_MAX_MOVES, pad_to_multiple


def make_ring_candidate_round_call(mesh, *, parent_batch, move_count, slot_count,
                                   bins, period, clean_ready_threshold, dirty_trigger,
                                   stop_on_found, recv_slot_capacity=None,
                                   interpret=False, experimental_resident_collector=False,
                                   experimental_tiled_transport=False,
                                   experimental_pipeline_tiles=False,
                                   experimental_overlap_local_transport=False,
                                   experimental_split_peer_transport=False,
                                   experimental_s4_during_peer_dma=False,
                                   experimental_independent_s2=False,
                                   experimental_independent_s4=False,
                                   experimental_scatter_histogram=False):
    """Build hash/solved records for every slot, then admit one whole S3 ring.

    All slots finish even when one finds a solution, matching in-flight ring
    ownership. The caller must keep issuing rings until the multi-rank depth
    boundary when stop_on_found is enabled. Any fatal status makes the whole
    result private and unpublishable, including any earlier solved records.
    """
    if (type(parent_batch) is not int or parent_batch <= 0
            or type(move_count) is not int or not 1 <= move_count <= BEAM_MAX_MOVES
            or type(slot_count) is not int or not 1 <= slot_count <= 128
            or parent_batch * move_count > BEAM_MAX_BATCH_CANDIDATES
            or type(stop_on_found) is not bool
            or type(experimental_independent_s2) is not bool):
        raise ValueError('invalid S2 ring geometry or stop mode')
    padded = pad_to_multiple(parent_batch * move_count, 128)
    ring = make_ring_stream_round_call(mesh, parent_batch=parent_batch, move_count=move_count,
        slot_count=slot_count, padded_slot_capacity=padded, bins=bins, period=period,
        clean_ready_threshold=clean_ready_threshold, dirty_trigger=dirty_trigger,
        recv_slot_capacity=recv_slot_capacity, interpret=interpret,
        experimental_resident_collector=experimental_resident_collector,
        experimental_tiled_transport=experimental_tiled_transport,
        experimental_pipeline_tiles=experimental_pipeline_tiles,
        experimental_overlap_local_transport=experimental_overlap_local_transport,
        experimental_split_peer_transport=experimental_split_peer_transport,
        experimental_s4_during_peer_dma=experimental_s4_during_peer_dma,
        experimental_independent_s4=experimental_independent_s4,
        experimental_scatter_histogram=experimental_scatter_histogram)
    solved = make_solved_batch_service(mesh, local_rank=None, stop_on_found=stop_on_found,
                                      interpret=interpret)

    def call(state, parents, generators, central, zobrist, parent_counts, scores,
             parent_bases, depth, beam, force, neutral, *, k1_table=None,
             bucket_count=0, suffix_words=None, suffix_count=0, k2_scan='unrolled',
             work_fn=None, work_value=None, prebuilt_batches=None):
        if (parents.ndim != 3 or parents.shape[:2] != (slot_count, parent_batch)
                or parents.dtype != jnp.uint8
                or generators.shape != (move_count, parents.shape[2]) or generators.dtype != jnp.int32
                or parent_counts.shape != (1, 128) or parent_counts.dtype != jnp.uint32
                or scores.shape != (slot_count, 1, padded) or scores.dtype != jnp.uint32
                or parent_bases.shape != (slot_count, 2) or parent_bases.dtype != jnp.uint32
                or any(x.shape != (1, 128) or x.dtype != jnp.uint32
                       for x in (state.error, state.stop))):
            raise ValueError('invalid S2 ring inputs')
        # A prebuilt batch is private to the immediately preceding ring's
        # transport work. The internal scheduler owns matching it with these
        # parent, score and offset inputs; only independent S2 may use it.
        if prebuilt_batches is not None:
            if (not experimental_independent_s2 or not isinstance(prebuilt_batches, tuple)
                    or len(prebuilt_batches) != slot_count
                    or any(not isinstance(batch, Stream2Batch)
                           or batch.words.shape != (8, padded)
                           or batch.words.dtype != jnp.uint32 for batch in prebuilt_batches)):
                raise ValueError('invalid private S2 ring batches')
        initial_fatal = ((state.error[0, 0] != 0)
                         | jnp.any(state.streams.controls[:, 7, 0] != 0))
        error = state.error.at[0, 0].max(initial_fatal.astype(jnp.uint32))
        stop = state.stop
        arena, control = state.solved, state.solved_control
        words = []
        slot_errors = jnp.zeros((1, 128), jnp.uint32)

        def build_slot(slot, preceding_error):
            parent_count = jnp.where(preceding_error[0, 0] == 0, parent_counts[0, slot],
                                     jnp.uint32(0)).reshape((1,))
            payload_base = jnp.asarray([slot * parent_batch * move_count], jnp.uint32)
            return pallas_stream2_batch(parents[slot], generators, central, zobrist,
                parent_count, scores[slot], parent_bases[slot], payload_base,
                k1_table=k1_table, bucket_count=bucket_count, suffix_words=suffix_words,
                suffix_count=suffix_count, k2_scan=k2_scan, interpret=interpret)

        # Speculative S2 outputs are private. Removing the cross-slot solved
        # dependency permits independent producers in the XLA graph; it does
        # not guarantee that the TPU schedules them concurrently. Solved
        # records are still admitted in slot order below, and prior_error gates
        # every later append after any rank reports a fatal error.
        batches = (prebuilt_batches if prebuilt_batches is not None else
                   [build_slot(slot, error) for slot in range(slot_count)]
                   if experimental_independent_s2 else None)
        for slot in range(slot_count):
            batch = batches[slot] if batches is not None else build_slot(slot, error)
            arena, control, current_error, current_stop = solved(
                arena, control, batch, depth, error)
            error = jnp.maximum(error, current_error)
            stop = jnp.maximum(stop, current_stop)
            slot_failed = ((batch.error[0, 0] != 0) | (error[0, 0] != 0)).astype(jnp.uint32)
            slot_errors = slot_errors.at[0, slot].set(slot_failed)
            words.append(batch.words)
        result = ring(state.streams, jnp.stack(words), parent_counts,
                      slot_errors, beam, force, neutral, work_fn=work_fn, work_value=work_value)
        streams, ring_error, jobs = result[:3]
        error = jnp.maximum(error, ring_error)
        stop = jnp.maximum(stop, error)
        output = (CandidateRoundState(streams, arena, control, error, stop), jobs)
        return (*output, result[3]) if work_fn is not None else output

    return call
