"""Experimental whole-ring S3 transaction and S4/S5 service.

This is wired into the opt-in whole-ring depth path. It reserves the entire
logical S3 batch plus the incoming budget before capturing a threshold and
retains private output banks until every rank agrees to the collector result.
By default it uses one post-S3 S4 service. An optional service window runs
between async peer-copy start and wait. A v5e-4 trace confirmed S4 kernels
inside those windows, but the matched benchmark was 2.24% slower, so this path
remains experimental and disabled by default.
"""
import jax
import jax.numpy as jnp

from .beam_ring_exchange import make_ring_stream3_collect_call
from .beam_round_reservation import make_round_reservation_call
from .beam_runner import (StreamRoundState, _bank_arrays, _collected_pairs,
                          _resident_pairs, _stack_tiles)
from .beam_s4_s5_service import (_pack_histogram_versions, _pack_ring_histograms, _with_fatal,
                                 capture_service_threshold, make_s4_service_call)
from .beam_s5_request import make_s5_request_call


def make_ring_stream_round_call(mesh, *, parent_batch, move_count, slot_count,
                                padded_slot_capacity, bins, period,
                                clean_ready_threshold, dirty_trigger,
                                recv_slot_capacity=None, force_dirty=False,
                                force_clean=False, interpret=False,
                                experimental_resident_collector=False,
                                experimental_tiled_transport=False,
                                experimental_pipeline_tiles=False,
                                experimental_overlap_local_transport=False,
                                experimental_split_peer_transport=False,
                                experimental_s4_during_peer_dma=False,
                                experimental_independent_s4=False,
                                experimental_scatter_histogram=False):
    """Reserve a whole ring, exchange S3, then service resident S4 pairs.

    The budget B is the unpadded native slot_count * parent_batch * move_count;
    the incoming budget R defaults to 2*B. Every rank reserves B+R on each
    pair, as in the existing multi-rank pressure protocol. Invalid input slots
    enter the same common refusal path without entering payload exchange.
    """
    if type(mesh.size) is not int or mesh.size < 2:
        raise ValueError('experimental ring round requires multiple ranks')
    if type(experimental_independent_s4) is not bool:
        raise ValueError('experimental_independent_s4 must be bool')
    if (type(experimental_s4_during_peer_dma) is not bool
            or (experimental_s4_during_peer_dma and
                (not experimental_split_peer_transport
                 or not experimental_overlap_local_transport or interpret))):
        raise ValueError('S4 during peer DMA requires split-peer and local-overlap TPU transport')
    if any(type(x) is not int or x <= 0 for x in (parent_batch, move_count, slot_count)):
        raise ValueError('invalid ring geometry')
    batch = parent_batch * move_count * slot_count
    receive = 2 * batch if recv_slot_capacity is None else recv_slot_capacity
    if type(receive) is not int or not batch <= receive <= 0xffffffff:
        raise ValueError('recv_slot_capacity must cover the logical local ring')
    def service_before_local_s3(a, b, controls, value):
        base_pairs, base_epoch, base_slots = value
        result = service(_collected_pairs(base_pairs, a, b, controls), base_epoch, base_slots)
        serviced, next_epoch, error, jobs = result
        return (*_bank_arrays(serviced, interpret=interpret),
                (serviced, next_epoch, error, jobs))

    collect = make_ring_stream3_collect_call(mesh, parent_batch=parent_batch,
        move_count=move_count, slot_count=slot_count,
        padded_slot_capacity=padded_slot_capacity, recv_slot_capacity=receive,
        interpret=interpret, experimental_resident_collector=experimental_resident_collector,
        experimental_tiled_transport=experimental_tiled_transport,
        experimental_pipeline_tiles=experimental_pipeline_tiles,
        experimental_overlap_local_transport=experimental_overlap_local_transport,
        experimental_split_peer_transport=experimental_split_peer_transport,
        pre_collect_fn=(service_before_local_s3 if experimental_s4_during_peer_dma else None))
    reserve = make_round_reservation_call(mesh, bins=bins, period=period, batch=batch,
                                          receive=receive, interpret=interpret,
                                          experimental_scatter_histogram=experimental_scatter_histogram)
    if experimental_independent_s4:
        from .beam_s4_parallel_experimental import make_parallel_s4_service_call
        service_factory = make_parallel_s4_service_call
    else:
        service_factory = make_s4_service_call
    service = service_factory(mesh, bins=bins,
        clean_ready_threshold=clean_ready_threshold, dirty_trigger=dirty_trigger,
        force_dirty=force_dirty, force_clean=force_clean, receive_reserve=receive,
        interpret=interpret, experimental_scatter_histogram=experimental_scatter_histogram)
    agree = make_s5_request_call(mesh, interpret=interpret)

    def call(state, words, parent_counts, slot_errors, beam, force, neutral,
             *, work_fn=None, work_value=None):
        shards = state.a.shape[0]
        width = ((bins + 127) // 128) * 128
        if (not 1 <= shards <= 64 or state.a.ndim != 3 or state.a.shape[1] != 8
                or state.b.shape != state.a.shape or state.controls.shape != (shards, 8, 128)
                or state.hist_a.shape != (2 * shards, width) or state.hist_b.shape != state.hist_a.shape
                or state.hist_active.shape != (1, 128)
                or any(x.shape != (1, 128) or x.dtype != jnp.uint32
                       for x in (parent_counts, slot_errors))):
            raise ValueError('invalid ring round storage or controls')
        lanes = jnp.arange(128, dtype=jnp.int32)[None]
        occupied = lanes < slot_count
        bad = jnp.any(occupied & ((parent_counts > jnp.uint32(parent_batch)) | (slot_errors != 0)))
        safe = jnp.where(occupied & (parent_counts <= jnp.uint32(parent_batch)),
                         parent_counts, jnp.uint32(0))
        amount = jnp.sum(safe, dtype=jnp.uint32) * jnp.uint32(move_count)
        # B is bounded by the ring transport (<=4096), so B+1 cannot wrap.
        count = jnp.where(bad, jnp.uint32(batch + 1), amount).reshape((1,))
        pairs = _resident_pairs(state, interpret=interpret)
        slots = (state.threshold_a, state.threshold_b, state.threshold_active)
        pairs, epoch, slots, denied = reserve(pairs, state.epoch, slots, beam, force, count)
        # Pallas S4 commits use HBM input/output aliases. Preserve the
        # post-reservation selector before speculative S4 runs in the peer-DMA
        # window, so a later rank-wide S3 refusal can restore it exactly.
        rollback_active = (_pack_histogram_versions(pairs, interpret=interpret)
                           if experimental_s4_during_peer_dma else None)

        empty_jobs = (jnp.zeros((2, 128), jnp.uint32),) * shards

        def reject(error, base_pairs, base_epoch, jobs, output_work_value, *,
                   restore_active=False):
            failed = tuple((p[0], p[1], _with_fatal(p[2], error, interpret=interpret), *p[3:])
                           for p in base_pairs)
            result = (failed, base_epoch, error, jobs)
            if work_fn is not None:
                result = (*result, output_work_value)
            return (*result, jnp.asarray(restore_active, jnp.bool_))

        def advance(_):
            threshold = capture_service_threshold(slots, interpret=interpret)
            collect_kwargs = dict(work_fn=work_fn, work_value=work_value)
            if experimental_s4_during_peer_dma:
                collect_kwargs['pre_collect_value'] = (pairs, epoch, slots)
            collected = collect(*_bank_arrays(pairs, interpret=interpret),
                words, parent_counts, slot_errors, threshold, neutral, **collect_kwargs)
            a, b, controls, local_error = collected[:4]
            output_work_value = collected[4] if work_fn is not None else work_value
            if experimental_s4_during_peer_dma:
                pre_index = 4 + int(work_fn is not None)
                pre_pairs, pre_epoch, pre_error, pre_jobs = collected[pre_index]
            else:
                pre_pairs, pre_epoch, pre_error, pre_jobs = pairs, epoch, jnp.zeros_like(local_error), empty_jobs
            common_error = agree(jnp.maximum(local_error, pre_error))
            def accept(_):
                result = service(_collected_pairs(pre_pairs, a, b, controls), pre_epoch, slots)
                if work_fn is not None:
                    result = (*result, output_work_value)
                return (*result, jnp.bool_(False))
            return jax.lax.cond(common_error[0, 0] != 0,
                                # Both the pre-S3 S4 service and next-ring S2
                                # work are speculative until this rank-wide
                                # decision. A failed local/peer admission must
                                # retain the post-reservation state, not publish
                                # those provisional updates.
                                lambda _: reject(common_error, pairs, epoch,
                                                 empty_jobs, work_value,
                                                 restore_active=experimental_s4_during_peer_dma),
                                accept, None)

        result = jax.lax.cond(denied[0, 0] != 0,
            # Reservation may have completed a pressure update before refusing
            # the ring. Preserve that post-reservation selector in the opt-in
            # overlap mode just as for a later rank-wide S3 refusal.
            lambda _: reject(denied, pairs, epoch, empty_jobs, work_value,
                             restore_active=experimental_s4_during_peer_dma),
            advance, None)
        pairs, epoch, error, jobs = result[:4]
        hist_a, hist_b, active = _pack_ring_histograms(
            pairs, state.hist_a, state.hist_b, state.epoch, epoch, interpret=interpret)
        if rollback_active is not None:
            rollback_index = 5 if work_fn is not None else 4
            active = jax.lax.cond(result[rollback_index],
                                  lambda _: rollback_active,
                                  lambda _: active, None)
        next_state = StreamRoundState(*_bank_arrays(pairs, interpret=interpret),
            hist_a, hist_b, active, epoch, *slots)
        output = (next_state, error, _stack_tiles(jobs, interpret=interpret))
        return (*output, result[4]) if work_fn is not None else output

    return call
