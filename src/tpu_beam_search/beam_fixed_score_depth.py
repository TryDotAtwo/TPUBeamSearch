"""Serialized fixed-score depth from the previous frontier to private results.

This bounded integration baseline accepts optional K1/K2 tables. It can consume
precomputed scores or a bounded-group scoring callback, but does not implement
multi-host publication or scalable S3 storage.
All ranks must use the same padded parent capacity and static batch schedule.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .beam_candidate_round import make_candidate_round_call
from .beam_final_depth import make_final_depth_call
from .beam_runner import StreamRoundState, _bank_arrays, _resident_pairs
from .beam_s4_s5_service import _pack_histograms, capture_service_threshold, make_s4_service_call
from .beam_s5_request import make_s5_request_call
from .tpu_layout import BEAM_MAX_BATCH_CANDIDATES, BEAM_MAX_MOVES, pad_to_multiple


class FixedScoreDepthAttempt(NamedTuple):
    candidates: object
    final: object
    target_counts: jax.Array
    keep: jax.Array
    phase_counts: jax.Array
    response_error: jax.Array
    history_error: jax.Array
    cutoff: jax.Array


def _scan_score_batches(state, parents, generators, score_input, *, parent_batch,
                        inference_batch, score_batch_fn, run_batch, score_capacity=128,
                        stop_on_found=False, parent_count=None, experimental_depth_stop=False):
    """Score bounded groups and admit exactly the original candidate batches.

    Only one inference group's scores and model workspace are live in the
    outer scan. A short final group is padded for the model, but its padding
    does not add extra candidate rounds or collective epochs.
    """
    batches_per_group = inference_batch // parent_batch
    num_batches = parents.shape[0] // parent_batch
    full_groups, tail_batches = divmod(num_batches, batches_per_group)

    def check_scores(scores):
        if scores.shape != (batches_per_group, 1, score_capacity) or scores.dtype != jnp.uint32:
            raise ValueError('model score batch has invalid shape or dtype')
        return scores

    def score_if_live(chunk, start):
        if parent_count is None:
            return check_scores(score_batch_fn(chunk, generators, score_input))
        # Scoring is rank-local.  Even an empty rank must still execute every
        # candidate round below, because those rounds contain collectives.
        return jax.lax.cond(parent_count[0] > start,
            lambda _: check_scores(score_batch_fn(chunk, generators, score_input)),
            lambda _: jnp.zeros((batches_per_group, 1, score_capacity), jnp.uint32), None)

    def process_group(current, group_index):
        start = group_index * inference_batch
        chunk = jax.lax.dynamic_slice_in_dim(parents, start, inference_batch, axis=0)
        scores = score_if_live(chunk, start)
        indices = (group_index * batches_per_group
                   + jnp.arange(batches_per_group, dtype=jnp.uint32))
        current, _ = jax.lax.scan(run_batch, current, (indices, scores))
        return current, None

    def group(current, group_index):
        if stop_on_found:
            # Experimental depth-stop ignores a hit but never a common error.
            halted = ((current.error if experimental_depth_stop else current.stop)[0, 0] != 0)
            return jax.lax.cond(halted,
                lambda value: (value, None),
                lambda value: process_group(value, group_index), current)
        return process_group(current, group_index)

    if full_groups:
        state, _ = jax.lax.scan(group, state, jnp.arange(full_groups, dtype=jnp.uint32))
    if tail_batches:
        start = full_groups * inference_batch
        tail = parents[start:]
        tail = jnp.pad(tail, ((0, inference_batch - tail.shape[0]), (0, 0)))
        def process_tail(current):
            scores = score_if_live(tail, start)[:tail_batches]
            indices = jnp.arange(full_groups * batches_per_group, num_batches, dtype=jnp.uint32)
            return jax.lax.scan(run_batch, current, (indices, scores))[0]
        if stop_on_found:
            halted = ((state.error if experimental_depth_stop else state.stop)[0, 0] != 0)
            state = jax.lax.cond(halted, lambda value: value, process_tail, state)
        else:
            state = process_tail(state)
    return state


def _run_ring_schedule(carry, ring, *, num_rings, live_rings=None):
    """Run rings in order, optionally ending at a rank-uniform live bound."""
    if type(num_rings) is not int or not 0 <= num_rings <= 0xffffffff:
        raise ValueError('invalid ring count')
    if live_rings is None:
        return jax.lax.scan(ring, carry, jnp.arange(num_rings, dtype=jnp.uint32))[0]
    limit = jnp.minimum(jnp.asarray(live_rings, jnp.uint32), jnp.uint32(num_rings))

    def condition(value):
        index, _ = value
        return index < limit

    def step(value):
        index, state = value
        state, _ = ring(state, index)
        return index + jnp.uint32(1), state

    return jax.lax.while_loop(condition, step, (jnp.uint32(0), carry))[1]


def _scan_prefetched_ring_scores(state, parents, generators, score_input, parent_count, *,
                                 parent_batch, inference_batch, slot_count, score_capacity,
                                 score_batch_fn, is_active, admit_ring,
                                 prefetch_in_transport=False, live_rings=None,
                                 prepare_ring_fn=None, ready_ring_count=1):
    """Speculate the next aligned score group while admitting the current ring.

    This creates independent producers in the device graph, but does not
    guarantee TPU overlap. The precomputed scores stay private and the next
    ring is admitted only after the preceding ring's state/error is known.
    """
    if (type(parent_batch) is not int or parent_batch <= 0
            or type(inference_batch) is not int or inference_batch <= 0
            or type(slot_count) is not int or slot_count <= 0
            or inference_batch % (parent_batch * slot_count)
            or not parents.shape[0] or parents.shape[0] % parent_batch):
        raise ValueError('prefetched score groups must be aligned with complete rings')
    if prepare_ring_fn is not None and (not callable(prepare_ring_fn) or not prefetch_in_transport):
        raise ValueError('S2 prefetch requires a callable and peer transport overlap')
    if (type(ready_ring_count) is not int or not 1 <= ready_ring_count <= 4
            or (ready_ring_count > 1 and prepare_ring_fn is None)):
        raise ValueError('S2 ready-ring queue requires 1-4 rings and peer S2 prefetch')
    batches_per_group = inference_batch // parent_batch
    rings_per_group = batches_per_group // slot_count
    num_batches = parents.shape[0] // parent_batch
    num_rings = (num_batches + slot_count - 1) // slot_count
    num_groups = (num_batches + batches_per_group - 1) // batches_per_group
    padded = jnp.pad(parents, ((0, num_groups * inference_batch - parents.shape[0]), (0, 0)))
    shape = (batches_per_group, 1, score_capacity)
    empty = jnp.zeros(shape, jnp.uint32)

    def score_group(group, enabled):
        start = group * jnp.uint32(inference_batch)
        def score(_):
            chunk = jax.lax.dynamic_slice_in_dim(padded, start, inference_batch, axis=0)
            result = score_batch_fn(chunk, generators, score_input)
            if result.shape != shape or result.dtype != jnp.uint32:
                raise ValueError('model score batch has invalid shape or dtype')
            return result
        return jax.lax.cond(enabled & (group < jnp.uint32(num_groups)) & (parent_count[0] > start),
                            score, lambda _: empty, None)

    initial_scores = score_group(jnp.uint32(0), is_active(state, jnp.uint32(0)))

    if prepare_ring_fn is not None:
        # The queue holds private S2 results in source-ring order. S3 consumes
        # the head only after the preceding ring's common decision.
        ready_count = min(ready_ring_count, num_rings)
        initial_queue = []
        cached_scores = initial_scores
        cached_group = 0
        for ring_index in range(ready_count):
            group_index = ring_index // rings_per_group
            if group_index != cached_group:
                cached_scores = score_group(jnp.uint32(group_index),
                                            is_active(state, jnp.uint32(ring_index)))
                cached_group = group_index
            within = ring_index % rings_per_group
            ring_scores = jax.lax.dynamic_slice_in_dim(
                cached_scores, within * slot_count, slot_count, axis=0)
            batches = prepare_ring_fn(jnp.uint32(ring_index), ring_scores)
            initial_queue.append((ring_scores, batches))
        initial_queue = tuple(initial_queue)

        def one_ring_with_s2(carry, index):
            current, cached_scores, cached_group, queue = carry

            def process(value):
                current, cached_scores, cached_group, queue = value
                ring_scores, batches = queue[0]
                next_index = index + jnp.uint32(ready_count)
                enabled = ((next_index < jnp.uint32(num_rings))
                           & is_active(current, next_index))

                def prepare_next(payload):
                    previous_scores, previous_group, previous_queue, enabled, next_index = payload

                    def prepare(_):
                        next_group = next_index // jnp.uint32(rings_per_group)
                        next_scores = jax.lax.cond(next_group != previous_group,
                            lambda _: score_group(next_group, jnp.bool_(True)),
                            lambda _: previous_scores, None)
                        next_within = next_index % jnp.uint32(rings_per_group)
                        next_ring_scores = jax.lax.dynamic_slice_in_dim(
                            next_scores, next_within * jnp.uint32(slot_count), slot_count, axis=0)
                        next_batches = prepare_ring_fn(next_index, next_ring_scores)
                        next_queue = previous_queue[1:] + ((next_ring_scores, next_batches),)
                        return next_scores, next_group, next_queue

                    def rotate(_):
                        next_queue = previous_queue[1:] + (previous_queue[0],)
                        return previous_scores, previous_group, next_queue

                    next_scores, next_group, next_queue = jax.lax.cond(enabled, prepare, rotate, None)
                    return next_scores, next_group, next_queue, enabled, next_index

                payload = (cached_scores, cached_group, queue, enabled, next_index)
                current, (next_scores, next_group, next_queue, _, _) = admit_ring(
                    current, ring_scores, index, work_fn=prepare_next,
                    work_value=payload, prebuilt_batches=batches)
                return current, next_scores, next_group, next_queue

            return jax.lax.cond(is_active(current, index), process,
                                lambda value: value, carry), None

        state, _, _, _ = _run_ring_schedule((state, cached_scores, jnp.uint32(cached_group), initial_queue),
            one_ring_with_s2, num_rings=num_rings, live_rings=live_rings)
        return state

    def one_ring(carry, index):
        current, cached = carry
        def process(value):
            current, cached = value
            within = index % jnp.uint32(rings_per_group)
            group = index // jnp.uint32(rings_per_group)
            ring_scores = jax.lax.dynamic_slice_in_dim(cached, within * jnp.uint32(slot_count),
                                                        slot_count, axis=0)
            next_index = index + jnp.uint32(1)
            prefetch = ((within == jnp.uint32(rings_per_group - 1))
                        & (next_index < jnp.uint32(num_rings)) & is_active(current, next_index))
            # This is independent of the current ring's S2/S3/S4 result. A
            # failure there still prevents admission of the speculative group.
            if prefetch_in_transport:
                # The admission path may invoke this producer while a peer
                # transfer is in flight. Carry both the predicate and group
                # through its barrier: otherwise a true score branch could
                # be scheduled before start without depending on cached.
                def prepare_next(payload):
                    previous, enabled, next_group = payload
                    result = jax.lax.cond(enabled,
                        lambda _: score_group(next_group, jnp.bool_(True)),
                        lambda _: previous, None)
                    return result, enabled, next_group
                payload = (cached, prefetch, group + jnp.uint32(1))
                current, (next_scores, _, _) = admit_ring(current, ring_scores, index,
                                                           prepare_next, payload)
            else:
                next_scores = jax.lax.cond(prefetch,
                    lambda _: score_group(group + jnp.uint32(1), jnp.bool_(True)),
                    lambda _: cached, None)
                current, _ = admit_ring(current, ring_scores, index)
            return current, next_scores
        return jax.lax.cond(is_active(current, index), process, lambda value: value, carry), None

    state, _ = _run_ring_schedule((state, initial_scores), one_ring,
                                  num_rings=num_rings, live_rings=live_rings)
    return state


def _mark_invalid_model_scores(state, score, count, move_count):
    """Make a nonfinite model output fatal only in the live candidate prefix."""
    live = jnp.arange(score.shape[-1], dtype=jnp.uint32) < count[0] * jnp.uint32(move_count)
    invalid = jnp.any(live & (score[0] == jnp.uint32(0xffffffff)))
    error = state.error.at[0, 0].set(jnp.maximum(state.error[0, 0], invalid.astype(jnp.uint32)))
    return state._replace(error=error)


def make_fixed_score_depth_call(mesh, *, state_len, move_count, parent_batch,
                                bins, period, clean_ready_threshold, dirty_trigger,
                                stream3_batch_candidates=128, recv_slot_capacity=None,
                                interpret=False, score_batch_fn=None, inference_batch=None,
                                reject_invalid_scores=False, stop_on_found=False,
                                experimental_live_schedule=False,
                                experimental_bounded_live_loop=False,
                                experimental_resident_collector=False,
                                experimental_depth_stop=False,
                                experimental_ring_slots=None,
                                experimental_tiled_transport=False,
                                experimental_pipeline_tiles=False,
                                experimental_overlap_local_transport=False,
                                experimental_split_peer_transport=False,
                                experimental_s4_during_peer_dma=False,
                                experimental_split_peer_score_overlap=False,
                                experimental_split_peer_s2_overlap=False,
                                experimental_s2_ready_rings=1,
                                experimental_independent_s2=False,
                                experimental_independent_s4=False,
                                experimental_prefetch_score_groups=False,
                                experimental_scatter_histogram=False):
    """Build one uniform, bounded fixed-score depth; final outputs are private.

    Without a score callback, scores are [num_batches,1,128|256] uint32. With one,
    the score argument is the callback's model input tree and each group is
    scored immediately before its candidate batches are admitted. The parent
    frontier is padded to a multiple of parent_batch. Each parent/move score is
    parent-major within its batch. A local parent count beyond the padded frontier is agreed as a
    fatal error before any rank admits records. The two drain passes process
    at most one dirty bank per shard per pass after all batches have finished.
    The returned frontier/history require a separate checked publication call.
    In first-solution mode, a globally agreed hit skips later batches and the
    incomplete current depth is returned without drain or materialization.

    The opt-in live schedule uses a common max parent count to omit globally
    empty trailing candidate rounds. It is experimental: changing when empty
    rounds service S4/threshold pressure can affect intermediate state and must
    be compared against the native dispatcher under pressure before adoption.
    The separate resident-collector option is experimental and keeps all
    collector results private until the rank-wide error agreement completes.
    Experimental depth-stop continues live batches after a solution, drains S4,
    then returns records for selection at the depth boundary. It remains a
    bounded serialized prototype and has not been checked on physical TPU.
    Experimental ring slots group S2 batches into a whole S3 transaction.
    Grouped scoring keeps one independently sized model batch cached across
    rings; the path remains serialized and does not overlap S1 with S2/S3.
    Optional aligned score prefetch exposes the next group independently, but
    does not establish hardware concurrency or a speedup by itself.
    The experimental split-peer/score option places that producer between
    the first peer start and wait; runtime scheduling still requires tracing.
    The experimental S4-during-peer-DMA option services records already ready
    in resident A/B after peer start and before local S3 admission, then keeps
    the ordinary post-S3 service. It requires split-peer and local-overlap
    transport; only physical comparison can establish whether TPU execution
    overlaps the outstanding DMA.
    The separate S2/peer experiment fills a bounded private ready-ring queue
    during a peer-transfer window. S3 consumes its head in source order; a
    rank-common fatal error prevents admission of later rings, including in
    collect mode. More queued rings do not imply physical concurrency or speed.
    Independent S4 schedules distinct pair transactions in the ring and drain
    graphs, but does not establish simultaneous execution or overlap with S3.
    The request-2 pressure service retains its original serialized behavior.
    """
    if (type(parent_batch) is not int or parent_batch <= 0
            or type(move_count) is not int or not 1 <= move_count <= BEAM_MAX_MOVES
            or parent_batch * move_count > BEAM_MAX_BATCH_CANDIDATES
            or min(parent_batch * move_count, 128) > stream3_batch_candidates):
        raise ValueError('invalid parent batch or configured candidate capacity')
    if type(experimental_live_schedule) is not bool:
        raise ValueError('experimental_live_schedule must be bool')
    if (type(experimental_bounded_live_loop) is not bool
            or (experimental_bounded_live_loop
                and (not experimental_live_schedule or experimental_ring_slots is None))):
        raise ValueError('bounded live loop requires a live-scheduled S3 ring')
    if type(experimental_depth_stop) is not bool:
        raise ValueError('experimental_depth_stop must be bool')
    if type(experimental_scatter_histogram) is not bool:
        raise ValueError('experimental_scatter_histogram must be bool')
    if (type(experimental_tiled_transport) is not bool
            or (experimental_tiled_transport and experimental_ring_slots is None)):
        raise ValueError('experimental tiled transport requires an S3 ring')
    if (type(experimental_pipeline_tiles) is not bool
            or (experimental_pipeline_tiles and not experimental_tiled_transport)):
        raise ValueError('experimental pipeline requires tiled transport')
    if (type(experimental_overlap_local_transport) is not bool
            or (experimental_overlap_local_transport and not experimental_tiled_transport)):
        raise ValueError('experimental local transport overlap requires tiled transport')
    if (type(experimental_split_peer_transport) is not bool or
            (experimental_split_peer_transport and
             (not experimental_tiled_transport or interpret))):
        raise ValueError('split peer transport requires tiled TPU transport')
    if (type(experimental_s4_during_peer_dma) is not bool
            or (experimental_s4_during_peer_dma and
                (experimental_ring_slots is None or not experimental_tiled_transport
                 or not experimental_split_peer_transport
                 or not experimental_overlap_local_transport or interpret))):
        raise ValueError('S4 during peer DMA requires split-peer and local-overlap TPU transport')
    if (type(experimental_independent_s2) is not bool
            or (experimental_independent_s2 and experimental_ring_slots is None)):
        raise ValueError('experimental independent S2 requires an S3 ring')
    if (type(experimental_independent_s4) is not bool
            or (experimental_independent_s4 and experimental_ring_slots is None)):
        raise ValueError('experimental independent S4 requires an S3 ring')
    if (experimental_ring_slots is not None
            and (type(experimental_ring_slots) is not int or experimental_ring_slots <= 0
                 or stream3_batch_candidates != parent_batch * move_count * experimental_ring_slots
                 or (stop_on_found and not experimental_depth_stop))):
        raise ValueError('experimental ring requires a whole S3 batch and depth stop')
    score_capacity = pad_to_multiple(parent_batch * move_count, 128)
    if score_batch_fn is None:
        if inference_batch is not None:
            raise ValueError('inference batch requires a score callback')
    elif (not callable(score_batch_fn) or type(inference_batch) is not int
          or inference_batch <= 0 or inference_batch % parent_batch):
        raise ValueError('inference batch must be a positive multiple of parent batch')
    if (type(experimental_prefetch_score_groups) is not bool
            or (experimental_prefetch_score_groups and
                (experimental_ring_slots is None or score_batch_fn is None
                 or inference_batch % (parent_batch * experimental_ring_slots)))):
        raise ValueError('score prefetch requires model groups aligned with complete S3 rings')
    if (type(experimental_split_peer_score_overlap) is not bool or
            (experimental_split_peer_score_overlap and
             (not experimental_split_peer_transport or not experimental_prefetch_score_groups))):
        raise ValueError('score/peer overlap requires split transport and aligned score prefetch')
    if (type(experimental_split_peer_s2_overlap) is not bool or
            (experimental_split_peer_s2_overlap and
             (not experimental_split_peer_score_overlap or not experimental_independent_s2
              or (stop_on_found and not experimental_depth_stop)))):
        raise ValueError('S2/peer overlap requires independent S2, score overlap and coordinated error stop')
    if (type(experimental_s2_ready_rings) is not int or not 1 <= experimental_s2_ready_rings <= 4
            or (experimental_s2_ready_rings > 1 and not experimental_split_peer_s2_overlap)):
        raise ValueError('multiple S2 ready rings require split-peer S2 overlap and a count in [1,4]')
    if experimental_ring_slots is None:
        candidate_round = make_candidate_round_call(
            mesh, bins=bins, period=period, clean_ready_threshold=clean_ready_threshold,
            dirty_trigger=dirty_trigger, stop_on_found=stop_on_found,
            stream3_batch_candidates=stream3_batch_candidates,
            recv_slot_capacity=recv_slot_capacity, interpret=interpret,
            experimental_resident_collector=experimental_resident_collector,
            experimental_depth_stop=experimental_depth_stop,
            experimental_scatter_histogram=experimental_scatter_histogram,
        )
    else:
        from .beam_ring_candidate import make_ring_candidate_round_call
        candidate_round = make_ring_candidate_round_call(
            mesh, parent_batch=parent_batch, move_count=move_count,
            slot_count=experimental_ring_slots, bins=bins, period=period,
            clean_ready_threshold=clean_ready_threshold, dirty_trigger=dirty_trigger,
            stop_on_found=stop_on_found, recv_slot_capacity=recv_slot_capacity,
            interpret=interpret, experimental_resident_collector=experimental_resident_collector,
            experimental_tiled_transport=experimental_tiled_transport,
            experimental_pipeline_tiles=experimental_pipeline_tiles,
            experimental_overlap_local_transport=experimental_overlap_local_transport,
            experimental_split_peer_transport=experimental_split_peer_transport,
            experimental_s4_during_peer_dma=experimental_s4_during_peer_dma,
            experimental_independent_s2=experimental_independent_s2,
            experimental_independent_s4=experimental_independent_s4,
            experimental_scatter_histogram=experimental_scatter_histogram)
    if experimental_independent_s4:
        from .beam_s4_parallel_experimental import make_parallel_s4_service_call
        drain_factory = make_parallel_s4_service_call
    else:
        drain_factory = make_s4_service_call
    drain = drain_factory(
        mesh, bins=bins, clean_ready_threshold=clean_ready_threshold,
        dirty_trigger=dirty_trigger, force_dirty=True, receive_reserve=0,
        interpret=interpret, experimental_scatter_histogram=experimental_scatter_histogram,
    )
    agree = make_s5_request_call(mesh, lanes=2 if experimental_live_schedule else 1,
                                 interpret=interpret)
    final_depth = make_final_depth_call(mesh, state_len=state_len, move_count=move_count,
                                       bins=bins, return_threshold=True, interpret=interpret)

    def call(state, parents, generators, central, zobrist, scores, parent_count,
             depth, beam, force, neutral, destination, *, k1_table=None, bucket_count=0,
             suffix_words=None, suffix_count=0, k2_scan='unrolled'):
        if (parents.ndim != 2 or parents.dtype != jnp.uint8 or not parents.shape[0]
                or parents.shape[0] % parent_batch
                or generators.shape != (move_count, parents.shape[1])
                or generators.dtype != jnp.int32
                or parent_count.shape != (1,) or parent_count.dtype != jnp.uint32):
            raise ValueError('invalid fixed-score frontier or schedule geometry')
        if score_batch_fn is None and (scores.shape != (parents.shape[0] // parent_batch, 1, score_capacity)
                                       or scores.dtype != jnp.uint32):
            raise ValueError('invalid fixed-score frontier or schedule geometry')
        if parents.shape[0] > 0xffffffff:
            raise ValueError('parent capacity exceeds the uint32 count ABI')

        local_error = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(
            ((parent_count[0] > parents.shape[0]) | (state.error[0, 0] != 0)).astype(jnp.uint32))
        if experimental_live_schedule:
            local_error = local_error.at[0, 1].set(parent_count[0])
        common = agree(local_error)
        common_error = common.at[0, 1].set(jnp.uint32(0)) if experimental_live_schedule else common
        if experimental_live_schedule:
            # Divide before adding so even a malformed UINT32_MAX input cannot
            # wrap the bound. On error retain the old full failure schedule.
            maximum = common[0, 1]
            live_batches = maximum // jnp.uint32(parent_batch) + (
                maximum % jnp.uint32(parent_batch) != 0).astype(jnp.uint32)
            live_batches = jnp.where(common_error[0, 0] != 0,
                jnp.uint32(parents.shape[0] // parent_batch), live_batches)
        state = state._replace(error=common_error,
                               stop=jnp.maximum(state.stop, common_error))
        if stop_on_found:
            # Even externally supplied initial state must take a common branch
            # before any rank can skip a later collective.
            state = state._replace(stop=agree(state.stop))

        def active_batch(current, item):
            index, score = item
            offset = index * parent_batch
            chunk = jax.lax.dynamic_slice_in_dim(parents, offset, parent_batch, axis=0)
            remaining = jnp.where(parent_count[0] > offset,
                                  parent_count[0] - offset, jnp.uint32(0))
            count = jnp.asarray([jnp.minimum(remaining, parent_batch)], jnp.uint32)
            base = jnp.stack((offset.astype(jnp.uint32), jnp.uint32(0)))
            if reject_invalid_scores:
                current = _mark_invalid_model_scores(current, score, count, move_count)
            next_state, _ = candidate_round(current, chunk, generators, central, zobrist,
                count, score, base, jnp.zeros((1,), jnp.uint32), depth, beam, force, neutral,
                k1_table=k1_table, bucket_count=bucket_count,
                suffix_words=suffix_words, suffix_count=suffix_count, k2_scan=k2_scan)
            return next_state, None

        def run_batch(current, item):
            if experimental_live_schedule:
                active = item[0] < live_batches
                if stop_on_found:
                    active &= (current.error if experimental_depth_stop else current.stop)[0, 0] == 0
                return jax.lax.cond(active,
                    lambda value: active_batch(value, item),
                    lambda value: (value, None), current)
            if stop_on_found:
                halted = ((current.error if experimental_depth_stop else current.stop)[0, 0] != 0)
                return jax.lax.cond(halted,
                    lambda value: (value, None),
                    lambda value: active_batch(value, item), current)
            return active_batch(current, item)

        if experimental_ring_slots is not None:
            slots = experimental_ring_slots
            num_batches = parents.shape[0] // parent_batch
            num_rings = (num_batches + slots - 1) // slots
            ring_parents = slots * parent_batch
            if num_rings * ring_parents > 0xffffffff:
                raise ValueError('padded ring frontier exceeds uint32 parent offsets')
            padded_parents = jnp.pad(parents,
                ((0, num_rings * ring_parents - parents.shape[0]), (0, 0)))
            if score_batch_fn is None:
                padded_scores = jnp.pad(scores,
                    ((0, num_rings * slots - num_batches), (0, 0), (0, 0)))
            else:
                batches_per_group = inference_batch // parent_batch
                groups = (num_batches + batches_per_group - 1) // batches_per_group
                if groups * inference_batch > 0xffffffff:
                    raise ValueError('padded inference frontier exceeds uint32 parent offsets')
                score_parents = jnp.pad(parents,
                    ((0, groups * inference_batch - parents.shape[0]), (0, 0)))
            slot_offsets = jnp.arange(slots, dtype=jnp.uint32) * jnp.uint32(parent_batch)
            if experimental_live_schedule:
                live_rings = live_batches // jnp.uint32(slots) + (
                    live_batches % jnp.uint32(slots) != 0).astype(jnp.uint32)

            def ring_inputs(index):
                first_parent = index * jnp.uint32(ring_parents)
                offsets = first_parent + slot_offsets
                remaining = jnp.where(parent_count[0] > offsets,
                                      parent_count[0] - offsets, jnp.uint32(0))
                amounts = jnp.minimum(remaining, jnp.uint32(parent_batch))
                counts = jnp.pad(amounts, (0, 128 - slots))[None]
                bases = jnp.stack((offsets, jnp.zeros_like(offsets)), axis=1)
                chunks = jax.lax.dynamic_slice_in_dim(padded_parents, first_parent,
                    ring_parents, axis=0).reshape((slots, parent_batch, parents.shape[1]))
                return counts, bases, chunks

            def prepare_ring(index, group_scores):
                from .beam_ring_producer import prepare_stream2_ring_batches
                counts, bases, chunks = ring_inputs(index)
                return prepare_stream2_ring_batches(
                    chunks, generators, central, zobrist, counts, group_scores, bases,
                    parent_batch=parent_batch, move_count=move_count,
                    k1_table=k1_table, bucket_count=bucket_count,
                    suffix_words=suffix_words, suffix_count=suffix_count,
                    k2_scan=k2_scan, interpret=interpret)

            def admit_ring(current, group_scores, index, work_fn=None, work_value=None,
                           prebuilt_batches=None):
                counts, bases, chunks = ring_inputs(index)
                if reject_invalid_scores:
                    for slot in range(slots):
                        current = _mark_invalid_model_scores(current, group_scores[slot],
                            counts[0, slot:slot + 1], move_count)
                result = candidate_round(current, chunks, generators, central, zobrist,
                    counts, group_scores, bases, depth, beam, force, neutral,
                    k1_table=k1_table, bucket_count=bucket_count, suffix_words=suffix_words,
                    suffix_count=suffix_count, k2_scan=k2_scan,
                    work_fn=work_fn, work_value=work_value, prebuilt_batches=prebuilt_batches)
                return result[0], result[2] if work_fn is not None else None

            def is_active(current, index):
                active = index < live_rings if experimental_live_schedule else jnp.bool_(True)
                if stop_on_found or experimental_split_peer_s2_overlap:
                    # Ring errors have been agreed by the solved service and
                    # S3/S4 reservation/collector before returning. A refused
                    # ring may return its stale work payload, so no later ring
                    # may consume that payload even when collecting solutions.
                    active &= current.error[0, 0] == 0
                return active

            if score_batch_fn is None:
                def fixed_ring(current, index):
                    group_scores = jax.lax.dynamic_slice_in_dim(padded_scores, index * slots,
                                                                 slots, axis=0)
                    return jax.lax.cond(is_active(current, index),
                        lambda value: admit_ring(value, group_scores, index),
                        lambda value: (value, None), current)
                state = _run_ring_schedule(state, fixed_ring, num_rings=num_rings,
                    live_rings=live_rings if experimental_bounded_live_loop else None)
            elif experimental_prefetch_score_groups:
                state = _scan_prefetched_ring_scores(state, parents, generators, scores, parent_count,
                    parent_batch=parent_batch, inference_batch=inference_batch, slot_count=slots,
                    score_capacity=score_capacity, score_batch_fn=score_batch_fn,
                    is_active=is_active, admit_ring=admit_ring,
                    prefetch_in_transport=experimental_split_peer_score_overlap,
                    ready_ring_count=(experimental_s2_ready_rings
                                      if experimental_split_peer_s2_overlap else 1),
                    prepare_ring_fn=prepare_ring if experimental_split_peer_s2_overlap else None,
                    live_rings=live_rings if experimental_bounded_live_loop else None)
            else:
                cached_shape = (batches_per_group, 1, score_capacity)
                empty_cached = jnp.zeros(cached_shape, jnp.uint32)

                def model_ring(carry, index):
                    current, cached_index, cached_scores = carry

                    def process(value):
                        current, cached_index, cached_scores = value
                        ring_scores = jnp.zeros((slots, 1, score_capacity), jnp.uint32)

                        def score_slot(slot, slot_carry):
                            cached_index, cached_scores, ring_scores = slot_carry
                            batch = index * jnp.uint32(slots) + jnp.uint32(slot)
                            valid = batch < jnp.uint32(num_batches)
                            group = batch // jnp.uint32(batches_per_group)

                            def load_group(_):
                                start = group * jnp.uint32(inference_batch)
                                chunk = jax.lax.dynamic_slice_in_dim(
                                    score_parents, start, inference_batch, axis=0)

                                def score_live(_):
                                    result = score_batch_fn(chunk, generators, scores)
                                    if result.shape != cached_shape or result.dtype != jnp.uint32:
                                        raise ValueError('model score batch has invalid shape or dtype')
                                    return result

                                return jax.lax.cond((parent_count[0] > start)
                                    & (current.error[0, 0] == 0),
                                    score_live, lambda _: empty_cached, None)

                            cached_scores = jax.lax.cond(valid & (group != cached_index),
                                load_group, lambda _: cached_scores, None)
                            cached_index = jnp.where(valid, group, cached_index)
                            selected = jax.lax.dynamic_index_in_dim(cached_scores,
                                batch % jnp.uint32(batches_per_group), axis=0, keepdims=False)
                            selected = jnp.where(valid, selected, jnp.uint32(0))
                            ring_scores = jax.lax.dynamic_update_index_in_dim(
                                ring_scores, selected, slot, axis=0)
                            return cached_index, cached_scores, ring_scores

                        cached_index, cached_scores, ring_scores = jax.lax.fori_loop(
                            0, slots, score_slot, (cached_index, cached_scores, ring_scores))
                        current, _ = admit_ring(current, ring_scores, index)
                        return current, cached_index, cached_scores

                    result = jax.lax.cond(is_active(current, index), process, lambda value: value,
                                          (current, cached_index, cached_scores))
                    return result, None

                initial = (state, jnp.uint32(0xffffffff), empty_cached)
                state, _, _ = _run_ring_schedule(initial, model_ring, num_rings=num_rings,
                    live_rings=live_rings if experimental_bounded_live_loop else None)
        elif score_batch_fn is None:
            indices = jnp.arange(scores.shape[0], dtype=jnp.uint32)
            state, _ = jax.lax.scan(run_batch, state, (indices, scores))
        else:
            state = _scan_score_batches(state, parents, generators, scores,
                parent_batch=parent_batch, inference_batch=inference_batch,
                score_batch_fn=score_batch_fn, run_batch=run_batch,
                score_capacity=score_capacity, stop_on_found=stop_on_found,
                parent_count=parent_count, experimental_depth_stop=experimental_depth_stop)

        def drain_current(current):
            streams = current.streams
            pairs = _resident_pairs(streams, interpret=interpret)
            slots = (streams.threshold_a, streams.threshold_b, streams.threshold_active)
            epoch = streams.epoch
            for _ in range(2):
                pairs, epoch, drain_error, _ = drain(pairs, epoch, slots)
            a, b, controls = _bank_arrays(pairs, interpret=interpret)
            hist_a, hist_b, active = _pack_histograms(pairs, interpret=interpret)
            streams = StreamRoundState(a, b, controls, hist_a, hist_b, active, epoch, *slots)
            current = current._replace(streams=streams,
                error=jnp.maximum(current.error, drain_error),
                stop=jnp.maximum(current.stop, drain_error))
            return current

        def finish(current):
            current = drain_current(current)
            streams = current.streams
            a, b, controls = streams.a, streams.b, streams.controls
            slots = (streams.threshold_a, streams.threshold_b, streams.threshold_active)
            threshold = capture_service_threshold(slots, interpret=interpret)
            final, targets, keep, phase_counts, response_error, history_error, cutoff = final_depth(
                a, b, controls, threshold, beam, current.error, parents, generators, destination,
                parent_count=parent_count)
            return FixedScoreDepthAttempt(current, final, targets, keep, phase_counts,
                                          response_error, history_error, cutoff)

        if not stop_on_found:
            return finish(state)

        def partial(current):
            if experimental_depth_stop:
                current = drain_current(current)
            return FixedScoreDepthAttempt(current, destination,
                jnp.zeros((mesh.size,), jnp.uint32), jnp.zeros((2, 128), jnp.uint32),
                jnp.zeros((2, 128), jnp.uint32), jnp.zeros((1, 128), jnp.uint32),
                jnp.zeros((1, 128), jnp.uint32), jnp.zeros((1,), jnp.uint32))
        # A fatal error takes the normal checked-failure path. A nonfatal stop
        # returns no materialized frontier, after the configured stop boundary.
        found = (state.stop[0, 0] != 0) & (state.error[0, 0] == 0)
        return jax.lax.cond(found, partial, finish, state)

    return call
