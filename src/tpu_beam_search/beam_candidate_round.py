"""Serialized S2/solved/S3/S4/S5 integration with Stream1 score conversion.

The bounded ring scheduler and one-depth host publication driver live in
``beam_frontier_scheduler`` and ``beam_depth_driver``. This module remains the
rank-local candidate and stream operation set, not a repeated search loop or
model-loading interface. The driver extracts solved metadata only after a
terminal drain; puzzle-specific suffix decoding and replay remain caller work.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_runner import StreamRoundState, make_stream_round_call
from .beam_adjacency import GraphTransitions
from .beam_stream2_batch import pallas_stream2_batch
from .beam_stream2_sparse import pallas_sparse_hash_goal_window
from .beam_solved_service import make_solved_batch_service
from .beam_s5_request import make_s5_request_call
from .beam_score import pallas_score_keys
from .beam_candidate_ring import assemble_candidate_ring
from .beam_candidate_outer_ring import CandidateOuterRingPool
from .beam_frontier_ring import gather_frontier_ring


class CandidateRoundState(NamedTuple):
    streams: StreamRoundState
    solved: jax.Array
    solved_control: jax.Array
    error: jax.Array
    stop: jax.Array


def make_candidate_round_call(mesh, *, bins, period, clean_ready_threshold,
                              dirty_trigger, stop_on_found, candidate_capacity=128,
                              receive_capacity=None,
                              max_live_candidates=None,bank_capacity=None,
                              resident_reserve=0,shard_count=64,canonical_bank_tail=False,
                              compact_histograms=False,
                              score_scale=1024, score_max_q=300.0,
                              interpret=False, s3_peer_batch_size=None, ordinal_domain=None,
                              reduce_first=False):
    """Uniform collective schedule, even when no new parents are admitted.

    A stop applies to the next batch: a batch already admitted finishes its
    candidate/solution accounting. Fatal errors instead gate S3 immediately.
    Float score matrices from Stream1 are converted to the CUDA uint32 key
    contract here; uint32 replay keys remain accepted for exact same-score tests.
    K1/K2 optional arguments use the existing validated table contracts.
    """
    if (type(candidate_capacity) is not int or candidate_capacity < 128
            or candidate_capacity > 16384 or candidate_capacity & (candidate_capacity-1)):
        raise ValueError('candidate_capacity must be a power of two in [128,16384]')
    solved = make_solved_batch_service(mesh,local_rank=0 if mesh.size == 1 else None,
        stop_on_found=stop_on_found,interpret=interpret,reduce_first=reduce_first)
    streams = make_stream_round_call(mesh,bins=bins,period=period,
        clean_ready_threshold=clean_ready_threshold,dirty_trigger=dirty_trigger,
        candidate_capacity=candidate_capacity,receive_capacity=receive_capacity,
        max_live_candidates=max_live_candidates,bank_capacity=bank_capacity,
        resident_reserve=resident_reserve,shard_count=shard_count,
        canonical_bank_tail=canonical_bank_tail,
        compact_histograms=compact_histograms, s3_peer_batch_size=s3_peer_batch_size,
        ordinal_domain=ordinal_domain,
        interpret=interpret)

    fuse_admission = (hasattr(solved,'prepare') and hasattr(solved,'finish')
                      and hasattr(streams,'preflight_request'))
    agree_admission = make_s5_request_call(mesh,interpret=interpret,fields=2) if fuse_admission else None

    def admission(state,requested_count):
        if any(x.shape != (1,128) or x.dtype != jnp.uint32 for x in (state.error,state.stop)):
            raise ValueError('round error/stop must be uint32 [1,128]')
        shards = state.streams.controls.shape[0]
        def gate(c,e,s,n,out,prior,enabled):
            fatal = e[0,0] != 0
            for shard in range(shards):
                fatal |= c[shard,7,0] != 0
            take = ~fatal & (s[0,0] == 0)
            admitted = jnp.where(take,n[0],jnp.uint32(0))
            out[...] = jnp.broadcast_to(admitted, (1,))
            prior[...] = jnp.where(jnp.arange(128)[None] == 0,
                                   fatal.astype(jnp.uint32),jnp.uint32(0))
            enabled[...] = jnp.where(jnp.arange(128)[None] == 0,
                                     take.astype(jnp.uint32),jnp.uint32(0))
        count,prior,enabled = pl.pallas_call(gate,
            out_shape=(jax.ShapeDtypeStruct((1,),jnp.uint32),
                       jax.ShapeDtypeStruct((1,128),jnp.uint32),
                       jax.ShapeDtypeStruct((1,128),jnp.uint32)),
            interpret=interpret,name='beam_candidate_round_admission')(
                state.streams.controls,state.error,state.stop,requested_count)
        return count,prior,enabled

    def consume_admitted(state,batch,depth,beam,force,neutral,prior,enabled,
                         valid_mask=None):
        take = enabled[0,0] != 0
        shards = state.streams.controls.shape[0]
        batch = batch._replace(
            count=jnp.where(take,batch.count,jnp.zeros_like(batch.count)),
            error=jnp.where(take,batch.error,jnp.zeros_like(batch.error)),
            found=jnp.where(take,batch.found,jnp.zeros_like(batch.found)))
        if fuse_admission:
            arena,ctl,solved_request = solved.prepare(
                state.solved,state.solved_control,batch,depth,prior)
            # Adding a local fatal to capacity pressure reproduces the prior
            # scalar solved agreement followed by fatal controls on all ranks.
            # A new goal stop must not suppress this already-admitted ring.
            local_fatal = (solved_request == 2).astype(jnp.uint32)
            stream_request = streams.preflight_request(
                state.streams,beam,state.stop,force=force,additional_fatal=local_fatal)
            decisions = agree_admission(jnp.concatenate((solved_request,stream_request),axis=0))
            solved_error,solved_stop = solved.finish(decisions[:1])
            agreed_request = decisions[1:2]
        else:
            arena,ctl,solved_error,solved_stop = solved(
                state.solved,state.solved_control,batch,depth,prior)
            agreed_request = None
        def fatal_control(c,e,out):
            out[...] = c[...]
            for shard in range(shards):
                out[shard,7,:] = jnp.where(jnp.arange(128) == 0,
                    c[shard,7,:] | e[0,0],c[shard,7,:])
        controls = pl.pallas_call(fatal_control,
            out_shape=jax.ShapeDtypeStruct(state.streams.controls.shape,jnp.uint32),
            interpret=interpret,name='beam_candidate_round_common_fatal')(
                state.streams.controls,solved_error)
        stream_options = {} if agreed_request is None else {'agreed_request': agreed_request}
        stream,error,jobs = streams(state.streams._replace(controls=controls),
            batch.words,batch.payload,batch.count,beam,force,neutral,
            valid_mask=valid_mask,terminal_stop=state.stop,**stream_options)
        # Solved records are staged before S3 so a peer can publish a common
        # late transport/collection error. Commit this batch's hits only after
        # the whole stream round returns without fatal; retain earlier hits.
        failed_ring=(error[0,0]!=0)|(solved_error[0,0]!=0)
        arena=jnp.where(failed_ring,state.solved,arena)
        ctl=jnp.where(failed_ring,state.solved_control,ctl)
        def sticky(e,se,s,ss,err,stop):
            failed = (e[0,0] != 0) | (se[0,0] != 0)
            lanes = jnp.arange(128)[None] == 0
            err[...] = jnp.where(lanes,failed.astype(jnp.uint32),jnp.uint32(0))
            stop[...] = jnp.where(lanes,(failed | (s[0,0] != 0) | (ss[0,0] != 0)).astype(jnp.uint32),jnp.uint32(0))
        error,stop = pl.pallas_call(sticky,
            out_shape=(jax.ShapeDtypeStruct((1,128),jnp.uint32),)*2,
            interpret=interpret,name='beam_candidate_round_sticky_decision')(
                error,solved_error,state.stop,solved_stop)
        return CandidateRoundState(stream,arena,ctl,error,stop),jobs

    def produce_slot(parents,generators,central,zobrist,parent_count,scores,
                     parent_base,payload_base,*,k1_table=None,bucket_count=0,
                     suffix_words=None,suffix_count=0,emit_payload=True,sparse_hash_goal=None):
        if parents.shape[0]*generators.shape[0] > candidate_capacity:
            raise ValueError('S2 candidate batch exceeds candidate_capacity')
        score_error = None
        if jnp.issubdtype(scores.dtype, jnp.floating):
            if scores.shape != (parents.shape[0],generators.shape[0]):
                raise ValueError('float scores must match parent and move capacities')
            scores,score_error = pallas_score_keys(scores,parent_count,
                score_scale=score_scale,score_max_q=score_max_q,
                score_bins=bins,interpret=interpret)
        batch = pallas_stream2_batch(parents,generators,central,zobrist,parent_count,
            scores,parent_base,payload_base,k1_table=k1_table,bucket_count=bucket_count,
            suffix_words=suffix_words,suffix_count=suffix_count,
            score_bins=bins,emit_payload=emit_payload,interpret=interpret,
            sparse_hash_goal=sparse_hash_goal)
        if score_error is not None:
            error_count = batch.error[0,0] + score_error[0,0]
            first_error = jnp.minimum(batch.error[1,0],score_error[1,0])
            lanes = jnp.arange(128,dtype=jnp.uint32)
            combined_error = jnp.stack((
                jnp.where(lanes == 0,error_count,jnp.uint32(0)),
                jnp.where(lanes == 0,first_error,jnp.uint32(0))))
            score_failed = score_error[0,0] != 0
            batch = batch._replace(
                count=jnp.where(score_failed,jnp.zeros_like(batch.count),batch.count),
                error=combined_error,
                found=jnp.where(score_failed,jnp.zeros_like(batch.found),batch.found))
        source_capacity = batch.words.shape[1]
        if source_capacity > candidate_capacity:
            raise ValueError('S2 slot exceeds candidate_capacity')
        return batch

    def produce(parents,generators,central,zobrist,parent_count,scores,
                parent_base,payload_base,*,k1_table=None,bucket_count=0,
                suffix_words=None,suffix_count=0):
        batch = produce_slot(parents,generators,central,zobrist,parent_count,
            scores,parent_base,payload_base,k1_table=k1_table,
            bucket_count=bucket_count,suffix_words=suffix_words,
            suffix_count=suffix_count)
        source_capacity = batch.words.shape[1]
        padding = candidate_capacity-source_capacity
        if padding:
            words = jnp.pad(batch.words,((0,0),(0,padding)))
            words = words.at[6,source_capacity:].set(jnp.uint32(0xffffffff))
            batch = batch._replace(
                words=words,
                payload=jnp.pad(batch.payload,((0,0),(0,padding))),
                found=jnp.pad(batch.found,((0,0),(0,padding))),
                solution_hashes=jnp.pad(batch.solution_hashes,((0,0),(0,padding))),
                suffix_ids=jnp.pad(batch.suffix_ids,((0,0),(0,padding))))
        return batch

    def produce_ring(parent_slots,generators,central,zobrist,parent_counts,
                     score_slots,parent_bases,payload_ring_base,*,
                     k1_table=None,bucket_count=0,suffix_words=None,
                     suffix_count=0,emit_payload=True,sparse_hash_goals=None):
        """Run S2 independently for each donor slot, then build one S3 ring.

        ``payload_ring_base`` is the first candidate ID of the outer ring;
        each fixed slot adds ``slot_index * B_MICRO * MOVE_COUNT`` on device.
        Checked windows may omit the IDs while retaining the overflow checks.
        Stream1 scores remain in their rank-local slot until score conversion.
        """
        slots = parent_slots.shape[0] if parent_slots.ndim == 3 else 0
        if (not 1 <= slots <= 128
                or score_slots.shape != (slots,parent_slots.shape[1],generators.shape[0])
                or parent_counts.shape != (slots,1)
                or parent_bases.shape != (slots,2)
                or payload_ring_base.shape != (1,)
                or any(x.dtype != jnp.uint32 for x in
                       (parent_counts,parent_bases,payload_ring_base))):
            raise ValueError('invalid per-slot S1/S2 ring inputs')
        slot_capacity = parent_slots.shape[1]*generators.shape[0]
        if slot_capacity > candidate_capacity:
            raise ValueError('one S2 slot exceeds candidate_capacity')
        parent_controls = jnp.zeros((slots,128),jnp.uint32)
        parent_controls = parent_controls.at[:,0].set(parent_counts[:,0])
        batches = []
        for slot in range(slots):
            offset = jnp.uint32(slot*slot_capacity)
            slot_payload_base = jnp.asarray(
                [payload_ring_base[0]+offset],jnp.uint32)
            payload_overflow = slot_payload_base[0] < payload_ring_base[0]
            hash_goal = (None if sparse_hash_goals is None
                         else tuple(value[slot] for value in sparse_hash_goals))
            batch = produce_slot(
                parent_slots[slot],generators,central,zobrist,
                parent_counts[slot],score_slots[slot],parent_bases[slot],
                slot_payload_base,k1_table=k1_table,bucket_count=bucket_count,
                suffix_words=suffix_words,suffix_count=suffix_count,
                emit_payload=emit_payload,sparse_hash_goal=hash_goal)
            error_count = batch.error[0,0]+payload_overflow.astype(jnp.uint32)
            first_error = jnp.minimum(
                batch.error[1,0],
                jnp.where(payload_overflow,jnp.uint32(slot),
                          jnp.uint32(0xffffffff)))
            lanes = jnp.arange(128,dtype=jnp.uint32)
            batch = batch._replace(
                count=jnp.where(payload_overflow,
                                jnp.zeros_like(batch.count),batch.count),
                error=jnp.stack((
                    jnp.where(lanes == 0,error_count,jnp.uint32(0)),
                    jnp.where(lanes == 0,first_error,jnp.uint32(0)))),
                found=jnp.where(payload_overflow,
                                jnp.zeros_like(batch.found),batch.found))
            batches.append(batch)
        ring = assemble_candidate_ring(
            tuple(batches),parent_controls,
            slot_candidate_capacity=slot_capacity,
            move_count=generators.shape[0],
            candidate_capacity=candidate_capacity,
            interpret=interpret)
        if isinstance(generators, GraphTransitions):
            # Leave every physical ordinal in place. A missing edge
            # removes just its own lane, also on the last partial ring.
            edge = (score_slots != 0).reshape(1, -1)
            edge = jnp.pad(edge, ((0, 0), (0, candidate_capacity - edge.size)))
            mask = jnp.where(edge & (ring.error[0, 0] == 0), ring.valid_mask, 0)
            live = jnp.zeros_like(ring.live_count).at[0, 0].set(mask.sum(dtype=jnp.uint32))
            ring = ring._replace(valid_mask=mask, live_count=live)
        return ring

    def produce_scored_ring(parent_slots,score_one_slot,weights,generators,
                            central,zobrist,parent_counts,parent_bases,
                            payload_ring_base,*,k1_table=None,bucket_count=0,
                            suffix_words=None,suffix_count=0):
        """Run the caller's Stream1 scorer per slot, then S2, before one S3.

        ``score_one_slot(states, weights)`` must return device-resident
        ``[parent_capacity, MOVE_COUNT]`` scores. Use the existing compiled
        Stream1 inference as this callback; candidate and score arrays stay in
        JAX, and score-key conversion remains in ``produce_slot``.
        """
        slots = parent_slots.shape[0] if parent_slots.ndim == 3 else 0
        if not 1 <= slots <= 128 or not callable(score_one_slot):
            raise ValueError('invalid scored-ring slot count or Stream1 scorer')
        expected = (parent_slots.shape[1],generators.shape[0])
        if parent_slots.shape[1]*generators.shape[0] > candidate_capacity:
            raise ValueError('one S1/S2 slot exceeds candidate_capacity')
        score_slots = []
        for slot in range(slots):
            values = score_one_slot(parent_slots[slot],weights)
            if (not hasattr(values,'shape') or values.shape != expected
                    or not hasattr(values,'dtype')
                    or not (jnp.issubdtype(values.dtype,jnp.floating)
                            or values.dtype == jnp.uint32)):
                raise ValueError('Stream1 scorer must return floating or uint32 [parents,moves]')
            score_slots.append(values)
        return produce_ring(
            parent_slots,generators,central,zobrist,parent_counts,
            jnp.stack(tuple(score_slots),axis=0),parent_bases,payload_ring_base,
            k1_table=k1_table,bucket_count=bucket_count,
            suffix_words=suffix_words,suffix_count=suffix_count)

    def produce_frontier_ring(frontier,frontier_count,ring_index,score_one_slot,
                              weights,generators,central,zobrist,*,
                              parents_per_slot,slot_count,k1_table=None,
                              bucket_count=0,suffix_words=None,suffix_count=0,
                              ring_relative_payload=False):
        """Gather one rank-local frontier slice and produce its completed ring."""
        inputs = gather_frontier_ring(
            frontier,frontier_count,ring_index,
            parents_per_slot=parents_per_slot,slot_count=slot_count,
            move_count=generators.shape[0],ring_relative_payload=ring_relative_payload)
        ring = produce_scored_ring(
            inputs.parent_slots,score_one_slot,weights,generators,central,zobrist,
            inputs.parent_counts[:,:1],inputs.parent_bases,
            inputs.payload_ring_base,k1_table=k1_table,bucket_count=bucket_count,
            suffix_words=suffix_words,suffix_count=suffix_count)

        # A bad frontier count/epoch must prevent this ring from writing even
        # though the safe gather used ring zero to keep its array indices valid.
        batch = ring.batch
        extra_count = inputs.error[0,0]
        old_count = batch.error[0,0]
        total_error = jnp.where(
            old_count > jnp.uint32(0xffffffff)-extra_count,
            jnp.uint32(0xffffffff),old_count+extra_count)
        first_error = jnp.minimum(
            batch.error[1,0],
            jnp.where(extra_count != 0,inputs.error[1,0],jnp.uint32(0xffffffff)))
        lanes = jnp.arange(128,dtype=jnp.uint32)
        merged_error = jnp.stack((
            jnp.where(lanes == 0,total_error,jnp.uint32(0)),
            jnp.where(lanes == 0,first_error,jnp.uint32(0))))
        batch = batch._replace(
            count=jnp.where(extra_count != 0,jnp.zeros_like(batch.count),batch.count),
            error=merged_error,
            found=jnp.where(extra_count != 0,jnp.zeros_like(batch.found),batch.found))
        return ring._replace(batch=batch,error=merged_error),inputs

    def consume(state,batch,depth,beam,force,neutral,valid_mask=None,
                validity_error=None):
        if (batch.words.shape != (8,candidate_capacity)
                or (batch.payload is not None and batch.payload.shape != (1,candidate_capacity))):
            raise ValueError('candidate batch does not match candidate_capacity')
        if valid_mask is not None and (valid_mask.shape != (1,candidate_capacity)
                                       or valid_mask.dtype != jnp.uint32):
            raise ValueError('valid_mask does not match candidate_capacity')
        if validity_error is not None:
            if validity_error.shape != (2,128) or validity_error.dtype != jnp.uint32:
                raise ValueError('validity_error must be uint32 [2,128]')
            failed = validity_error[0,0] != 0
            error_count = batch.error[0,0] + validity_error[0,0]
            first_error = jnp.minimum(batch.error[1,0],validity_error[1,0])
            lanes = jnp.arange(128,dtype=jnp.uint32)
            combined_error = jnp.stack((
                jnp.where(lanes == 0,error_count,jnp.uint32(0)),
                jnp.where(lanes == 0,first_error,jnp.uint32(0))))
            batch = batch._replace(
                count=jnp.where(failed,jnp.zeros_like(batch.count),batch.count),
                error=combined_error,
                found=jnp.where(failed,jnp.zeros_like(batch.found),batch.found))
        _,prior,enabled = admission(state,batch.count)
        return consume_admitted(
            state,batch,depth,beam,force,neutral,prior,enabled,valid_mask)

    def call(state,parents,generators,central,zobrist,parent_count,scores,
             parent_base,payload_base,depth,beam,force,neutral,*,
             k1_table=None,bucket_count=0,suffix_words=None,suffix_count=0):
        count,prior,enabled = admission(state,parent_count)
        batch = produce(parents,generators,central,zobrist,count,scores,
            parent_base,payload_base,k1_table=k1_table,bucket_count=bucket_count,
            suffix_words=suffix_words,suffix_count=suffix_count)
        return consume_admitted(
            state,batch,depth,beam,force,neutral,prior,enabled)

    def consume_ring(state,ring,depth,beam,force,neutral):
        if (ring.batch.words.shape != (8,candidate_capacity)
                or ring.batch.count.shape != (1,)
                or ring.batch.error.shape != (2,128)
                or ring.valid_mask.shape != (1,candidate_capacity)
                or ring.valid_mask.dtype != jnp.uint32
                or ring.error.shape != (2,128)):
            raise ValueError('candidate ring does not match candidate_capacity')
        return consume(state,ring.batch,depth,beam,force,neutral,
                       valid_mask=ring.valid_mask)

    def consume_outer_ring(pool,state,epoch,depth,beam,force,neutral):
        """Submit the owned completed ring and retain it through completion."""
        try:
            ring = pool.begin_stream3(epoch=epoch)
        except BaseException as failure:
            try:
                pool.abort_ready(epoch=epoch)
            except BaseException as cleanup_failure:
                raise cleanup_failure from failure
            raise
        try:
            completion = consume_ring(state,ring,depth,beam,force,neutral)
        except BaseException as failure:
            try:
                pool.abort_stream3(epoch=epoch)
            except BaseException as cleanup_failure:
                raise cleanup_failure from failure
            raise
        try:
            updated,jobs = completion
            pool.release_after_consumer(epoch=epoch,completion=completion)
        except BaseException as failure:
            try:
                pool.abort_stream3(epoch=epoch,completion=completion)
            except BaseException as cleanup_failure:
                raise cleanup_failure from failure
            raise
        return updated,jobs

    def run_frontier_depth(pool,state,frontier,frontier_counts,local_rank,
                           score_one_slot,weights,generators,central,zobrist,
                           *,parents_per_slot,slot_count,depth,beam,force,neutral,
                           k1_table=None,bucket_count=0,suffix_words=None,
                           suffix_count=0):
        """Queue a single-rank depth locally; multi-rank callers use the sharded scheduler.

        ``frontier_counts`` is the host-published rank-count tuple, not a
        readback from candidate arrays. Every rank derives the same ring count
        from its maximum. Local parent contents and per-slot live prefixes stay
        on device. Producer work for a later ring is independent of the prior
        S3 state; the consumer's device gate drops it if stop/fatal was raised.
        Before reusing an outer-ring slot, this method waits on its consumer
        completion arrays. It waits all remaining consumers before returning so
        the exact final-threshold flush can safely begin.
        """
        if mesh.size != 1:
            raise ValueError(
                'multi-rank host orchestration requires the sharded frontier scheduler')
        if (not isinstance(frontier_counts,(tuple,list))
                or len(frontier_counts) != mesh.size
                or type(local_rank) is not int
                or not 0 <= local_rank < mesh.size):
            raise ValueError('frontier_counts must cover every rank and local_rank must be valid')
        if (frontier.ndim != 2 or frontier.shape[0] <= 0
                or frontier.dtype != jnp.uint8
                or any(type(count) is not int or not 0 <= count <= frontier.shape[0]
                       for count in frontier_counts)):
            raise ValueError('published frontier counts must fit the local padded frontier')
        if (type(parents_per_slot) is not int or parents_per_slot <= 0
                or type(slot_count) is not int or not 1 <= slot_count <= 128
                or generators.ndim != 2 or not 1 <= generators.shape[0] <= 256):
            raise ValueError('invalid static outer-ring geometry')
        if not isinstance(pool,CandidateOuterRingPool):
            raise TypeError('pool must be a CandidateOuterRingPool')
        move_count=generators.shape[0]
        slot_candidate_capacity=parents_per_slot*move_count
        parents_per_ring=parents_per_slot*slot_count
        ring_capacity=slot_candidate_capacity*slot_count
        if (ring_capacity > candidate_capacity
                or pool.candidate_capacity != candidate_capacity):
            raise ValueError('outer-ring slot geometry must fit candidate_capacity')
        ring_epochs=(max(frontier_counts)+parents_per_ring-1)//parents_per_ring
        local_count=jnp.asarray([frontier_counts[local_rank]],jnp.uint32)
        job_batches=[]
        for ring_index in range(ring_epochs):
            epoch=pool.next_epoch
            pool.wait_until_reusable(epoch=epoch)
            pool.begin_production(epoch=epoch)
            ring=None
            try:
                ring,_=call.produce_frontier_ring(
                    frontier,local_count,jnp.asarray([ring_index],jnp.uint32),
                    score_one_slot,weights,generators,central,zobrist,
                    parents_per_slot=parents_per_slot,slot_count=slot_count,
                    k1_table=k1_table,bucket_count=bucket_count,
                    suffix_words=suffix_words,suffix_count=suffix_count)
                pool.publish_ready(epoch=epoch,ring=ring)
            except BaseException as failure:
                try:
                    pool.abort_production(epoch=epoch,completion=ring)
                except BaseException as cleanup_failure:
                    raise cleanup_failure from failure
                raise
            state,jobs=call.consume_outer_ring(
                pool,state,epoch,depth,beam,force,neutral)
            job_batches.append(jobs)
        pool.wait_for_consumers()
        return state,tuple(job_batches)

    # S1/S2 production may advance into another free outer ring while an earlier
    # S3 result remains pending. The ordinary call path keeps its original
    # state-dependent admission gate.
    call.produce = produce
    call.produce_slot = produce_slot
    call.produce_ring = produce_ring
    call.sparse_hash_goal_window = lambda parents, plan, counts: pallas_sparse_hash_goal_window(
        parents, plan, counts, interpret=interpret)
    call.produce_scored_ring = produce_scored_ring
    call.produce_frontier_ring = produce_frontier_ring
    call.consume = consume
    call.consume_ring = consume_ring
    call.consume_outer_ring = consume_outer_ring
    call.run_frontier_depth = run_frontier_depth
    call.candidate_capacity = candidate_capacity
    call.reduce_first = reduce_first
    call.stream_round_call = streams
    call.make_outer_ring_pool = lambda ring_count: CandidateOuterRingPool(
        ring_count=ring_count,candidate_capacity=candidate_capacity)
    return call
