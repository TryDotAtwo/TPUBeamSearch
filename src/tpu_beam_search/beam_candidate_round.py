"""Serialized S2/solved/S3/S4/S5 integration with supplied score keys.

Each batch contains at most 256 candidates and is transported in 128-lane
collective rounds. This is not final publication or a scratch-lifetime API.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_runner import StreamRoundState, make_stream_round_call
from .beam_stream2_batch import pallas_stream2_batch
from .beam_solved_service import make_solved_batch_service
from .tpu_layout import BEAM_MAX_BATCH_CANDIDATES


class CandidateRoundState(NamedTuple):
    streams: StreamRoundState
    solved: jax.Array
    solved_control: jax.Array
    error: jax.Array
    stop: jax.Array


def make_candidate_round_call(mesh, *, bins, period, clean_ready_threshold,
                              dirty_trigger, stop_on_found, stream3_batch_candidates=128,
                              recv_slot_capacity=None, interpret=False,
                              experimental_resident_collector=False,
                              experimental_depth_stop=False, experimental_scatter_histogram=False):
    """Uniform collective schedule, even when no new parents are admitted.

    A stop applies to the next batch: a batch already admitted finishes its
    candidate/solution accounting. A nonfatal first hit does not need S3,
    because its partial next frontier will not be published. Fatal errors gate
    S3 immediately.
    Same-score replay inputs are uint32 keys, not actual model inference.
    K1/K2 optional arguments use the existing validated table contracts.
    The experimental depth-stop mode keeps admitting work after a nonfatal hit;
    the enclosing depth must stop and select records only at its boundary.
    """
    if type(experimental_depth_stop) is not bool:
        raise ValueError('experimental_depth_stop must be bool')
    solved = make_solved_batch_service(mesh,local_rank=0 if mesh.size == 1 else None,
        stop_on_found=stop_on_found,interpret=interpret)
    streams = make_stream_round_call(mesh,bins=bins,period=period,
        clean_ready_threshold=clean_ready_threshold,dirty_trigger=dirty_trigger,
        stream3_batch_candidates=stream3_batch_candidates,
        recv_slot_capacity=recv_slot_capacity,interpret=interpret,
        experimental_resident_collector=experimental_resident_collector,
        experimental_scatter_histogram=experimental_scatter_histogram)

    def call(state,parents,generators,central,zobrist,parent_count,scores,
             parent_base,payload_base,depth,beam,force,neutral,*,
             k1_table=None,bucket_count=0,suffix_words=None,suffix_count=0,
             k2_scan='unrolled'):
        if parents.shape[0]*generators.shape[0] > BEAM_MAX_BATCH_CANDIDATES:
            raise ValueError('current integrated batch supports at most 256 candidates')
        if any(x.shape != (1,128) or x.dtype != jnp.uint32 for x in (state.error,state.stop)):
            raise ValueError('round error/stop must be uint32 [1,128]')
        shards = state.streams.controls.shape[0]
        def admission(c,e,s,n,out,prior):
            fatal = e[0,0] != 0
            for shard in range(shards):
                fatal |= c[shard,7,0] != 0
            blocked = fatal if experimental_depth_stop else fatal | (s[0,0] != 0)
            out[...] = jnp.where(blocked,jnp.uint32(0),n[...])
            prior[...] = jnp.where(jnp.arange(128)[None] == 0,
                                   fatal.astype(jnp.uint32),jnp.uint32(0))
        count,prior = pl.pallas_call(admission,
            out_shape=(jax.ShapeDtypeStruct((1,),jnp.uint32),
                       jax.ShapeDtypeStruct((1,128),jnp.uint32)),
            interpret=interpret,name='beam_candidate_round_admission')(
                state.streams.controls,state.error,state.stop,parent_count)
        batch = pallas_stream2_batch(parents,generators,central,zobrist,count,
            scores,parent_base,payload_base,k1_table=k1_table,bucket_count=bucket_count,
            suffix_words=suffix_words,suffix_count=suffix_count,k2_scan=k2_scan,interpret=interpret)
        arena,ctl,solved_error,solved_stop = solved(
            state.solved,state.solved_control,batch,depth,prior)
        def fatal_control(c,e,out):
            out[...] = c[...]
            for shard in range(shards):
                out[shard,7,:] = jnp.where(jnp.arange(128) == 0,
                    c[shard,7,:] | e[0,0],c[shard,7,:])
        controls = pl.pallas_call(fatal_control,
            out_shape=jax.ShapeDtypeStruct(state.streams.controls.shape,jnp.uint32),
            interpret=interpret,name='beam_candidate_round_common_fatal')(
                state.streams.controls,solved_error)
        def collect(_):
            stream = state.streams._replace(controls=controls)
            error = solved_error
            jobs = jnp.zeros((shards,2,128),jnp.uint32)
            # Each physical rank follows the same static number of epochs,
            # even if its local logical candidate count has already ended.
            for offset in range(0, batch.words.shape[1], 128):
                remaining = jnp.where(batch.count[0] > offset,
                    batch.count[0] - jnp.uint32(offset), jnp.uint32(0))
                admitted = jnp.where(error[0,0] == 0,
                    jnp.minimum(remaining, jnp.uint32(128)), jnp.uint32(0))
                stream, segment_error, jobs = streams(stream,
                    batch.words[:,offset:offset+128], batch.payload[:,offset:offset+128],
                    admitted[None],beam,force,neutral)
                error = jnp.maximum(error, segment_error)
            # jobs describes the last transport epoch; epoch counters and
            # resident controls retain all completed S4 work.
            return stream,error,jobs
        if stop_on_found and not experimental_depth_stop:
            # solved_stop and solved_error are agreed by every rank. Skip the
            # same S3 epoch everywhere only after a nonfatal first hit.
            found = (solved_stop[0,0] != 0) & (solved_error[0,0] == 0)
            stream,error,jobs = jax.lax.cond(found,
                lambda _: (state.streams, solved_error,
                           jnp.zeros((shards,2,128),jnp.uint32)), collect, None)
        else:
            stream,error,jobs = collect(None)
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
    return call
