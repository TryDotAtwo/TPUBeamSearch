"""Serialized metadata-stream round for the future full beam depth caller.

Runs real S3/collector/(multi-rank RDMA)/S4/S5, but not S1/S2, final selection,
frontier/history publication, solved handling or scratch phase transitions.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_remote_exchange import make_stream3_collect_call
from .beam_s4_s5_service import (
    _fatal, _pack_histograms, _with_fatal, capture_service_threshold,
    make_s4_service_call, make_s4_s5_service_call,
)
from .beam_round_reservation import make_round_reservation_call
from .beam_s5_request import make_s5_request_call


class StreamRoundState(NamedTuple):
    """A/B [S,8,C], controls [S,8,128], histograms [2*S,H], uint32.

    Hist-active and threshold-active are [1,128]; epoch is [4,128]; threshold
    slots are [2,128]. This metadata state is not the public frontier/history.
    """
    a: jax.Array
    b: jax.Array
    controls: jax.Array
    hist_a: jax.Array
    hist_b: jax.Array
    hist_active: jax.Array
    epoch: jax.Array
    threshold_a: jax.Array
    threshold_b: jax.Array
    threshold_active: jax.Array


def _stack_tiles(arrays, *, interpret):
    """Bounded tile copy into an array; not a claim of zero-copy state views."""
    planes,width = arrays[0].shape
    def kernel(*refs):
        for index,ref in enumerate(refs[:-1]):
            refs[-1][index,:,:] = ref[...]
    return pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((len(arrays),planes,width),jnp.uint32),
        in_specs=(pl.BlockSpec((planes,128),lambda tile:(0,tile)),)*len(arrays),
        out_specs=pl.BlockSpec((len(arrays),planes,128),lambda tile:(0,0,tile)),
        grid=(width//128,),interpret=interpret,name='beam_stream_round_stack')(*arrays)


def _resident_pairs(state, *, interpret):
    pairs = []
    for shard in range(state.a.shape[0]):
        start = 2 * shard
        def versions(ref, out):
            lanes = jnp.arange(128)[None]
            out[...] = jnp.where(lanes == 0, ref[0, start],
                                 jnp.where(lanes == 1, ref[0, start + 1], jnp.uint32(0)))
        active = pl.pallas_call(versions, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
            interpret=interpret, name='beam_stream_round_histogram_version')(state.hist_active)
        def physical(hist):
            return hist[start:start+1], hist[start+1:start+2]
        pairs.append((state.a[shard], state.b[shard], state.controls[shard],
                      physical(state.hist_a), physical(state.hist_b), active))
    return tuple(pairs)


def _bank_arrays(pairs, *, interpret):
    return tuple(_stack_tiles(tuple(p[i] for p in pairs), interpret=interpret) for i in (0, 1, 2))


def _collected_pairs(pairs, a, b, controls):
    return tuple((a[i], b[i], controls[i], *p[3:]) for i, p in enumerate(pairs))


def make_stream_round_call(mesh, *, bins,period,clean_ready_threshold,dirty_trigger,
                           force_dirty=False,force_clean=False,stream3_batch_candidates=128,
                           recv_slot_capacity=None,interpret=False,
                           experimental_resident_collector=False,experimental_scatter_histogram=False):
    """Serialized S3 round. Every rank participates, including an empty sender.

    B is the configured maximum local batch (the wire has 128 lanes). The
    native default incoming slot is R=2*B. Multi-rank admission reserves B+R
    in one idle physical bank of every logical shard. A pressure update runs
    before the admitted round captures its cutoff. Ordinary S4 jobs count
    toward the next round. A single rank uses its local S4/periodic S5 path.
    """
    batch = stream3_batch_candidates
    if type(batch) is not int or not 1 <= batch <= 128:
        raise ValueError('stream3_batch_candidates must be in [1,128]')
    receive = 2 * batch if recv_slot_capacity is None else recv_slot_capacity
    if type(receive) is not int or not batch <= receive <= 0xffffffff:
        raise ValueError('recv_slot_capacity must fit uint32 and cover the local batch')
    collect = make_stream3_collect_call(mesh,interpret=interpret,recv_slot_capacity=receive,
                                        experimental_resident_collector=experimental_resident_collector)
    options = dict(bins=bins,clean_ready_threshold=clean_ready_threshold,dirty_trigger=dirty_trigger,
                   force_dirty=force_dirty,force_clean=force_clean,interpret=interpret,
                   experimental_scatter_histogram=experimental_scatter_histogram)
    if mesh.size == 1:
        service = make_s4_s5_service_call(mesh,period=period,**options)
    else:
        reserve = make_round_reservation_call(mesh,bins=bins,period=period,batch=batch,
                                              receive=receive,interpret=interpret,
                                              experimental_scatter_histogram=experimental_scatter_histogram)
        service_s4 = make_s4_service_call(mesh,receive_reserve=receive,**options)
        agree = make_s5_request_call(mesh,interpret=interpret)

    def call(state,words,payload,count,beam,force,neutral):
        shards = state.a.shape[0]
        width = ((bins+127)//128)*128
        if (not 1 <= shards <= 64 or state.a.ndim != 3 or state.a.shape[1] != 8
                or state.b.shape != state.a.shape or state.controls.shape != (shards,8,128)
                or state.hist_a.shape != (2*shards,width) or state.hist_b.shape != state.hist_a.shape
                or state.hist_active.shape != (1,128) or count.shape != (1,) or count.dtype != jnp.uint32):
            raise ValueError('invalid stream round storage geometry')
        pairs = _resident_pairs(state, interpret=interpret)
        slots = (state.threshold_a,state.threshold_b,state.threshold_active)
        if mesh.size == 1:
            threshold = capture_service_threshold(slots, interpret=interpret)
            prior = _fatal(tuple(p[2] for p in pairs), interpret=interpret)
            invalid = (count[0] > batch).astype(jnp.uint32)
            prior = prior.at[0,0].max(invalid)
            admitted = jnp.where(prior[0,0] != 0,jnp.uint32(0),count)
            controls = _stack_tiles(tuple(_with_fatal(p[2],prior,interpret=interpret)
                                          for p in pairs),interpret=interpret)
            a,b,controls,_ = collect(state.a,state.b,controls,words,payload,admitted,threshold,neutral)
            pairs,epoch,slots,error,jobs = service(_collected_pairs(pairs,a,b,controls),
                                                  state.epoch,slots,beam,force)
        else:
            pairs,epoch,slots,denied = reserve(pairs,state.epoch,slots,beam,force,count)
            def reject(error):
                failed = tuple((p[0],p[1],_with_fatal(p[2],error,interpret=interpret),*p[3:])
                               for p in pairs)
                jobs = (jnp.zeros((2,128),jnp.uint32),) * shards
                return failed,epoch,error,jobs

            def advance(_):
                threshold = capture_service_threshold(slots,interpret=interpret)
                a,b,controls,local_error = collect(*_bank_arrays(pairs,interpret=interpret),
                    words,payload,count,threshold,neutral)
                common_error = agree(local_error)
                # Collector outputs are provisional until all peers accept the exchange.
                return jax.lax.cond(common_error[0,0] != 0,lambda _:reject(common_error),
                    lambda _:service_s4(_collected_pairs(pairs,a,b,controls),epoch,slots),None)

            pairs,epoch,error,jobs = jax.lax.cond(denied[0,0] != 0,lambda _:reject(denied),advance,None)
        hist_a,hist_b,active = _pack_histograms(pairs,interpret=interpret)
        next_state = StreamRoundState(*_bank_arrays(pairs,interpret=interpret),
            hist_a,hist_b,active,epoch,*slots)
        return next_state,error,_stack_tiles(jobs,interpret=interpret)
    return call
