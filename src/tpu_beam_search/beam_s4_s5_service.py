"""Serialized all-pair S4 service followed by a coordinated S5 epoch.

Every rank calls the same service rounds, including empty and fatal ranks.
This is an integration baseline, not the complete depth or resident scheduler.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_s4_service import pallas_service_s4_pair
from .beam_s5_epoch import make_s5_epoch_call
from .beam_s5_request import make_s5_request_call


def _fatal(controls, *, interpret):
    def kernel(*refs):
        bad = jnp.uint32(0)
        for control in refs[:-1]:
            bad |= (control[7,0] != 0).astype(jnp.uint32)
        refs[-1][...] = jnp.where(jnp.arange(128)[None] == 0,bad,jnp.uint32(0))
    return pl.pallas_call(kernel,out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
                          interpret=interpret,name='beam_s4_rank_fatal')(*controls)


def _with_fatal(control, error, *, interpret):
    def kernel(c,e,out):
        flag = ((c[7,0] != 0)|(e[0,0] != 0)).astype(jnp.uint32)
        at_flag = (jnp.arange(8)[:,None] == 7)&(jnp.arange(128)[None] == 0)
        out[...] = jnp.where(at_flag,flag,c[...])
    return pl.pallas_call(kernel,out_shape=jax.ShapeDtypeStruct((8,128),jnp.uint32),
                          interpret=interpret,name='beam_s4_propagate_fatal')(control,error)


def _pack_histogram_rows(pairs, *, interpret):
    physical = 2*len(pairs)
    width = pairs[0][3][0].shape[1]
    ha = tuple(h for pair in pairs for h in pair[3])
    hb = tuple(h for pair in pairs for h in pair[4])
    def pack(*refs):
        for index in range(physical):
            refs[-2][index:index+1,:] = refs[index][...]
            refs[-1][index:index+1,:] = refs[physical+index][...]
    source = pl.BlockSpec((1,128),lambda tile:(0,tile))
    dest = pl.BlockSpec((physical,128),lambda tile:(0,tile))
    return pl.pallas_call(pack,
        out_shape=(jax.ShapeDtypeStruct((physical,width),jnp.uint32),)*2,
        in_specs=(source,)*(2*physical),out_specs=(dest,dest),grid=(width//128,),
        interpret=interpret,name='beam_s4_committed_histogram_rows')(*ha,*hb)


def _pack_histogram_versions(pairs, *, interpret):
    def versions(*refs):
        lanes = jnp.arange(128)[None]
        result = jnp.zeros((1,128),jnp.uint32)
        for index,ref in enumerate(refs[:-1]):
            result |= jnp.where(lanes == 2*index,ref[0,0],jnp.uint32(0))
            result |= jnp.where(lanes == 2*index+1,ref[0,1],jnp.uint32(0))
        refs[-1][...] = result
    return pl.pallas_call(versions,out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
        interpret=interpret,name='beam_s4_committed_histogram_versions')(*(p[5] for p in pairs))


def _pack_histograms(pairs, *, interpret):
    return (*_pack_histogram_rows(pairs, interpret=interpret),
            _pack_histogram_versions(pairs, interpret=interpret))


def _pack_ring_histograms(pairs, old_a, old_b, old_epoch, new_epoch, *, interpret):
    """Reuse rows when the serialized round committed no S4 work.

    Every committed S4 job increments the job counter. An S5 publication may
    reset that counter, but also increments the update counter. Admission
    prevents either counter from wrapping. Checking both counters is necessary:
    pressure can change rows while toggling each version twice back to its old
    value. Inactive version lanes still receive the original zero normalization.
    """
    changed = ((old_epoch[0, 0] != new_epoch[0, 0])
               | (old_epoch[1, 0] != new_epoch[1, 0]))
    rows = jax.lax.cond(changed,
        lambda _: _pack_histogram_rows(pairs, interpret=interpret),
        lambda _: (old_a, old_b), None)
    return (*rows, _pack_histogram_versions(pairs, interpret=interpret))


def capture_service_threshold(slots, *, interpret):
    def capture(a,b,index,out):
        selected = jnp.where((index[0,0] & jnp.uint32(1)) == 0,a[...],b[...])
        out[...] = jnp.where(selected[1,:1] != 0,selected[0,:1],jnp.uint32(0xffffffff))
    return pl.pallas_call(capture,out_shape=jax.ShapeDtypeStruct((1,),jnp.uint32),
        interpret=interpret,name='beam_s4_capture_service_threshold')(*slots)


def make_s4_service_call(mesh, *, bins,clean_ready_threshold,dirty_trigger,
                         force_dirty=False,force_clean=False,receive_reserve=0,interpret=False,
                         experimental_scatter_histogram=False):
    """One ordinary local S4 job per pair at most, followed by fatal agreement."""
    agree = make_s5_request_call(mesh,interpret=interpret)
    def call(pairs,epoch,slots):
        pairs = tuple(pairs)
        if not 1 <= len(pairs) <= 64:
            raise ValueError('one to 64 logical S4 pairs required')
        threshold = capture_service_threshold(slots,interpret=interpret)
        local_error = _fatal(tuple(p[2] for p in pairs),interpret=interpret)
        updated,jobs = [],[]
        for pair in pairs:
            a,b,control,ha,hb,active = pair
            control = _with_fatal(control,local_error,interpret=interpret)
            result = pallas_service_s4_pair(a,b,control,ha,hb,active,epoch,threshold,
                bins=bins,clean_ready_threshold=clean_ready_threshold,
                dirty_trigger=dirty_trigger,force_dirty=force_dirty,
                force_clean=force_clean,receive_reserve=receive_reserve,interpret=interpret,
                experimental_scatter_histogram=experimental_scatter_histogram)
            updated.append(result[:6])
            epoch = result[6]
            jobs.append(result[7])
            local_error = _fatal((result[2],),interpret=interpret)
        common_error = agree(local_error)
        final_pairs = tuple((p[0],p[1],_with_fatal(p[2],common_error,interpret=interpret),
                             p[3],p[4],p[5]) for p in updated)
        return final_pairs,epoch,common_error,tuple(jobs)
    return call


def make_s4_s5_service_call(mesh, *, bins,period,clean_ready_threshold,
                            dirty_trigger,force_dirty=False,force_clean=False,
                            interpret=False,explicit_hbm_output=False,experimental_scatter_histogram=False):
    """Serialized local S4 and histogram-only periodic S5 (standalone/single rank)."""
    s4 = make_s4_service_call(mesh,bins=bins,clean_ready_threshold=clean_ready_threshold,
        dirty_trigger=dirty_trigger,force_dirty=force_dirty,force_clean=force_clean,interpret=interpret,
        experimental_scatter_histogram=experimental_scatter_histogram)
    s5 = make_s5_epoch_call(mesh,bins=bins,period=period,interpret=interpret,
                            explicit_hbm_output=explicit_hbm_output)
    def call(pairs,epoch,slots,beam,force):
        pairs,epoch,common_error,jobs = s4(pairs,epoch,slots)
        # All ranks see the same decision; never branch here on a local job.
        def publish(_):
            hist_a,hist_b,active = _pack_histograms(pairs,interpret=interpret)
            next_a,next_b,next_active,next_epoch = s5(
                hist_a,hist_b,active,*slots,beam,epoch,force)
            return (next_a,next_b,next_active),next_epoch
        next_slots,next_epoch = jax.lax.cond(common_error[0,0] == 0,publish,
                                             lambda _:(slots,epoch),None)
        return pairs,next_epoch,next_slots,common_error,jobs
    return call
