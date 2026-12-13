"""Serialized S5 composition; physical distributed epoch acceptance pending."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_s5_request import make_s5_request_call
from .beam_s5_histogram_exchange import make_s5_histogram_call
from .beam_histogram_snapshot import pallas_conservative_union_histogram
from .beam_threshold import pallas_periodic_threshold
from .beam_threshold_publish import pallas_publish_periodic_threshold
from .beam_s5_epoch_state import pallas_s5_local_request,pallas_s5_complete_epoch


def make_s5_periodic_update_call(mesh,*,bins,interpret=False,explicit_hbm_output=False):
    """Publish the periodic bound from frozen committed physical histograms."""
    width = ((bins+127)//128)*128
    histogram_call = make_s5_histogram_call(mesh,width=width,interpret=interpret,
        explicit_hbm_output=explicit_hbm_output)

    def select(a,b,active,out):
        out[...] = jnp.where((active[0,0] & jnp.uint32(1)) == 0,a[...],b[...])
    select_call = pl.pallas_call(select,
        out_shape=jax.ShapeDtypeStruct((2,128),jnp.uint32),
        interpret=interpret,name='beam_s5_capture_prior')

    def completed(active,out):
        # Consumes the actual output of threshold publication; nonzero for
        # either valid active slot. Not a cross-rank completion barrier.
        out[...] = jnp.broadcast_to(active[0,0]+jnp.uint32(1),(1,))
    complete_call = pl.pallas_call(completed,
        out_shape=jax.ShapeDtypeStruct((1,),jnp.uint32),
        interpret=interpret,name='beam_s5_publication_dependency')

    def call(hist_a,hist_b,hist_active,a,b,active,beam,state):
        snapshot = pallas_conservative_union_histogram(hist_a,hist_b,hist_active,interpret=interpret)
        total = histogram_call(snapshot)
        prior = select_call(a,b,active)
        candidate = pallas_periodic_threshold(total,beam,prior,bins=bins,interpret=interpret)
        na,nb,nactive = pallas_publish_periodic_threshold(a,b,active,candidate,interpret=interpret)
        nstate = pallas_s5_complete_epoch(state,complete_call(nactive),interpret=interpret)
        return na,nb,nactive,nstate
    return call


def make_s5_epoch_call(mesh,*,bins,period,interpret=False,explicit_hbm_output=False):
    """Standalone histogram-only periodic epoch, with a boolean refresh flag.

    The resident stream dispatcher handles pressure requests before S3, when
    both physical banks are available for the exact union.
    """
    agree = make_s5_request_call(mesh,interpret=interpret)
    publish = make_s5_periodic_update_call(mesh,bins=bins,interpret=interpret,
                                         explicit_hbm_output=explicit_hbm_output)

    def call(hist_a,hist_b,hist_active,a,b,active,beam,state,force):
        request = pallas_s5_local_request(state,(force != 0).astype(jnp.uint32),
                                          period=period,interpret=interpret)
        common = agree(request)
        return jax.lax.cond(common[0,0] != 0,
            lambda _:publish(hist_a,hist_b,hist_active,a,b,active,beam,state),
            lambda _:(a,b,active,state),None)
    return call
