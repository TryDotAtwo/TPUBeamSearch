"""Frozen final selection through checked private frontier/history outputs."""
from .beam_final_boundaries import pallas_local_target_count
from .beam_final_selection import make_final_selection_call
from .beam_final_threshold import FINAL_SCORE_BINS
from .beam_final_delivery import pallas_final_delivery_plan
from .beam_final_delivery_exchange import pallas_prepare_delivery_exchange
from .beam_final_materialization_epochs import make_final_materialization_epochs


def make_final_depth_call(mesh, *, state_len, move_count, bins=FINAL_SCORE_BINS,
                          return_threshold=False, interpret=False):
    """Execute final selection, routing and both materialization streams.

    The resident inputs must already be frozen after S4/S5 work and DMA drains.
    The returned state remains private until the host publication boundary
    accepts it. With return_threshold=True the last output is the freshly
    selected global cutoff on the merged survivors.
    """
    select=make_final_selection_call(mesh,bins=bins,return_threshold=True,interpret=interpret)

    def call(a,b,controls,threshold,beam,prior_error,parents,generators,state,*,parent_count=None):
        packed,keep,error,counts,cutoff=select(a,b,controls,threshold,beam,prior_error)
        plan=pallas_final_delivery_plan(packed,keep,error,
            world_size=mesh.size,interpret=interpret)
        prepared=pallas_prepare_delivery_exchange(plan,
            world_size=mesh.size,interpret=interpret)
        epochs=make_final_materialization_epochs(mesh,state_len=state_len,
            move_count=move_count,request_capacity=prepared[0].shape[1],
            history_capacity=prepared[2].shape[1],interpret=interpret)
        target_counts=plan.target_counts[0,:mesh.size]
        local_count=pallas_local_target_count(target_counts,interpret=interpret)
        state,response_error,history_error=epochs(state,parents,generators,
            prepared,target_counts,local_count,parent_count=parent_count)
        output=state,target_counts,keep,counts,response_error,history_error
        return (*output,cutoff) if return_threshold else output

    return call
