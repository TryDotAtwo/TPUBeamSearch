"""Serialized collector-control -> S4 commit -> S5 job-accounting bridge.

This services one logical sibling pair, not an entire depth or concurrent
scheduler. It inherits the diagnostic sort/histogram capacity bounds.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_s4_ready import pallas_claim_ready
from .beam_s4_commit import pallas_run_reserved_s4
from .beam_s4_histogram import score_histogram_width


def claim_s4_job(controls, epoch, *, capacity, clean_ready_threshold,
                 dirty_trigger, receive_reserve=0, force_dirty=False, force_clean=False,
                 force_buffer=None, interpret=False):
    """Claim one sibling and guard the completed-job counter against wrap."""
    claimed, job = pallas_claim_ready(
        controls, capacity=capacity, clean_ready_threshold=clean_ready_threshold,
        dirty_trigger=dirty_trigger, receive_reserve=receive_reserve, force_dirty=force_dirty,
        force_clean=force_clean, force_buffer=force_buffer, interpret=interpret)

    def guard(old, new, j, e, out, job_out):
        overflow = (j[0, 0] != 0) & (e[0, 0] == jnp.uint32(0xffffffff))
        fatal_lane = (jnp.arange(8)[:, None] == 7) & (jnp.arange(128)[None] == 0)
        rejected = jnp.where(fatal_lane, jnp.uint32(1), old[...])
        out[...] = jnp.where(overflow, rejected, new[...])
        job_out[...] = jnp.where(overflow, jnp.uint32(0), j[...])

    return pl.pallas_call(
        guard, out_shape=(jax.ShapeDtypeStruct((8, 128), jnp.uint32),
                          jax.ShapeDtypeStruct((2, 128), jnp.uint32)),
        interpret=interpret, name='beam_s4_pair_counter_admission')(
            controls, claimed, job, epoch)


def commit_s4_job(resident, ha, hb, claimed, version, epoch, slot, threshold, *,
                  bins, canonical_bank_tail=False, compact_histograms=False,
                  interpret=False, ordinal_domain=None):
    """Run the reserved S4 sibling and publish its updated control words."""
    physical = jnp.zeros((4, 128), jnp.uint32).at[:, 0].set(jnp.stack((
        claimed[slot, 0], claimed[slot + 2, 0], claimed[slot + 4, 0], version)))
    resident, ha, hb, done = pallas_run_reserved_s4(
        resident, ha, hb, physical, threshold, bins=bins,
        canonical_bank_tail=canonical_bank_tail, compact_histograms=compact_histograms,
        interpret=interpret, ordinal_domain=ordinal_domain)

    # These values depend on the completed records and histogram publication.
    control = (claimed.at[slot, 0].set(done[0, 0])
               .at[slot + 2, 0].set(done[1, 0])
               .at[slot + 4, 0].set(done[2, 0]))
    next_epoch = epoch.at[0, 0].add(jnp.uint32(done[2, 0] == 0))
    return resident, ha, hb, control, done[3, 0], next_epoch


def pallas_service_s4_pair(a,b,controls,hist_a,hist_b,active,epoch,threshold,*,
                           bins,clean_ready_threshold,dirty_trigger,receive_reserve=0,
                           force_dirty=False,force_clean=False,force_buffer=None,
                           compact_histograms=False,canonical_bank_tail=False,interpret=False,
                           ordinal_domain=None):
    """Run at most one S4 job without extracting runtime counts on the host.

    Hist A/B are tuples of two [1,padded_bins] arrays, one per physical sibling.
    Active [1,128] lanes 0/1 select their committed versions. Epoch [4,128]
    follows S5's ABI. Its completed-job counter advances only after the physical
    commit's returned control, whose stores follow records and histogram DMA.

    Caller excludes collector/S4/S5 concurrent access and retains all returned
    arrays until completion. This functional composition does not establish
    whole-pair residency, scratch aliasing, distributed stop, or DMA overlap.
    A saturated job counter rejects admission and sets sticky fatal, never wraps.
    """
    hist_a,hist_b = tuple(hist_a),tuple(hist_b)
    if (a.ndim != 2 or a.shape[0] != 8 or b.shape != a.shape
            or controls.shape != (8,128) or active.shape != (1,128)
            or epoch.shape != (4,128) or threshold.shape != (1,)
            or len(hist_a) != 2 or len(hist_b) != 2
            or any(x.shape != (1,score_histogram_width(
                bins=bins,bank_capacity=a.shape[1],compact=compact_histograms))
                for x in (*hist_a,*hist_b))
            or any(x.dtype != jnp.uint32 for x in
                   (a,b,controls,active,epoch,threshold,*hist_a,*hist_b))):
        raise ValueError('invalid serialized S4 pair state')
    claimed,job = claim_s4_job(controls,epoch,capacity=a.shape[1],
        clean_ready_threshold=clean_ready_threshold,dirty_trigger=dirty_trigger,
        receive_reserve=receive_reserve,
        force_dirty=force_dirty,force_clean=force_clean,force_buffer=force_buffer,
        interpret=interpret)

    def run_selected(slot):
        def run(_):
            resident,ha,hb,control,version,next_epoch = commit_s4_job(
                (a,b)[slot],hist_a[slot],hist_b[slot],claimed,active[0,slot],epoch,slot,threshold,
                bins=bins,compact_histograms=compact_histograms,
                canonical_bank_tail=canonical_bank_tail,interpret=interpret,ordinal_domain=ordinal_domain)
            new_active = active.at[0,slot].set(version)
            residents = (resident,b) if slot == 0 else (a,resident)
            new_ha = (ha,hist_a[1]) if slot == 0 else (hist_a[0],ha)
            new_hb = (hb,hist_b[1]) if slot == 0 else (hist_b[0],hb)
            return (*residents,control,new_ha,new_hb,new_active,next_epoch,job)
        return run

    def run(_):
        return jax.lax.cond(job[1,0] == 0,run_selected(0),run_selected(1),None)
    return jax.lax.cond(job[0,0] != 0,run,
        lambda _:(a,b,claimed,hist_a,hist_b,active,epoch,job),None)
