"""Serialized metadata-stream round used by the rank-sharded depth driver.

Runs real S3/collector/(multi-rank RDMA)/S4/S5, but does not itself own S1/S2,
final selection, solved policy, or cross-depth scratch lifetime.
"""
from functools import partial
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .beam_final_freeze import make_final_freeze_call
from .beam_histogram_snapshot import histogram_version_width
from .beam_remote_exchange import make_stream3_collect_call
from .beam_s4_histogram import score_histogram_width
from .beam_s4_ready import plan_s4_ready_claims
from .beam_s4_s5_service import make_s4_s5_service_call
from .beam_stream3_capacity import MAX_LOGICAL_SHARDS, make_stream3_capacity_plan
from .beam_stream3_preflight import make_stream3_preflight_call


class StreamRoundState(NamedTuple):
    """A/B [S,8,C], controls [S,8,128], histograms [2*S,H], uint32.

    Hist-active is padded across the physical shards. Threshold-active is
    [1,128]; epoch is [4,128]; threshold
    slots are [2,128]. This metadata state is not the public frontier/history.
    Compact histogram rows hold C sorted-key slots and a trailing count tile.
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


def _select_round_threshold(a,b,active):
    """Select the committed threshold without a scalar Pallas VMEM store."""
    selected = jnp.where(active[0,0] == 0,a,b)
    value = jnp.where(selected[1,0] != 0,selected[0,0],jnp.uint32(0xffffffff))
    return value[None]


def _admit_round_count(controls,count,preflight_admitted):
    """Zero S3 admission on sticky error or a rejected preflight."""
    fatal = jnp.any(controls[:,7,0] != 0) | (preflight_admitted[0] == 0)
    return jnp.where(fatal,jnp.uint32(0),count[0])[None]


def make_stream_round_call(mesh, *, bins,period,clean_ready_threshold,dirty_trigger,
                            force_dirty=False,force_clean=False,candidate_capacity=128,
                            receive_capacity=None,
                            max_live_candidates=None,bank_capacity=None,
                            resident_reserve=0,shard_count=64,canonical_bank_tail=False,
                            compact_histograms=False,
                            interpret=False,s3_peer_batch_size=None,ordinal_domain=None):
    """One fixed-schedule round; every rank calls even with count zero/fatal.

    Local inputs use one fixed power-of-two candidate capacity; the existing
    transport retains per-peer snapshots. Caller provides valid source metadata,
    explicit count, aligned resident arrays and complete committed histograms.
    A missing payload uses the physical candidate lane from a checked window.
    Force controls are for S4 drain; the separate force argument requests S5 refresh.
    Multi-rank refresh competes with pressure at S3 admission via one collective.
    A pre-existing local fatal admits zero new records but still drains the
    common transport/collective sequence. The caller stops subsequent admission
    once the returned common error is observed on device.

    Interpretation is supported only for the true single-rank local path, not
    by silently replacing RDMA. Multi-rank mode uses the existing physical
    exchange. No host candidate-count/decision extraction occurs here.
    With canonical_bank_tail, the caller must initialize unused bank records
    to neutral values before the first round of each depth.
    """
    capacity_plan = make_stream3_capacity_plan(
        rank_count=mesh.size,
        shard_count=shard_count,
        candidate_capacity=candidate_capacity,
        max_live_candidates=max_live_candidates,
        receive_capacity=receive_capacity,
        bank_capacity=bank_capacity,
        resident_reserve=resident_reserve)
    # Use one aggregate receive bound for both the reservation and the
    # post-exchange collector. Previously the reservation used the full live
    # peer envelope while the collector silently defaulted to 2*padded_capacity.
    receive_capacity = capacity_plan.receive_capacity
    multi_rank = mesh.size > 1
    staged_s4 = multi_rank and not (force_dirty or force_clean)
    claim = (partial(plan_s4_ready_claims, clean_ready_threshold=clean_ready_threshold,
                     dirty_trigger=dirty_trigger, receive_reserve=receive_capacity)
             if staged_s4 else None)
    collect = make_stream3_collect_call(mesh,capacity=candidate_capacity,
        receive_capacity=receive_capacity,s4_claim=claim,interpret=interpret,
        ordinal_key_bounds=(bins,capacity_plan.max_live_candidates), compact_control_plan=True,
        s3_peer_batch_size=s3_peer_batch_size)
    preflight = make_stream3_preflight_call(mesh,bins=bins,
        candidate_capacity=candidate_capacity,receive_capacity=receive_capacity,
        clean_ready_threshold=clean_ready_threshold,dirty_trigger=dirty_trigger,
        period=period,max_live_candidates=max_live_candidates,
        bank_capacity=bank_capacity,resident_reserve=resident_reserve,shard_count=shard_count,
        compact_histograms=compact_histograms,canonical_bank_tail=canonical_bank_tail,
        pin_write_buffer=not staged_s4,
        ordinal_domain=ordinal_domain, interpret=interpret)
    final_preflight = make_stream3_preflight_call(mesh,bins=bins,
        candidate_capacity=candidate_capacity,receive_capacity=receive_capacity,
        clean_ready_threshold=clean_ready_threshold,dirty_trigger=dirty_trigger,
        period=period,interpret=interpret,required_capacity=0,
        max_live_candidates=max_live_candidates,bank_capacity=bank_capacity,
        resident_reserve=resident_reserve,shard_count=shard_count,
        force_request2=True,reserve_after_update=False,ordinal_domain=ordinal_domain,
        compact_histograms=compact_histograms,canonical_bank_tail=canonical_bank_tail)
    service = make_s4_s5_service_call(mesh,bins=bins,period=period,
        clean_ready_threshold=clean_ready_threshold,dirty_trigger=dirty_trigger,
        force_dirty=force_dirty,force_clean=force_clean,
        receive_reserve=receive_capacity if multi_rank else 0,
        defer_threshold_to_admission=multi_rank, ordinal_domain=ordinal_domain,
        canonical_bank_tail=canonical_bank_tail,compact_histograms=compact_histograms,
        interpret=interpret)
    def call(state,words,payload,count,beam,force,neutral,valid_mask=None,
             terminal_stop=None,agreed_request=None):
        if terminal_stop is None:
            terminal_stop = jnp.zeros((1,128),jnp.uint32)
        if terminal_stop.shape != (1,128) or terminal_stop.dtype != jnp.uint32:
            raise ValueError('terminal_stop must be uint32 [1,128]')
        preflight_options = {} if agreed_request is None else {'agreed_request': agreed_request}
        state,preflight_admitted,preflight_error = preflight(
            state,beam,terminal_stop,force=force if multi_rank else None,**preflight_options)
        shards = state.a.shape[0]
        if (not 1 <= shards <= MAX_LOGICAL_SHARDS or state.a.ndim != 3 or state.a.shape[1] != 8
                or state.b.shape != state.a.shape or state.controls.shape != (shards,8,128)
                or state.hist_a.shape != (2*shards,score_histogram_width(
                    bins=bins,bank_capacity=state.a.shape[2],compact=compact_histograms))
                or state.hist_b.shape != state.hist_a.shape
                or state.hist_active.shape != (1,histogram_version_width(2 * shards))
                or words.shape != (8,candidate_capacity)
                or (payload is not None and payload.shape != (1,candidate_capacity))
                or neutral.shape != (8,candidate_capacity)
                or (valid_mask is not None
                    and (valid_mask.shape != (1,candidate_capacity)
                         or valid_mask.dtype != jnp.uint32))):
            raise ValueError('invalid stream round storage geometry')
        slots = (state.threshold_a,state.threshold_b,state.threshold_active)
        threshold = _select_round_threshold(*slots)
        admitted = _admit_round_count(
            state.controls,count,jnp.reshape(preflight_admitted,(1,)))
        collected = collect(
            state.a,state.b,state.controls,words,payload,admitted,threshold,
            neutral,valid_mask=valid_mask)
        a,b,controls,_ = collected[:4]
        preclaimed = collected[4] if staged_s4 else None
        a,b,controls,hist_a,hist_b,active,epoch,slots,error,jobs = service.resident(
            a,b,controls,state.hist_a,state.hist_b,state.hist_active,
            state.epoch,slots,beam,force,admitted=preflight_admitted != 0,
            preclaimed=preclaimed)
        next_state = StreamRoundState(a,b,controls,hist_a,hist_b,active,epoch,*slots)
        error = jnp.maximum(error,preflight_error)
        return next_state,error,jobs

    def flush_final_threshold(state,beam):
        """Force exact request2 A/B refresh without admitting or reserving S3.

        The caller must first wait for every previously submitted S3 consumer
        and ring producer to finish. The returned state has both physical
        siblings drained under the new exact global threshold and is ready for
        final selection; no bank is reserved by this call.
        """
        updated,_,error=final_preflight(state,beam)
        return updated,error

    call.preflight_request = lambda state,beam,terminal_stop,*,force,additional_fatal: (
        preflight.local_request(state,beam,terminal_stop,
            force=force if multi_rank else None,additional_fatal=additional_fatal))
    call.flush_final_threshold = flush_final_threshold
    call.freeze_final_resident = make_final_freeze_call(mesh, bins=bins, interpret=interpret)
    return call
