"""Coordinated donor-style capacity admission immediately before Stream3."""
from functools import partial
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_histogram_snapshot import (
    compact_periodic_threshold,
    distributed_bank_union_threshold,
    conservative_score_prefix_histogram,
    histogram_version_width,
    pallas_conservative_union_histogram,
    pallas_exact_bank_union_histogram,
)
from .beam_s4_commit import s4_batch_merge_widths
from .beam_s4_histogram import compact_score_histogram, score_histogram_width
from .beam_s4_merge import _tile_ordinals, clean_prefix_is_sorted, merge_sorted_dirty, sort_s4_batch
from .beam_s4_s5_service import (
    _prepare_s4_batch_updates, _prepare_s4_merge_batch, _writeback_s4_shards,
)
from .beam_s4_service import pallas_service_s4_pair
from .beam_s5_histogram_exchange import make_s5_histogram_call
from .beam_s5_request import make_s5_request_call
from .beam_s5_epoch_state import pallas_s5_local_request, pallas_s5_complete_epoch
from .beam_stream3_admission import (
    pallas_stream3_has_writable_buffer,
    pallas_stream3_reserve_writable_buffer,
)
from .beam_stream3_capacity import MAX_LOGICAL_SHARDS, make_stream3_capacity_plan
from .beam_threshold import distributed_exact_threshold, pallas_periodic_threshold
from .beam_threshold_publish import pallas_publish_periodic_threshold


def _capture_threshold(a,b,active,*,interpret):
    def capture(aa,bb,index,out):
        selected = jnp.where(index[0,0] == 0,aa[...],bb[...])
        value = jnp.where(selected[1,0] != 0,selected[0,0],jnp.uint32(0xffffffff))
        out[...] = jnp.where(jnp.arange(128)[None] == 0,
                             value,jnp.uint32(0))
    captured = pl.pallas_call(capture,
        out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
        interpret=interpret,name='beam_stream3_pressure_threshold')(
            a,b,active)
    return captured[0,:1]


def _capture_threshold_prior(a,b,active,*,interpret):
    def capture(aa,bb,index,out):
        selected = jnp.where(index[0,0] == 0,aa[...],bb[...])
        rows = jnp.arange(2,dtype=jnp.int32)[:,None]
        lane = jnp.arange(128,dtype=jnp.int32)[None,:] == 0
        value = jnp.where(rows == 0,selected[0,0],
                          (selected[1,0] != 0).astype(jnp.uint32))
        out[...] = jnp.where(lane,value,jnp.uint32(0))
    return pl.pallas_call(capture,
        out_shape=jax.ShapeDtypeStruct((2,128),jnp.uint32),
        interpret=interpret,name='beam_stream3_pressure_threshold_prior')(
            a,b,active)


# _sort_s4_ordinals allocates 15 bits to the source ordinal and 3 bits
# per rank. Larger payload fields are still checked by the sort itself
# and use the full comparator. Both supported tile widths fit this span.
_PRESSURE_SPAN = 1 << 15
_PRESSURE_RANKS = 1 << 3


def _bounded_pressure_plan(plan, clean_ready_threshold):
    """Can a live prefix that fits the short sort itself request a refresh?"""
    # A writable bank needs required_capacity free positions. At equality
    # even a completely full short span still fits, so compiling both short
    # branches cannot help the rank that requested pressure. A clean-ready
    # sibling would also need ordinary service independent of the drain mode.
    return (plan.bank_capacity is not None and plan.bank_capacity > _PRESSURE_SPAN
            and plan.rank_count <= _PRESSURE_RANKS
            and plan.free_after_reservation < _PRESSURE_SPAN < clean_ready_threshold)


def _bounded_drain_fits(state, *, mode):
    """Prove permission to drain only the live support, in physical sibling order."""
    control = state.controls[:, :, 0]
    clean, dirty = control[:, :2], control[:, 2:4]
    idle = jnp.all(control[:, 4:6] == 0) & jnp.all(control[:, 7] == 0)
    idle &= jnp.all(control[:, 6] <= 1)
    in_range = jnp.all((clean <= _PRESSURE_SPAN) & (dirty <= _PRESSURE_SPAN)
                       & (clean + dirty <= _PRESSURE_SPAN))
    jobs = dirty != 0
    if mode == 'clean':
        # The preceding exact A/B histogram has already checked the strict
        # ordering. A standalone caller may still have unprepared rows.
        in_range &= jnp.all(dirty == 0)
        jobs = clean != 0
    room = jnp.uint32(0xffffffff) - state.epoch[0, 0]
    return idle & in_range & (jnp.sum(jobs, dtype=jnp.uint32) <= room)


def _ordered_filter_plan(score, clean, cutoff, *, bins):
    """Filter a strictly ordered prefix from scores alone, before moving rows."""
    live = (jnp.arange(score.size, dtype=jnp.uint32) < clean) & (score <= cutoff)
    # As in compact_score_histogram, the visible histogram has a count
    # independent of the bank's count. Use actual scores even if the
    # previously published histogram or inactive buffer was stale.
    valid = live & (score < jnp.uint32(bins))
    keys = jax.lax.sort(jnp.where(valid, score, jnp.uint32(0xffffffff)), is_stable=False)
    count = jnp.zeros((128,), jnp.uint32).at[0].set(jnp.sum(valid, dtype=jnp.uint32))
    histogram = jnp.concatenate((keys, count))[None, :]
    return _tile_ordinals(live[None])[0], histogram, jnp.sum(live, dtype=jnp.uint32)


def _drain_live_siblings(state, threshold, *, mode, bins, interpret,
                         read_selected=False, certified_clean=False):
    """Accept exactly the original A0,B0,... jobs with private 16/32K staging.

    Every admitted sibling is below clean_ready_threshold. Pressure has
    exclusive access and each opposite bank has room. No collective occurs
    inside this rank-local operation. The active histogram version changes
    only for a real job, including a job that retained zero rows.
    """
    if certified_clean and mode != 'clean':
        raise ValueError('the strict A/B proof only applies to the clean drain')
    shards = state.controls.shape[0]
    selected = (state.controls[:, 2:4, 0] if mode == 'dirty'
                else state.controls[:, :2, 0])
    pending = selected.reshape(-1) != 0
    job_ids = jnp.nonzero(pending, size=2 * shards)[0].astype(jnp.int32)
    n = jnp.sum(pending, dtype=jnp.int32)

    def run_job(index, carry):
        a, b, controls, h0, h1, versions = carry
        row = job_ids[index]
        shard, slot = row >> 1, row & 1
        clean = controls[shard, slot, 0]
        dirty = controls[shard, slot + 2, 0]
        total = clean + dirty
        version = (versions[0, row] & jnp.uint32(1)) ^ jnp.uint32(1)

        def prepare(width):
            zero = jnp.int32(0)

            def read(bank):
                if certified_clean:
                    return jax.lax.dynamic_slice(bank, (shard, jnp.int32(6), zero),
                                                 (1, 1, width))[0, 0]
                return jax.lax.dynamic_slice(bank, (shard, zero, zero), (1, 8, width))[0]
            if read_selected or certified_clean:
                words = jax.lax.cond(slot == 0, lambda: read(a), lambda: read(b))
            else:
                words = jax.lax.select(slot == 0, read(a), read(b))

            def order():
                values, counts = sort_s4_batch(words[None], clean[None], dirty[None],
                    threshold, eight_rank_routes=True, ordinal_sort=True)
                return values[0], counts[0]

            if certified_clean:
                records, hist, kept = _ordered_filter_plan(words, clean, threshold[0], bins=bins)
            else:
                if mode == 'dirty':
                    records, sizes = order()
                else:
                    # Standalone callers can provide unsorted prefixes.
                    records, sizes = jax.lax.cond(clean_prefix_is_sorted(words, clean),
                        lambda: merge_sorted_dirty(words, clean, threshold[0]), order)
                hist = compact_score_histogram(records, sizes[:, 0], bins=bins)
                kept = sizes[0, 0]
            if width < _PRESSURE_SPAN:
                records = jnp.pad(records, ((0, 0), (0, _PRESSURE_SPAN - width)))
                keys = jnp.pad(hist[:, :width], ((0, 0), (0, _PRESSURE_SPAN - width)))
                hist = jnp.concatenate((keys, hist[:, width:]), axis=1)
            return records[None], hist[None], kept

        with jax.named_scope(f's4_request2_bounded_{mode}'):
            rows, hist, kept = jax.lax.cond(total <= _PRESSURE_SPAN // 2,
                lambda: prepare(_PRESSURE_SPAN // 2), lambda: prepare(_PRESSURE_SPAN))
        descriptor = jnp.stack((shard.astype(jnp.uint32), slot.astype(jnp.uint32),
            version, total, jnp.uint32(1), jnp.uint32(0)))
        if certified_clean:
            descriptor = jnp.concatenate((descriptor, kept[None]))
        transfer = jnp.pad(descriptor[None, :, None], ((0, 0), (0, 0), (0, 127)))
        a, b, h0, h1 = _writeback_s4_shards(
            a, b, h0, h1, rows, hist, transfer, packed_staging=True,
            canonical_bank_tail=True, compact_histograms=True, interpret=interpret,
            filter_in_place=certified_clean)
        versions = versions.at[0, row].set(version)
        controls = controls.at[shard, slot, 0].set(kept)
        controls = controls.at[shard, slot + 2, 0].set(0)
        controls = controls.at[shard, 6, 0].set((slot ^ 1).astype(jnp.uint32))
        return a, b, controls, h0, h1, versions

    start = (state.a, state.b, state.controls, state.hist_a, state.hist_b, state.hist_active)
    a, b, controls, h0, h1, versions = jax.lax.fori_loop(0, n, run_job, start)
    updated = state._replace(a=a, b=b, controls=controls, hist_a=h0, hist_b=h1,
                             hist_active=versions, epoch=state.epoch.at[0, 0].add(n.astype(jnp.uint32)))
    return updated, jnp.zeros((1, 128), jnp.uint32)


def _drain_bounded_pressure(state, threshold, *, mode, bins, interpret,
                       read_selected=False, certified_clean=False, **options):
    """Choose a local drain without changing any surrounding mesh votes."""
    def general():
        return _drain_pair_buffers(state, threshold, mode=mode, bins=bins,
                                   interpret=interpret, **options)

    if (state.a.shape[-1] <= _PRESSURE_SPAN
            or options['clean_ready_threshold'] <= _PRESSURE_SPAN):
        return general()
    return jax.lax.cond(
        _bounded_drain_fits(state, mode=mode),
        lambda: _drain_live_siblings(state, threshold, mode=mode, bins=bins,
                                      interpret=interpret, read_selected=read_selected,
                                      certified_clean=certified_clean),
        general)


def _pressure_drains(bounded_pressure):
    """Choose once at trace construction. Only the second call follows exact."""
    if not bounded_pressure:
        return _drain_pair_buffers, _drain_pair_buffers
    if os.environ.get('TPUBS_EXPERIMENTAL_R8_DRAIN') == '1':
        return (partial(_drain_bounded_pressure, read_selected=True),
                partial(_drain_bounded_pressure, certified_clean=True))
    return _drain_bounded_pressure, _drain_bounded_pressure


def _drain_pair_buffers(state,threshold,*,bins,clean_ready_threshold,
                        dirty_trigger,mode,interpret,compact_histograms=False,
                        canonical_bank_tail=False,ordinal_domain=None):
    """Drain both A/B siblings per shard in one staged device loop."""
    shards = state.controls.shape[0]
    if not 1 <= shards <= MAX_LOGICAL_SHARDS:
        raise ValueError(f'pressure drain requires 1..{MAX_LOGICAL_SHARDS} logical shards')

    def drain_pair(carry,shard):
        a,b,controls,hist_a,hist_b,hist_active,epoch = carry
        start = shard*jnp.int32(2)
        pair_active = jnp.zeros((1,128),jnp.uint32)
        pair_active = pair_active.at[0,0].set(hist_active[0,start])
        pair_active = pair_active.at[0,1].set(hist_active[0,start+1])
        pair = (
            jax.lax.dynamic_index_in_dim(a,shard,axis=0,keepdims=False),
            jax.lax.dynamic_index_in_dim(b,shard,axis=0,keepdims=False),
            jax.lax.dynamic_index_in_dim(controls,shard,axis=0,keepdims=False),
            (jax.lax.dynamic_slice_in_dim(hist_a,start,1,axis=0),
             jax.lax.dynamic_slice_in_dim(hist_a,start+1,1,axis=0)),
            (jax.lax.dynamic_slice_in_dim(hist_b,start,1,axis=0),
             jax.lax.dynamic_slice_in_dim(hist_b,start+1,1,axis=0)),
            pair_active,
        )
        jobs = []
        for physical_buffer in (0,1):
            result = pallas_service_s4_pair(
                *pair,epoch,threshold,bins=bins,
                clean_ready_threshold=clean_ready_threshold,
                dirty_trigger=dirty_trigger,
                force_dirty=(mode in ('dirty','final')),force_clean=(mode in ('clean','final')),
                force_buffer=physical_buffer,compact_histograms=compact_histograms,
                canonical_bank_tail=canonical_bank_tail,ordinal_domain=ordinal_domain,
                interpret=interpret)
            pair,epoch = result[:6],result[6]
            jobs.append(result[7][0, 0])
        return pair,epoch,jnp.stack(jobs)

    def drain_shard(carry,shard):
        a,b,controls,hist_a,hist_b,hist_active,_ = carry
        pair,epoch,_ = drain_pair(carry,shard)
        start = shard*jnp.int32(2)
        pair_hist_a = jnp.concatenate(pair[3],axis=0)
        pair_hist_b = jnp.concatenate(pair[4],axis=0)
        pair_versions = pair[5][:,:2]
        zero = jnp.int32(0)
        next_carry = (
            jax.lax.dynamic_update_slice(
                a,pair[0][None,:,:],(shard,zero,zero)),
            jax.lax.dynamic_update_slice(
                b,pair[1][None,:,:],(shard,zero,zero)),
            jax.lax.dynamic_update_slice(
                controls,pair[2][None,:,:],(shard,zero,zero)),
            jax.lax.dynamic_update_slice(
                hist_a,pair_hist_a,(start,zero)),
            jax.lax.dynamic_update_slice(
                hist_b,pair_hist_b,(start,zero)),
            jax.lax.dynamic_update_slice(
                hist_active,pair_versions,(zero,start)),
            epoch,
        )
        return next_carry,None

    values = (state.a,state.b,state.controls,state.hist_a,state.hist_b,
              state.hist_active,state.epoch)
    batch_size = 4
    widths = s4_batch_merge_widths(state.a.shape[2])
    if (mode == 'dirty' and canonical_bank_tail and compact_histograms
            and shards >= batch_size and len(widths) == 2):
        dirty_width, width = widths
        capacity = state.a.shape[2]
        stage_jobs = 2 * batch_size
        stage_width = max(2 * capacity, stage_jobs * width)
        drain_serial = jax.jit(drain_pair)
        prepare_merge = jax.jit(_prepare_s4_merge_batch,
                                static_argnames=('dirty_width','interpret'))

        def stage_writes(records, histogram, transfers):
            jobs, _, span = records.shape
            used = jobs * span
            records = records.transpose(1, 0, 2).reshape(1, 8, used)
            records = jnp.pad(records, ((0, 0), (0, 0), (0, stage_width - used)))
            keys = histogram[..., :span].reshape(1, 1, used)
            keys = jnp.pad(keys, ((0, 0), (0, 0), (0, stage_width - used)))
            counts = histogram[..., span:].reshape(1, 1, jobs * 128)
            counts = jnp.pad(counts, ((0, 0), (0, 0), (0, (stage_jobs - jobs) * 128)))
            histogram = jnp.concatenate((keys, counts), axis=2)
            offsets = (jnp.arange(jobs, dtype=jnp.uint32) * (span // 128))[:, None, None]
            offsets = jnp.pad(offsets, ((0, 0), (0, 0), (0, 127)))
            transfers = jnp.concatenate((transfers, offsets), axis=1)
            transfers = jnp.pad(transfers, ((0, stage_jobs - jobs), (0, 0), (0, 0)))
            return records, histogram, transfers

        def drain_next(carry):
            start, values = carry
            group = start + jnp.arange(batch_size,dtype=jnp.int32)
            control = jax.lax.dynamic_slice_in_dim(values[2],start,batch_size)
            clean, dirty = control[:,:2,0], control[:,2:4,0]
            live = clean + dirty
            group_ready = ((start + batch_size <= shards)
                           & jnp.all(control[:,4:6,0] == 0)
                           & jnp.all(control[:,7,0] == 0))
            merge_fits = ((clean != 0) & (dirty != 0) & (dirty <= dirty_width)
                          & (live > dirty_width) & (live <= width)
                          & (clean <= width))
            can_batch = (group_ready & jnp.all(merge_fits)
                         & (values[-1][0,0] <= jnp.uint32(0xffffffff - 2 * batch_size)))

            slots = (dirty[:, 1] != 0).astype(jnp.int32)
            rows = jnp.arange(batch_size, dtype=jnp.int32)
            opposite = slots ^ 1
            can_batch_one = (group_ready
                             & jnp.all(merge_fits[rows, slots] & (dirty[rows, opposite] == 0)
                                       & (clean[rows, opposite] < clean_ready_threshold))
                             & (values[-1][0,0] <= jnp.uint32(0xffffffff - batch_size)))

            def serial():
                pair, epoch, jobs = drain_serial(values,start)
                versions = pair[5][0, :2]
                histogram = jnp.where(versions[:, None, None] == 0,
                                      jnp.stack(pair[3]), jnp.stack(pair[4]))
                prior = values[2][start, :, 0]
                old_live = prior[:2] + prior[2:4]
                live = jnp.minimum(jnp.maximum(old_live, pair[2][:2, 0]), capacity)
                fields = jnp.stack((jnp.broadcast_to(start, (2,)).astype(jnp.uint32),
                                    jnp.arange(2, dtype=jnp.uint32), versions, live, jobs), axis=1)
                transfers = jnp.pad(fields[:, :, None], ((0, 0), (0, 0), (0, 127)))
                staged = stage_writes(jnp.stack(pair[:2]), histogram, transfers)
                controls = jax.lax.dynamic_update_slice_in_dim(values[2], pair[2][None], start, axis=0)
                active = jax.lax.dynamic_update_slice_in_dim(values[5], versions[None], 2 * start, axis=1)
                return start + 1, staged, (controls, active, epoch)

            def merge_ready(fallback):
                records = tuple(bank[group,:,:width] for bank in values[:2])
                ordered = jax.vmap(clean_prefix_is_sorted)
                both_ordered = jnp.all(ordered(records[0],clean[:,0])
                                       & ordered(records[1],clean[:,1]))

                def prepare():
                    controls, active, epoch = values[2], values[5], values[6]
                    staged = []
                    # Each sibling fits below capacity even before cleaning.
                    # A hands writes to B, then B hands them back to A.
                    with jax.named_scope('request2_dirty_s4_batch'):
                        for slot, rows in enumerate(records):
                            siblings = jnp.full((batch_size,),slot,jnp.int32)
                            write = jnp.full((batch_size,),slot ^ 1,jnp.uint32)
                            merged, unique = prepare_merge(rows,clean[:,slot],dirty[:,slot],
                                threshold,dirty_width=dirty_width,interpret=interpret)
                            histogram,transfers,controls,active,epoch = _prepare_s4_batch_updates(
                                controls,active,epoch,group,siblings,write,merged,unique,
                                live[:,slot],bins=bins)
                            staged.append((merged, histogram, transfers))
                    writes = tuple(jnp.concatenate(parts, axis=0) for parts in zip(*staged, strict=True))
                    return start + batch_size, stage_writes(*writes), (controls, active, epoch)

                return jax.lax.cond(both_ordered, prepare, fallback)

            def merge_single_ready():
                records = jnp.where(slots[:, None, None] == 0,
                                    values[0][group, :, :width], values[1][group, :, :width])
                clean_count = clean[rows, slots]
                dirty_count = dirty[rows, slots]
                ordered = jnp.all(jax.vmap(clean_prefix_is_sorted)(records, clean_count))

                def prepare():
                    with jax.named_scope('request2_dirty_s4_single_sibling_batch'):
                        merged, unique = prepare_merge(records, clean_count, dirty_count,
                            threshold, dirty_width=dirty_width, interpret=interpret)
                        histogram, transfers, controls, active, epoch = _prepare_s4_batch_updates(
                            values[2], values[5], values[6], group, slots, opposite.astype(jnp.uint32),
                            merged, unique, live[rows, slots], bins=bins)
                        return (start + batch_size, stage_writes(merged, histogram, transfers),
                                (controls, active, epoch))

                return jax.lax.cond(ordered, prepare, serial)

            # Branches yield private rows. Keep the resident arenas out of
            # conditional results and update them through one aliased writer.
            def remaining():
                return jax.lax.cond(can_batch_one, merge_single_ready, serial)

            next_shard, writes, (controls, active, epoch) = jax.lax.cond(
                can_batch, lambda: merge_ready(serial), remaining)
            a,b,_,hist_a,hist_b,_,_ = values
            a,b,hist_a,hist_b = _writeback_s4_shards(
                a,b,hist_a,hist_b,*writes,canonical_bank_tail=True,
                compact_histograms=True,interpret=interpret,packed_staging=True)
            return next_shard, (a,b,controls,hist_a,hist_b,active,epoch)

        _, next_values = jax.lax.while_loop(
            lambda carry: carry[0] < shards,drain_next,(jnp.int32(0),values))
    else:
        next_values,_ = jax.lax.scan(drain_shard,values,jnp.arange(shards,dtype=jnp.int32))
    a,b,controls,hist_a,hist_b,hist_active,epoch = next_values
    next_state = state._replace(
        a=a,b=b,controls=controls,hist_a=hist_a,hist_b=hist_b,
        hist_active=hist_active,epoch=epoch)
    fatal = jnp.any(controls[:,7,0] != 0).astype(jnp.uint32)
    error = jnp.where(jnp.arange(128,dtype=jnp.int32)[None] == 0,
                      fatal,jnp.uint32(0))
    return next_state,error


def _mark_fatal(state,*,interpret):
    def mark(controls,error,out):
        current = controls[...]
        row = jnp.arange(8,dtype=jnp.int32)[None,:,None]
        lane = jnp.arange(128,dtype=jnp.int32)[None,None,:]
        fatal_lane = (row == 7)&(lane == 0)&(error[0,0] != 0)
        out[...] = jnp.where(fatal_lane,current | jnp.uint32(1),current)
    controls = pl.pallas_call(mark,
        out_shape=jax.ShapeDtypeStruct(state.controls.shape,jnp.uint32),
        interpret=interpret,name='beam_stream3_pressure_sticky_error')(
            state.controls,jnp.ones((1,128),jnp.uint32))
    error = jnp.zeros((1,128),jnp.uint32).at[0,0].set(jnp.uint32(1))
    return state._replace(controls=controls),error


def make_stream3_preflight_call(mesh,*,bins,candidate_capacity,receive_capacity,
                                clean_ready_threshold,dirty_trigger,period=1,interpret=False,
                                explicit_hbm_output=False,required_capacity=None,
                                max_live_candidates=None,bank_capacity=None,
                                resident_reserve=0,
                                force_request2=False,reserve_after_update=True,
                                compact_histograms=False,canonical_bank_tail=False,
                                pin_write_buffer=True,shard_count=64,ordinal_domain=None):
    """Reserve local plus incoming capacity, flushing and retrying on request2.

    Request 0/1/2 is reduced by the existing peer-offset MAX schedule. A
    periodic request updates the conservative committed A/B lower-bound before
    S3. Pressure request 2 drains dirty A/B, computes an exact Hash128 union
    threshold, publishes it, drains clean A/B under the new threshold, resets
    the completed-job counter, then repeats the same reservation. Every rank
    follows the same collective schedule; no candidate count is read on the
    host. A failed retry is returned as a common sticky error.
    Canonical bank tails allow the drains to overwrite only tiles covering
    the old and new live records. With donor staged collection the capacity
    check grants round credit and leaves the selector for the actual append.
    """
    ranks = mesh.size
    if type(ranks) is not int or not 1 <= ranks <= 128:
        raise ValueError('preflight requires 1..128 ranks')
    if type(period) is not int or not 1 <= period <= 0xffffffff:
        raise ValueError('period must fit a positive uint32')
    capacity_plan = make_stream3_capacity_plan(
        rank_count=ranks,
        candidate_capacity=candidate_capacity,
        max_live_candidates=max_live_candidates,
        receive_capacity=receive_capacity,
        bank_capacity=bank_capacity,
        resident_reserve=resident_reserve,
        shard_count=shard_count,
    )
    required = capacity_plan.required_capacity
    if required_capacity is not None:
        if (type(required_capacity) is not int
                or not 0 <= required_capacity <= required):
            raise ValueError('required_capacity must be within the checked capacity plan')
        required = required_capacity
    if not reserve_after_update and not force_request2:
        raise ValueError('reservation-free preflight requires an explicit request2 flush')
    # Pressure forces the selected dirty/clean jobs irrespective of the
    # periodic counter and dirty trigger. Keep both mesh votes and the
    # ordinary general path for overridden reserve and final flush.
    bounded_pressure = (_bounded_pressure_plan(capacity_plan, clean_ready_threshold)
                        and required_capacity is None
                        and not force_request2 and reserve_after_update
                        and not pin_write_buffer and not explicit_hbm_output
                        and canonical_bank_tail and compact_histograms)
    drain_dirty, drain_clean = _pressure_drains(bounded_pressure)
    # Compact callers can select from the winning scores directly. The
    # merge derives its staging span from bank and histogram widths. It
    # votes across the mesh before choosing a collective sequence, so one
    # oversized raw A/B prefix sends every rank through dense selection.
    cdf_policy = os.environ.get('TPUBS_EXPERIMENTAL_PRESSURE_CDF')
    use_score_cdf = (not explicit_hbm_output
                     and (compact_histograms if cdf_policy is None else cdf_policy == '1'))
    width = ((bins+127)//128)*128
    agree = make_s5_request_call(mesh,interpret=interpret)
    histogram_exchange = make_s5_histogram_call(
        mesh,width=width,interpret=interpret,
        explicit_hbm_output=explicit_hbm_output)

    def capacity_request(controls,capacity):
        available = pallas_stream3_has_writable_buffer(
            controls,capacity=capacity,required=required,interpret=interpret)
        def encode(fit,out):
            out[...] = jnp.where(jnp.arange(128)[None] == 0,
                jnp.where(fit[0,0] == 0,jnp.uint32(2),jnp.uint32(0)),jnp.uint32(0))
        return pl.pallas_call(encode,
            out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
            interpret=interpret,name='beam_stream3_pressure_request')(available)

    def validate(state,beam,terminal_stop):
        shards = state.controls.shape[0]
        if terminal_stop is None:
            terminal_stop = jnp.zeros((1,128),jnp.uint32)
        if (terminal_stop.shape != (1,128)
                or terminal_stop.dtype != jnp.uint32):
            raise ValueError('terminal_stop must be uint32 [1,128]')
        if (not 1 <= shards <= MAX_LOGICAL_SHARDS or state.a.ndim != 3
                or state.a.shape[:2] != (shards, 8)
                or state.b.shape != state.a.shape
                or state.controls.shape != (shards,8,128)
                or state.hist_a.shape != (2*shards,score_histogram_width(
                    bins=bins,bank_capacity=state.a.shape[2],compact=compact_histograms))
                or state.hist_b.shape != state.hist_a.shape
                or state.hist_active.shape != (1, histogram_version_width(2 * shards))
                or state.epoch.shape != (4,128)
                or state.threshold_a.shape != (2,128)
                or state.threshold_b.shape != (2,128)
                or state.threshold_active.shape != (1,128)
                or beam.shape != (2,128) or beam.dtype != jnp.uint32):
            raise ValueError('invalid Stream3 pressure state geometry')
        capacity = state.a.shape[2]
        capacity_plan.validate_bank(capacity, shard_count=shards)
        return terminal_stop,capacity

    def local_request(state,beam,terminal_stop=None,*,force=None,additional_fatal=None):
        terminal_stop,capacity = validate(state,beam,terminal_stop)
        if additional_fatal is None:
            additional_fatal = jnp.zeros((1,128),jnp.uint32)
        if additional_fatal.shape != (1,128) or additional_fatal.dtype != jnp.uint32:
            raise ValueError('additional fatal must be uint32 [1,128]')
        capacity_level = capacity_request(state.controls,capacity)
        if force is None:
            force = jnp.zeros((1,),jnp.uint32)
        periodic_level = pallas_s5_local_request(
            state.epoch,force,period=period,interpret=interpret)
        def combine_request(capacity_request,periodic_request,stop_control,fatal_control,out):
            pressure = (capacity_request[0,0] != 0) | (fatal_control[0,0] != 0)
            periodic = periodic_request[0,0] != 0
            stopped = stop_control[0,0] != 0
            level = (jnp.uint32(2) if force_request2 else
                     jnp.where(stopped,jnp.uint32(3),
                               jnp.where(pressure,jnp.uint32(2),
                                         jnp.where(periodic,jnp.uint32(1),
                                                   jnp.uint32(0)))))
            out[...] = jnp.where(jnp.arange(128)[None] == 0,
                                 level,jnp.uint32(0))
        local_request = pl.pallas_call(combine_request,
            out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
            interpret=interpret,name='beam_stream3_common_request')(
                capacity_level,periodic_level,terminal_stop,additional_fatal)
        return local_request

    def call(state,beam,terminal_stop=None,*,force=None,agreed_request=None):
        terminal_stop,capacity = validate(state,beam,terminal_stop)
        if agreed_request is None:
            common_request = agree(local_request(state,beam,terminal_stop,force=force))
        else:
            if agreed_request.shape != (1,128) or agreed_request.dtype != jnp.uint32:
                raise ValueError('agreed request must be uint32 [1,128]')
            common_request = agreed_request

        def admit(state):
            if not pin_write_buffer:
                return state,jnp.uint32(1),jnp.zeros((1,128),jnp.uint32)
            reserved,fit = pallas_stream3_reserve_writable_buffer(
                state.controls,capacity=capacity,required=required,
                interpret=interpret)
            return state._replace(controls=reserved),fit[0,0],jnp.zeros((1,128),jnp.uint32)

        def periodic_update(state):
            prior = _capture_threshold_prior(
                state.threshold_a,state.threshold_b,state.threshold_active,
                interpret=interpret)
            if compact_histograms and not explicit_hbm_output:
                candidate = compact_periodic_threshold(
                    state.hist_a,state.hist_b,state.hist_active,beam,prior,bins=bins,
                    axis_name='core' if ranks > 1 else None)
            else:
                if compact_histograms:
                    local_hist = conservative_score_prefix_histogram(
                        state.hist_a,state.hist_b,state.hist_active,bins=bins)
                else:
                    local_hist = pallas_conservative_union_histogram(
                        state.hist_a,state.hist_b,state.hist_active,interpret=interpret)
                candidate = pallas_periodic_threshold(
                    histogram_exchange(local_hist),beam,prior,bins=bins,interpret=interpret)
            a,b,active = pallas_publish_periodic_threshold(
                state.threshold_a,state.threshold_b,state.threshold_active,
                candidate,interpret=interpret)
            epoch = pallas_s5_complete_epoch(
                state.epoch,jnp.ones((1,),jnp.uint32),interpret=interpret)
            updated_state = state._replace(
                threshold_a=a,threshold_b=b,threshold_active=active,epoch=epoch)
            return admit(updated_state)

        def restore_selector(drained, previous):
            if pin_write_buffer:
                return drained
            return drained._replace(controls=drained.controls.at[:,6,0].set(
                previous.controls[:,6,0]))

        def pressure(state):
            old_threshold = _capture_threshold(
                state.threshold_a,state.threshold_b,state.threshold_active,
                interpret=interpret)
            dirty_state,dirty_error = drain_dirty(
                state,old_threshold,bins=bins,
                clean_ready_threshold=clean_ready_threshold,
                dirty_trigger=dirty_trigger,mode='dirty',compact_histograms=compact_histograms,
                canonical_bank_tail=canonical_bank_tail,ordinal_domain=ordinal_domain,
                interpret=interpret)
            dirty_state = restore_selector(dirty_state,state)
            common_dirty_error = agree(dirty_error)

            def exact_update(_):
                if use_score_cdf:
                    previous = _capture_threshold_prior(
                        dirty_state.threshold_a,dirty_state.threshold_b,
                        dirty_state.threshold_active,interpret=interpret)
                    score_cutoff, common_exact_error = distributed_bank_union_threshold(
                        dirty_state.a, dirty_state.b, dirty_state.controls, beam, previous,
                        bins=bins, ranks=ranks, agree=agree, interpret=interpret)
                else:
                    local_hist,exact_error = pallas_exact_bank_union_histogram(
                        dirty_state.a,dirty_state.b,dirty_state.controls,
                        bins=bins,interpret=interpret,strict_sorted=True)
                    common_exact_error = agree(exact_error)

                def publish(_):
                    if use_score_cdf:
                        candidate = score_cutoff
                    else:
                        prior = _capture_threshold_prior(
                            dirty_state.threshold_a,dirty_state.threshold_b,
                            dirty_state.threshold_active,interpret=interpret)
                        if explicit_hbm_output:
                            candidate = pallas_periodic_threshold(
                                histogram_exchange(local_hist),beam,prior,bins=bins,interpret=interpret)
                        else:
                            candidate = distributed_exact_threshold(
                                local_hist,beam,prior,bins=bins,ranks=ranks)
                    a,b,active = pallas_publish_periodic_threshold(
                        dirty_state.threshold_a,dirty_state.threshold_b,
                        dirty_state.threshold_active,candidate,interpret=interpret)
                    published_state = dirty_state._replace(
                        threshold_a=a,threshold_b=b,threshold_active=active)
                    next_threshold = _capture_threshold(a,b,active,interpret=interpret)
                    # The common strict-order check above covered these exact
                    # A/B rows and lengths. Only threshold fields changed.
                    clean_state,clean_error = drain_clean(
                        published_state,next_threshold,bins=bins,
                        clean_ready_threshold=clean_ready_threshold,
                        dirty_trigger=dirty_trigger,mode='clean',
                        compact_histograms=compact_histograms,canonical_bank_tail=canonical_bank_tail,
                        interpret=interpret)
                    clean_state = restore_selector(clean_state,published_state)
                    common_clean_error = agree(clean_error)

                    def recheck(_):
                        epoch = pallas_s5_complete_epoch(
                            clean_state.epoch,jnp.ones((1,),jnp.uint32),
                            interpret=interpret)
                        threshold_state = clean_state._replace(epoch=epoch)
                        if not reserve_after_update:
                            return (threshold_state,jnp.uint32(0),
                                    jnp.zeros((1,128),jnp.uint32))
                        retry_request = capacity_request(threshold_state.controls,capacity)
                        common_retry = agree(retry_request)
                        def failed(_):
                            failed_state,error = _mark_fatal(threshold_state,interpret=interpret)
                            return failed_state,jnp.uint32(0),error
                        return jax.lax.cond(common_retry[0,0] == 0,
                                            lambda _: admit(threshold_state),failed,None)

                    def failed_clean(_):
                        failed_state,error = _mark_fatal(clean_state,interpret=interpret)
                        return failed_state,jnp.uint32(0),error
                    return jax.lax.cond(common_clean_error[0,0] == 0,
                                        recheck,failed_clean,None)

                def failed_exact(_):
                    failed_state,error = _mark_fatal(dirty_state,interpret=interpret)
                    return failed_state,jnp.uint32(0),error
                return jax.lax.cond(common_exact_error[0,0] == 0,
                                    publish,failed_exact,None)

            def failed_dirty(_):
                failed_state,error = _mark_fatal(dirty_state,interpret=interpret)
                return failed_state,jnp.uint32(0),error
            return jax.lax.cond(common_dirty_error[0,0] == 0,
                                exact_update,failed_dirty,None)

        request = common_request[0,0]
        no_error = jnp.zeros((1,128),jnp.uint32)
        not_admitted = jnp.uint32(0)

        def pressure_pending(carry):
            pending, _, _, _ = carry
            return pending

        def run_pressure(carry):
            _, current, _, _ = carry
            return jnp.bool_(False), *pressure(current)

        # All ranks enter zero or one pressure iteration together. Keep the
        # banks and histogram arenas out of the normal request branches.
        _, resident, admitted, error = jax.lax.while_loop(
            pressure_pending,run_pressure,
            (request == 2,state,not_admitted,no_error))

        def small_state(updated,fit,fatal):
            return (updated.controls,updated.epoch,updated.threshold_a,
                    updated.threshold_b,updated.threshold_active,fit,fatal)

        def terminal_exit():
            # Keep the caller's ordinary all-rank empty round on common stop.
            return small_state(resident,not_admitted,no_error)

        controls,epoch,ta,tb,active,admitted,error = jax.lax.switch(
            request.astype(jnp.int32),
            (lambda: small_state(*admit(resident)),
             lambda: small_state(*periodic_update(resident)),
             lambda: small_state(resident,admitted,error),
             terminal_exit))
        updated = resident._replace(controls=controls,epoch=epoch,
                                     threshold_a=ta,threshold_b=tb,
                                     threshold_active=active)
        return updated,admitted,error
    call.local_request = local_request
    return call
