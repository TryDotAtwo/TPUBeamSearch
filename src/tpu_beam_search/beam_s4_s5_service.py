"""Service resident S4 siblings in shard order before the common S5 epoch."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .beam_external_sort import pallas_external_stream4_dedup_batch
from .beam_histogram_snapshot import histogram_version_width
from .beam_s4_commit import make_s4_record_preparer, s4_batch_merge_widths, switch_s4_sort_width
from .beam_s4_histogram import compact_score_histogram, score_histogram_width
from .beam_s4_merge import (
    _compact_bands, clean_prefix_is_sorted, merge_sorted_dirty_batch, sort_s4_batch,
)
from .beam_s4_ready import s4_ready_choices
from .beam_s4_service import claim_s4_job, commit_s4_job
from .beam_s5_epoch import make_s5_epoch_call
from .beam_s5_request import make_s5_request_call
from .beam_stream3_capacity import MAX_LOGICAL_SHARDS


# Native paired S4 and a full eight-v5e depth accept T512 at the 1M bank.
# Smaller bank profiles retain their measured T128 path.
_ORDINARY_PACKED_S4_SORT_TILE_CANDIDATES = 512
_ORDINARY_PACKED_S4_DIRECT_RECONSTRUCTION = False


def _writeback_s4_shards(a, b, hist_a, hist_b, records, histograms, transfers, *,
                         canonical_bank_tail, compact_histograms, interpret,
                         packed_staging=False, filter_in_place=False):
    """Install completed siblings and histogram versions in disjoint shards."""
    bank_width = records.shape[-1]
    job_count, descriptor_rows, _ = transfers.shape
    if filter_in_place and not (
            canonical_bank_tail and compact_histograms and packed_staging
            and job_count == 1 and descriptor_rows == 7
            and records.shape == (1, 1, bank_width) and records.dtype == jnp.int32
            and bank_width % 1024 == 0 and bank_width <= a.shape[-1]):
        raise ValueError('in-place S4 filter requires one bounded ordered job')
    hist_width = histograms.shape[-1] - (
        128 * (job_count if packed_staging else 1) if compact_histograms else 0)
    bank_tile_width = min(1024, bank_width)
    hist_tile_width = min(4096, hist_width)

    def writeback(_a, _b, _ha, _hb, banks, histograms, descriptor, ao, bo, hao, hbo,
                  bank_tile, hist_tile, count_tile, sem, *filter_tiles):
        job = pl.program_id(0)
        shard, slot, version, live, enabled = (
            descriptor[i, 0].astype(jnp.int32) for i in range(5))
        if packed_staging:
            bank = banks.at[:, :, :]
            hist = histograms.at[0, :, :]
            source_tile = descriptor[5, 0].astype(jnp.int32)
            count_start = (hist_width // 128 + job) * 128
        else:
            bank = banks.at[pl.ds(job, 1), :, :]
            hist = histograms.at[job, :, :]
            count_start = hist_width

        def copy(source, target):
            dma = pltpu.make_async_copy(source, target, sem)
            dma.start()
            dma.wait()

        def copy_tiles(source, target, scratch, width, end):
            bulk = end // width

            def copy_at(index, tile, tile_width):
                column = index * tile_width
                # Mosaic needs visible tile divisibility after a descriptor load.
                source_column = ((source_tile + index * (tile_width // 128)) * 128
                                 if packed_staging else column)
                copy(source.at[..., pl.ds(source_column, tile_width)], tile)
                copy(tile, target.at[..., pl.ds(column, tile_width)])

            jax.lax.fori_loop(0, bulk, lambda i, _: copy_at(i, scratch, width), None)
            if width > 128:
                jax.lax.fori_loop(bulk * (width // 128), end // 128,
                    lambda i, _: copy_at(i, scratch.at[..., :128], 128), None)

        @pl.when(enabled != 0)
        def install():
            # A canonical bank retains neutral padding beyond the previous
            # and new live spans. Other callers can supply arbitrary tails.
            bank_end = ((live + 127) // 128) * 128 if canonical_bank_tail else bank_width

            def install_bank(out):
                if filter_in_place:
                    # Here banks carries only per-tile source ordinals. The
                    # aliased output still holds the strictly ordered records.
                    kept = descriptor[6, 0].astype(jnp.int32)

                    @pl.when(kept != live)
                    def filter_row():
                        _compact_bands(out, banks, out, bank_tile, filter_tiles[0],
                                       filter_tiles[1], sem, row=shard, order_row=job,
                                       input_end=jnp.where(kept == 0, 0, live),
                                       clear_end=bank_end)
                    return
                target = out.at[pl.ds(shard, 1), :, :]
                copy_tiles(bank, target, bank_tile, bank_tile_width, bank_end)

            jax.lax.cond(slot == 0, lambda: install_bank(ao), lambda: install_bank(bo))

            def install_hist(out):
                target = out.at[pl.ds(2 * shard + slot, 1), :]
                hist_end = hist_width
                if compact_histograms:
                    copy(hist.at[:, pl.ds(count_start, 128)], count_tile)
                    retained = jnp.minimum(count_tile[0, 0], a.shape[-1]).astype(jnp.int32)
                    hist_end = ((retained + 127) // 128) * 128
                copy_tiles(hist, target, hist_tile, hist_tile_width, hist_end)
                if compact_histograms:
                    copy(count_tile, target.at[:, hist_a.shape[-1] - 128:])

            jax.lax.cond(version == 0, lambda: install_hist(hao), lambda: install_hist(hbo))

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    descriptor = pl.BlockSpec((None, descriptor_rows, 128), lambda job: (job, 0, 0))
    # Keep both aliased histogram results in HBM across batched S4 jobs.
    # At K1M on v5e, default result memory lost active score counts even
    # though the bank records were intact. BlockSpec alone did not preserve
    # those counts across the enclosing S4 loop.
    histogram_type = pltpu.HBM if packed_staging and compact_histograms else jax.ShapeDtypeStruct
    output_shapes = (jax.ShapeDtypeStruct(a.shape, a.dtype),
                     jax.ShapeDtypeStruct(b.shape, b.dtype),
                     histogram_type(hist_a.shape, hist_a.dtype),
                     histogram_type(hist_b.shape, hist_b.dtype))
    filter_scratch = ((pltpu.VMEM((1, 1, bank_tile_width), jnp.int32),
                       pltpu.VMEM((1, 8, bank_tile_width), jnp.uint32))
                      if filter_in_place else ())
    return pl.pallas_call(writeback,
        out_shape=output_shapes,
        in_specs=(hbm,) * 6 + (descriptor,), out_specs=(hbm,) * 4, grid=(job_count,),
        input_output_aliases={0: 0, 1: 1, 2: 2, 3: 3},
        scratch_shapes=(pltpu.VMEM((1, 8, bank_tile_width), jnp.uint32),
                        pltpu.VMEM((1, hist_tile_width), jnp.uint32),
                        pltpu.VMEM((1, 128), jnp.uint32), pltpu.SemaphoreType.DMA,
                        *filter_scratch),
        interpret=interpret, name=('beam_s4_ordered_filter_writeback' if filter_in_place
                                   else 'beam_s4_shard_writeback'))(
            a, b, hist_a, hist_b, records, histograms, transfers)


def _prepare_s4_batch_updates(controls, versions, epoch, shards, slots, write,
                              records, unique, old_live, *, bins):
    histogram = jax.vmap(lambda words, count: compact_score_histogram(words, count, bins=bins))(
        records, unique[:, :, 0])
    rows = 2 * shards + slots
    version = (versions[0, rows] & jnp.uint32(1)) ^ jnp.uint32(1)
    live = jnp.maximum(old_live, unique[:, 0, 0])
    transfer_words = jnp.stack((shards, slots, version, live, jnp.ones_like(live)), axis=1)
    transfers = jnp.pad(transfer_words.astype(jnp.uint32)[:, :, None], ((0, 0), (0, 0), (0, 127)))
    versions = versions.at[0, rows].set(version, unique_indices=True)
    controls = controls.at[shards, slots, 0].set(unique[:, 0, 0], unique_indices=True)
    controls = controls.at[shards, slots + 2, 0].set(0, unique_indices=True)
    controls = controls.at[shards, slots + 4, 0].set(0, unique_indices=True)
    controls = controls.at[shards, 6, 0].set(write, unique_indices=True)
    return histogram, transfers, controls, versions, epoch.at[0, 0].add(shards.size)


def _prepare_s4_merge_batch(records, clean, dirty, threshold, *, dirty_width, interpret):
    offsets = clean.astype(jnp.int32)[:, None] + jnp.arange(dirty_width, dtype=jnp.int32)
    dirty_rows = jnp.take_along_axis(records, offsets[:, None], axis=2, mode='clip')
    dirty_rows, dirty_unique = pallas_external_stream4_dedup_batch(
        dirty_rows, dirty, threshold, interpret=interpret)
    return merge_sorted_dirty_batch(
        records, clean, threshold[0], dirty_rows, dirty_unique[:, 0, 0], interpret=interpret)


def _prepare_single_resident_s4(a, b, shard, slot, clean, count, threshold, *, bins,
                                interpret):
    capacity = a.shape[2]
    prepare = make_s4_record_preparer(bins=bins, compact_histograms=True, interpret=interpret,
        pack_wide_provenance=True, native_merge_32k=capacity == 131072,
        packed_sort_tile_candidates=(
            _ORDINARY_PACKED_S4_SORT_TILE_CANDIDATES if capacity >= 1048576 else 128),
        direct_packed_reconstruction=_ORDINARY_PACKED_S4_DIRECT_RECONSTRUCTION)

    def for_width(width, dirty_width):
        def run():
            zero = jnp.int32(0)
            shard_a = jax.lax.dynamic_slice(a, (shard, zero, zero), (1, 8, width))[0]
            shard_b = jax.lax.dynamic_slice(b, (shard, zero, zero), (1, 8, width))[0]
            words = jax.lax.select(slot == 0, shard_a, shard_b)

            def prepare_default():
                return prepare(words, count, clean, threshold, dirty_width=dirty_width)

            if capacity in (65536, 131072) and width == 16384:
                dirty = count - clean

                def prepare_native():
                    with jax.named_scope('s4_single_native_16k'):
                        ordered, sizes = sort_s4_batch(
                            words[None], clean[None], dirty, threshold,
                            eight_rank_routes=capacity == 131072,
                            ordinal_sort=capacity == 131072)
                        histogram = compact_score_histogram(ordered[0], sizes[0, :, 0], bins=bins)
                        return ordered[0], histogram, sizes[0]

                if capacity == 131072:
                    # This profile also spends full 16K networks on fresh
                    # siblings. Use one native sort for the entire live span.
                    records, histogram, unique = prepare_native()
                else:
                    use_native = (clean != 0) & (dirty[0] != 0) & (dirty[0] <= dirty_width)
                    records, histogram, unique = jax.lax.cond(use_native, prepare_native,
                                                              prepare_default)
            else:
                records, histogram, unique = prepare_default()
            # The shared writer reads only complete live tiles from this span.
            # Its histogram count still lives at the physical bank offset.
            if width < capacity:
                records = jnp.pad(records, ((0, 0), (0, capacity - width)))
                keys = jnp.pad(histogram[:, :width], ((0, 0), (0, capacity - width)))
                histogram = jnp.concatenate((keys, histogram[:, width:]), axis=1)
            return records, histogram, unique
        return run

    with jax.named_scope('s4_single_prepare'):
        return switch_s4_sort_width(capacity, count, for_width)


def make_s4_s5_service_call(mesh, *, bins, period, clean_ready_threshold,
                            dirty_trigger, force_dirty=False, force_clean=False,
                            receive_reserve=0, defer_threshold_to_admission=False,
                            canonical_bank_tail=False, compact_histograms=False, interpret=False,
                            explicit_hbm_output=False):
    """Service rank-local banks while preserving shard and epoch order.

    The resident entry carries the original banks and committed histogram rows.
    A claimed job updates one physical sibling. All ranks agree on fatal status,
    including ranks with no local jobs. Bank outputs remain private to the
    round until the depth driver accepts publication. In the multi-rank round,
    the next admission owns the threshold request and sees these completed jobs.
    """
    agree = make_s5_request_call(mesh, interpret=interpret)
    s5 = None if defer_threshold_to_admission else make_s5_epoch_call(
        mesh, bins=bins, period=period, interpret=interpret,
        explicit_hbm_output=explicit_hbm_output,compact_histograms=compact_histograms)

    def resident(a, b, controls, hist_a, hist_b, versions, epoch, slots, beam, force,
                 *, admitted=None, preclaimed=None):
        shards = a.shape[0]
        version_width = histogram_version_width(2 * shards)
        if (not 1 <= shards <= MAX_LOGICAL_SHARDS or a.ndim != 3 or a.shape[1] != 8
                or b.shape != a.shape or controls.shape != (shards, 8, 128)
                or hist_a.shape != (2 * shards, score_histogram_width(
                    bins=bins,bank_capacity=a.shape[2],compact=compact_histograms))
                or hist_b.shape != hist_a.shape
                or versions.shape != (1, version_width) or epoch.shape != (4, 128)
                or any(x.dtype != jnp.uint32 for x in
                       (a, b, controls, hist_a, hist_b, versions, epoch))):
            raise ValueError('invalid resident S4 state')
        threshold_slot = jnp.where(slots[2][0, 0] == 0, slots[0], slots[1])
        threshold = jnp.where(threshold_slot[1, 0] != 0,
                              threshold_slot[0, 0], jnp.uint32(0xffffffff))[None]
        if preclaimed is None:
            ready, selected, next_write = s4_ready_choices(
                controls, capacity=a.shape[2], clean_ready_threshold=clean_ready_threshold,
                dirty_trigger=dirty_trigger, receive_reserve=receive_reserve,
                force_dirty=force_dirty, force_clean=force_clean)
        else:
            # S3 already installed the prospective busy flag and write
            # selector. Complete that job without inspecting new peer rows.
            if preclaimed.shape != (shards,) or preclaimed.dtype != jnp.uint32:
                raise ValueError('invalid S3 S4-claim vector')
            ready = preclaimed != 0
            selected = jnp.maximum(preclaimed, jnp.uint32(1)) - jnp.uint32(1)
            next_write = controls[:, 6, 0]

        def prepare_shard(carry, shard):
            a, b, controls, hist_a, hist_b, versions, epoch, fatal = carry
            pair = jax.lax.dynamic_index_in_dim(controls, shard, axis=0, keepdims=False)
            pair = pair.at[7, 0].set(fatal.astype(jnp.uint32))
            if preclaimed is None:
                claimed, job = claim_s4_job(
                    pair, epoch, capacity=a.shape[2],
                    clean_ready_threshold=clean_ready_threshold, dirty_trigger=dirty_trigger,
                    force_dirty=force_dirty, force_clean=force_clean,
                    receive_reserve=receive_reserve, interpret=interpret)
            else:
                sibling = selected[shard]
                full = epoch[0, 0] == jnp.uint32(0xffffffff)
                claimed = pair.at[7, 0].set(full.astype(jnp.uint32))
                claimed = claimed.at[4 + sibling, 0].set((~full).astype(jnp.uint32))
                job = jnp.zeros((2, 128), jnp.uint32).at[:, 0].set(jnp.stack((
                    (~full).astype(jnp.uint32), jnp.where(full, jnp.uint32(0), sibling))))

            slot = job[1, 0].astype(jnp.int32)
            row = 2 * shard + slot
            enabled = job[0, 0] != 0

            def prepare_compact():
                clean = claimed[slot, 0]
                count = (clean + claimed[slot + 2, 0])[None]
                records, histogram, unique = _prepare_single_resident_s4(
                    a, b, shard, slot, clean, count, threshold, bins=bins,
                    interpret=interpret)
                retained = unique[0, 0]
                pair = (claimed.at[slot, 0].set(retained)
                        .at[slot + 2, 0].set(0)
                        .at[slot + 4, 0].set(0))
                version = (versions[0, row] & jnp.uint32(1)) ^ jnp.uint32(1)
                return (records, histogram, pair, version, epoch.at[0, 0].add(1),
                        jnp.maximum(count[0], retained))

            def commit_private():
                # A conditional can sink the shard slice after the branch and
                # copy an entire bank arena to select one sibling.
                shard_a = jax.lax.dynamic_index_in_dim(a, shard, axis=0, keepdims=False)
                shard_b = jax.lax.dynamic_index_in_dim(b, shard, axis=0, keepdims=False)
                records = jax.lax.select(slot == 0, shard_a, shard_b)
                records, ha, hb, pair, version, next_epoch = commit_s4_job(
                    records, jax.lax.dynamic_slice_in_dim(hist_a, row, 1, axis=0),
                    jax.lax.dynamic_slice_in_dim(hist_b, row, 1, axis=0),
                    claimed, versions[0, row], epoch, slot, threshold,
                    bins=bins, canonical_bank_tail=canonical_bank_tail,
                    compact_histograms=compact_histograms,interpret=interpret)
                histogram = jax.lax.cond(version == 0, lambda: ha, lambda: hb)
                live = jnp.maximum(claimed[slot, 0] + claimed[slot + 2, 0], pair[slot, 0])
                return records, histogram, pair, version, next_epoch, live

            def skip():
                return (jnp.zeros(a.shape[1:], jnp.uint32),
                        jnp.zeros((1, hist_a.shape[1]), jnp.uint32),
                        claimed, versions[0, row], epoch, jnp.uint32(0))

            # Only private selected-sibling results cross this branch. Carry
            # the resident arrays directly to the aliased writeback.
            run = prepare_compact if canonical_bank_tail and compact_histograms else commit_private
            records, histogram, pair, version, epoch, live = jax.lax.cond(enabled, run, skip)
            transfer = jnp.zeros((5, 128), jnp.uint32).at[:, 0].set(jnp.stack((
                shard.astype(jnp.uint32), slot.astype(jnp.uint32), version, live,
                enabled.astype(jnp.uint32))))
            versions = versions.at[0, row].set(version)
            controls = jax.lax.dynamic_update_slice_in_dim(controls, pair[None], shard, axis=0)
            return ((records[None], histogram[None], transfer[None]),
                    (controls, versions, epoch, pair[7, 0] != 0), job)

        def commit_prepared(values, writes, updates, *, packed_staging=False):
            bank_a, bank_b, _, histogram_a, histogram_b, _, _, _ = values
            controls, versions, epoch, fatal = updates
            bank_a, bank_b, histogram_a, histogram_b = _writeback_s4_shards(
                bank_a, bank_b, histogram_a, histogram_b, *writes,
                canonical_bank_tail=canonical_bank_tail, compact_histograms=compact_histograms,
                interpret=interpret, packed_staging=packed_staging)
            return bank_a, bank_b, controls, histogram_a, histogram_b, versions, epoch, fatal

        initial = (a, b, controls, hist_a, hist_b, versions, epoch,
                   jnp.any(controls[:, 7, 0] != 0))
        empty_jobs = jnp.zeros((shards, 2, 128), jnp.uint32)

        if admitted is not None:
            ready &= admitted
        ready_count = jnp.sum(ready, dtype=jnp.int32)
        ready_shards = jnp.nonzero(ready, size=shards)[0].astype(jnp.int32)

        # Keep shard order so the epoch limit commits the same prefix.
        def pending(carry):
            index, values, _ = carry
            return (index < ready_count) & ~values[-1]

        def service_one(carry):
            index, values, jobs = carry
            shard = ready_shards[index]
            writes, updates, job = prepare_shard(values, shard)
            jobs = jax.lax.dynamic_update_slice_in_dim(jobs, job[None], shard, axis=0)
            return index + 1, commit_prepared(values, writes, updates), jobs

        batch_size = 4
        # Stage a bounded prefix rather than four full resident siblings.
        batch_widths = s4_batch_merge_widths(a.shape[2])
        service_ready = service_one
        if (canonical_bank_tail and compact_histograms and shards >= batch_size
                and len(batch_widths) >= 2):
            dirty_width, width = batch_widths
            capacity = a.shape[2]
            stage_width = max(capacity, batch_size * width)

            def stage_writes(records, histograms, transfers):
                count, _, span = records.shape
                used_width = count * span
                # Each prepared sibling occupies one aligned range in every
                # record plane. Keep histogram count tiles outside those ranges.
                records = records.transpose(1, 0, 2).reshape(1, 8, used_width)
                records = jnp.pad(records, ((0, 0), (0, 0), (0, stage_width - used_width)))
                keys = histograms[..., :span].reshape(1, 1, used_width)
                keys = jnp.pad(keys, ((0, 0), (0, 0), (0, stage_width - used_width)))
                counts = histograms[..., span:].reshape(1, 1, count * 128)
                counts = jnp.pad(counts, ((0, 0), (0, 0), (0, (batch_size - count) * 128)))
                histograms = jnp.concatenate((keys, counts), axis=2)
                offsets = (jnp.arange(count, dtype=jnp.uint32) * (span // 128))[:, None, None]
                offsets = jnp.pad(offsets, ((0, 0), (0, 0), (0, 127)))
                transfers = jnp.concatenate((transfers, offsets), axis=1)
                transfers = jnp.pad(transfers, ((0, batch_size - count), (0, 0), (0, 0)))
                return records, histograms, transfers

            @jax.jit
            def prepare_one(index, values, jobs):
                shard = ready_shards[index]
                writes, updates, job = prepare_shard(values, shard)
                jobs = jax.lax.dynamic_update_slice_in_dim(jobs, job[None], shard, axis=0)
                return index + 1, stage_writes(*writes), updates, jobs

            def service_ready(carry):
                index, values, jobs = carry
                bank_a, bank_b, current, _, _, versions, completed, fatal = values

                def try_group(count, fallback, *, allow_fresh):
                    group = jax.lax.dynamic_slice_in_dim(ready_shards, index, count)
                    siblings = selected[group].astype(jnp.int32)
                    clean = current[group, siblings, 0]
                    dirty = current[group, siblings + 2, 0]
                    live = clean + dirty
                    can_merge = jnp.all((live > dirty_width) & (live <= width)
                                        & (clean != 0) & (dirty != 0) & (dirty <= dirty_width))
                    fresh = allow_fresh & jnp.all((clean == 0) & (dirty > dirty_width // 2)
                                                  & (dirty <= dirty_width))
                    can_commit = ((ready_count - index >= count) & (can_merge | fresh)
                                  & (completed[0, 0] <= jnp.uint32(0xffffffff - count)))

                    def select_records(span):
                        return jnp.where(siblings[:, None, None] == 0,
                                         bank_a[group, :, :span], bank_b[group, :, :span])

                    def finish(records, unique, old_live):
                        histogram, transfers, controls, updated_versions, epoch = (
                            _prepare_s4_batch_updates(current, versions, completed, group, siblings,
                                next_write[group], records, unique, old_live, bins=bins))
                        claimed = jobs.at[group, 0, 0].set(1, unique_indices=True)
                        claimed = claimed.at[group, 1, 0].set(siblings.astype(jnp.uint32),
                                                               unique_indices=True)
                        return (index + count, stage_writes(records, histogram, transfers),
                                (controls, updated_versions, epoch, fatal), claimed)

                    def sort_fresh():
                        with jax.named_scope('s4_fresh_batch'):
                            records = select_records(dirty_width)
                            if records.shape == (4, 8, 8192) and not interpret:
                                records, unique = sort_s4_batch(records, clean, dirty, threshold)
                            else:
                                records, unique = pallas_external_stream4_dedup_batch(
                                    records, dirty, threshold, interpret=interpret)
                            return finish(records, unique, dirty)

                    def try_merge():
                        records = select_records(width)
                        ordered = jnp.all(jax.vmap(clean_prefix_is_sorted)(records, clean))

                        def prepare_merge():
                            if width == 16384 and not interpret:
                                padding = batch_size - count
                                # Empty sort lanes reuse the native four-job kernel. Only real
                                # shards get write descriptors or an epoch increment.
                                with jax.named_scope(f's4_native_merge_{count}'):
                                    merged, unique = sort_s4_batch(
                                        jnp.pad(records, ((0, padding), (0, 0), (0, 0))),
                                        jnp.pad(clean, (0, padding)), jnp.pad(dirty, (0, padding)),
                                        threshold)
                                return finish(merged[:count], unique[:count], live)
                            merged, unique = _prepare_s4_merge_batch(
                                records, clean, dirty, threshold, dirty_width=dirty_width,
                                interpret=interpret)
                            return finish(merged, unique, live)

                        return jax.lax.cond(
                            ordered, prepare_merge, lambda: prepare_one(index, values, jobs))

                    def prepare():
                        return jax.lax.cond(fresh, sort_fresh, try_merge) if allow_fresh else try_merge()

                    return jax.lax.cond(can_commit, prepare, fallback)

                def fallback_to_pair():
                    return try_group(2, lambda: prepare_one(index, values, jobs), allow_fresh=False)

                # Keep the four aliased arenas out of conditional results.
                # An arena returned by both arms can incur a full HBM copy.
                index, writes, updates, jobs = try_group(batch_size, fallback_to_pair, allow_fresh=True)
                return index, commit_prepared(values, writes, updates, packed_staging=True), jobs

        _, values, jobs = jax.lax.while_loop(
            pending, service_ready, (jnp.int32(0), initial, empty_jobs))
        a, b, controls, hist_a, hist_b, versions, epoch, fatal = values
        versions = jnp.where(jnp.arange(version_width)[None] < 2 * shards, versions, jnp.uint32(0))
        local_error = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(fatal.astype(jnp.uint32))
        common_error = agree(local_error)

        if s5 is not None:
            def publish(_):
                next_a, next_b, next_active, next_epoch = s5(
                    hist_a, hist_b, versions, *slots, beam, epoch, force)
                return (next_a, next_b, next_active), next_epoch

            publish_allowed = common_error[0, 0] == 0
            if admitted is not None:
                publish_allowed &= admitted
            slots, epoch = jax.lax.cond(publish_allowed, publish,
                                       lambda _: (slots, epoch), None)
        controls = controls.at[:, 7, 0].set((common_error[0, 0] != 0).astype(jnp.uint32))
        return a, b, controls, hist_a, hist_b, versions, epoch, slots, common_error, jobs

    def call(pairs, epoch, slots, beam, force):
        pairs = tuple(pairs)
        if not 1 <= len(pairs) <= MAX_LOGICAL_SHARDS:
            raise ValueError(f'one to {MAX_LOGICAL_SHARDS} logical S4 pairs required')
        a, b, controls, hist_a, hist_b, versions = zip(*pairs, strict=True)
        active = jnp.concatenate(tuple(version[:, :2] for version in versions), axis=1)
        active = jnp.pad(active, ((0, 0), (0, histogram_version_width(active.shape[1]) - active.shape[1])))
        a, b, controls, hist_a, hist_b, active, epoch, slots, error, jobs = resident(
            jnp.stack(a), jnp.stack(b), jnp.stack(controls),
            jnp.concatenate(tuple(row for pair in hist_a for row in pair)),
            jnp.concatenate(tuple(row for pair in hist_b for row in pair)),
            active, epoch, slots, beam, force)
        result = tuple(
            (a[shard], b[shard], controls[shard],
             (hist_a[row:row + 1], hist_a[row + 1:row + 2]),
             (hist_b[row:row + 1], hist_b[row + 1:row + 2]),
             versions[shard].at[:, :2].set(active[:, row:row + 2]))
            for shard, row in enumerate(range(0, 2 * len(pairs), 2)))
        return result, epoch, slots, error, tuple(jobs)

    call.resident = resident
    return call
