"""One physical S4 buffer commit: records, histogram, then release control."""
from functools import partial

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .beam_s4_histogram import compact_score_histogram, pallas_score_histogram
from .beam_s4_merge import clean_prefix_is_sorted, merge_sorted_dirty, plan_s4_ordinals, sort_s4_batch


# Preserve the existing large-span packed path and its bounded passes.
WIDE_PACKED_SORT_START = 524288


def s4_sort_widths(capacity):
    span_base = min(capacity, 32768)
    # Keep the accepted 1M body available when a larger bank has only a
    # bounded live prefix. Existing <=1M width lists remain unchanged.
    wider = tuple(1 << exponent for exponent in range(20, capacity.bit_length() - 1))
    return tuple(dict.fromkeys((*(max(128, span_base // divisor)
                                  for divisor in (32, 8, 4, 2, 1)), *wider, capacity)))


def s4_batch_merge_widths(capacity):
    """Dirty-sort and merge spans for a bounded batch of resident shards."""
    limit = min(16384, capacity // 2)
    return tuple(width for width in s4_sort_widths(capacity) if width <= limit)[-2:]


def switch_s4_sort_width(capacity, count, branch_for_width, *args):
    """Run the smallest static S4 sort shape that covers the live prefix."""
    widths = s4_sort_widths(capacity)
    # Added resident spans must not become equally large dirty-sort slabs.
    dirty_widths = tuple(min(width, 32768) for width in widths[:1] + widths[:-1])
    branch = jnp.sum(count[0] > jnp.asarray(widths[:-1], jnp.uint32), dtype=jnp.int32)
    branches = tuple(branch_for_width(width, dirty_width)
                     for width, dirty_width in zip(widths, dirty_widths, strict=True))
    return lax.switch(branch, branches, *args)


def make_s4_winner_selector(*, interpret, packed_sort_tile_candidates=128,
                            direct_packed_reconstruction=False, ordinal_domain=None, bins=None):
    from .beam_external_sort import pallas_external_stream4_dedup

    # Share the traced sort across full and dirty-only jobs of the same width.
    sort_records = jax.jit(partial(
        pallas_external_stream4_dedup,
        packed_sort_tile_candidates=packed_sort_tile_candidates,
        direct_packed_reconstruction=direct_packed_reconstruction),
        static_argnames=('interpret', 'pack_wide_provenance'))
    if ordinal_domain is not None:
        ranks, moves, parents = ordinal_domain
        wide = sort_records

        # A pressure drain can sort only a dirty run before merging with
        # certified clean rows. Use the ordinal bits of that run, not the
        # physical bank. Out-of-domain rows and hash inversions still retry
        # the complete comparator in sort_s4_batch.
        @partial(jax.jit, static_argnames=('interpret', 'pack_wide_provenance'))
        def sort_records(words, count, cutoff, *, interpret, pack_wide_provenance=False):
            span = words.shape[1]
            layout = (plan_s4_ordinals(span, bins=bins, ranks=ranks, moves=moves, parents=parents)
                      if span < WIDE_PACKED_SORT_START else None)
            if layout is None:
                return wide(words, count, cutoff, interpret=interpret,
                            pack_wide_provenance=pack_wide_provenance)
            with jax.named_scope(f's4_drain_native_{span // 1024}k'):
                rows, sizes = sort_s4_batch(
                    words[None], jnp.zeros_like(count), count, cutoff,
                    eight_rank_routes=layout.rank_bits > 2, ordinal_layout=layout)
                return rows[0], sizes[0]

    return partial(_select_s4_winners, sort_records=sort_records, interpret=interpret)


def _select_s4_winners(words, count, clean_count, cutoff, *, dirty_width,
                       sort_records, interpret, pack_wide_provenance=False,
                       native_merge_32k=False):
    """Prepare exact winner records without updating any resident buffers."""
    width = words.shape[1]
    dirty_count = count[0] - clean_count

    def sort_all():
        return sort_records(words, count, cutoff, interpret=interpret,
                            # Ordinary 16K jobs use the same exact eight-rank
                            # encoding and wide fallback as the large spans.
                            pack_wide_provenance=pack_wide_provenance
                            and (width == 16384 or width >= WIDE_PACKED_SORT_START))

    def compact_clean():
        return merge_sorted_dirty(words, clean_count, cutoff[0], interpret=interpret)

    def merge():
        if width == dirty_width:
            return compact_clean()

        def sort_dirty():
            if native_merge_32k and width == 32768 and dirty_width == 16384:
                # Sort the bounded sibling directly, including the clean run.
                # The full winner comparison is identical across the seam.
                with jax.named_scope('s4_single_native_32k'):
                    rows, sizes = sort_s4_batch(
                        words[None], clean_count[None], dirty_count[None],
                        cutoff, eight_rank_routes=True, ordinal_sort=True)
                    return rows[0], sizes[0]
            # A dynamic slice would clamp the start of a partial tail.
            dirty_indices = clean_count.astype(jnp.int32) + jnp.arange(dirty_width)
            dirty = jnp.take(words, dirty_indices, axis=1, mode='clip')
            records, unique = sort_records(
                dirty, dirty_count[None], cutoff, interpret=interpret)
            return merge_sorted_dirty(words, clean_count, cutoff[0], records, unique[0, 0],
                                      interpret=interpret)

        return lax.cond(dirty_count == 0, compact_clean, sort_dirty)

    narrower = (width > dirty_width) & (dirty_count <= dirty_width)
    # Direct callers can provide unsorted or duplicated clean data.
    use_merge = (clean_count != 0) & ((dirty_count == 0) | narrower)
    use_merge &= clean_prefix_is_sorted(words, clean_count)
    return lax.cond(use_merge, merge, sort_all)


def make_s4_record_preparer(*, bins, compact_histograms, interpret, pack_wide_provenance=False,
                            packed_sort_tile_candidates=128, direct_packed_reconstruction=False,
                            native_merge_32k=False, ordinal_domain=None):
    select = make_s4_winner_selector(interpret=interpret,
        packed_sort_tile_candidates=packed_sort_tile_candidates,
        direct_packed_reconstruction=direct_packed_reconstruction,
        ordinal_domain=ordinal_domain, bins=bins)

    def prepare(words, count, clean_count, cutoff, *, dirty_width):
        records, unique = select(words, count, clean_count, cutoff, dirty_width=dirty_width,
                                 pack_wide_provenance=pack_wide_provenance,
                                 native_merge_32k=native_merge_32k)
        if compact_histograms:
            histogram = compact_score_histogram(records, unique[:, 0], bins=bins)
        else:
            histogram = pallas_score_histogram(records, unique[:, 0], bins=bins,
                                               interpret=interpret)
        return records, histogram, unique

    return prepare


def pallas_run_reserved_s4(resident,a,b,control,threshold,*,bins,
                           canonical_bank_tail=False,compact_histograms=False,
                           interpret=False,ordinal_domain=None):
    """Execute one exclusively reserved physical buffer; no host count read.

    Caller sets processing before entry, excludes sibling S4 jobs and passes a
    captured threshold. The device selects a sort span covering clean + dirty
    and publishes the same full bank, including its canonical neutral tail.
    A depth-owned bank can retain the existing neutral bytes beyond clean + dirty.
    """
    capacity = resident.shape[1]
    live = (control[0,0] + control[1,0])[None]
    prepare_records = make_s4_record_preparer(
        bins=bins, compact_histograms=compact_histograms, interpret=interpret,
        ordinal_domain=ordinal_domain)

    def for_width(width, dirty_width):
        def run(words, count, clean_count, cutoff):
            records, histogram, unique = prepare_records(
                words[:, :width], count, clean_count, cutoff, dirty_width=dirty_width)
            if width < capacity and not canonical_bank_tail:
                tail = jnp.zeros((8, capacity - width), jnp.uint32)
                tail = tail.at[6, :].set(jnp.uint32(0xffffffff))
                records = jnp.concatenate((records, tail), axis=1)
            return records, histogram, unique
        return run

    if canonical_bank_tail or compact_histograms:
        def commit_width(width, dirty_width):
            prepare = for_width(width, dirty_width)

            def run(bank, ha, hb, state, count, cutoff):
                records, histogram, unique = prepare(bank, count, state[0, 0], cutoff)
                return pallas_commit_s4(bank,ha,hb,state,records,histogram,unique,
                    canonical_bank_tail=canonical_bank_tail,
                    compact_histograms=compact_histograms,interpret=interpret)
            return run

        return switch_s4_sort_width(capacity, live, commit_width, resident, a, b,
                                    control, live, threshold)
    records, histogram, count = switch_s4_sort_width(
        capacity, live, for_width, resident, live, control[0, 0], threshold)
    return pallas_commit_s4(resident,a,b,control,records,histogram,count,interpret=interpret)


def pallas_commit_s4(resident,a,b,control,records,histogram,count,*,
                     canonical_bank_tail=False,compact_histograms=False,
                     interpret=False):
    """Aliased resident/hist A/B/control outputs; control lane0 is
    [clean,dirty,processing,hist_active]. Caller reserves this physical buffer
    exclusively and supplies a complete clean result/histogram/count. A
    partial records array requires a neutral resident tail and covers the
    entire old live range, including any records retired by this commit.
    Compact score rows carry a count tile after their sorted key storage.
    No global queue, S5 snapshot concurrency or physical allocation proof.
    """
    if (resident.ndim != 2 or resident.shape[0] != 8 or resident.shape[1] % 128
            or not resident.shape[1] or records.ndim != 2 or records.shape[0] != 8
            or not 0 < records.shape[1] <= resident.shape[1] or records.shape[1] % 128
            or (not canonical_bank_tail and records.shape != resident.shape)
            or a.ndim != 2 or a.shape[0] != 1 or not a.shape[1] or a.shape[1] % 128
            or b.shape != a.shape or histogram.ndim != 2 or histogram.shape[0] != 1
            or histogram.shape[1] % 128
            or not (a.shape[1] == resident.shape[1] + 128
                    and 256 <= histogram.shape[1] <= a.shape[1]
                    if compact_histograms else histogram.shape == a.shape)
            or control.shape != (4,128) or count.shape != (1,128)
            or any(x.dtype != jnp.uint32 for x in (resident,a,b,control,records,histogram,count))):
        raise ValueError('invalid physical S4 commit ABI')
    record_tile_width = min(1024, records.shape[1])
    score_width = histogram.shape[1] - 128 if compact_histograms else histogram.shape[1]
    histogram_tile_width = min(4096, score_width)

    def kernel(ri,ai,bi,ci,source,hist,n,ro,ao,bo,co,record_tile,hist_tile,state,num,sem):
        def copy(src,dst):
            op = pltpu.make_async_copy(src,dst,sem)
            op.start()
            op.wait()

        def copy_tiles(src, dst, scratch, tile_width, start, stop):
            def body(index, _):
                section = pl.ds(index * tile_width, tile_width)
                copy(src.at[:, section], scratch)
                copy(scratch, dst.at[:, section])

            lax.fori_loop(start, stop, body, None)

        def copy_rows(src, dst, scratch, width, tile_width):
            tiles, tail = divmod(width, tile_width)
            copy_tiles(src, dst, scratch, tile_width, 0, tiles)
            if tail:
                section = pl.ds(tiles * tile_width, tail)
                remainder = scratch.at[:, :tail]
                copy(src.at[:, section], remainder)
                copy(remainder, dst.at[:, section])

        def copy_prefix(src, dst, scratch, live, tile_width):
            end = ((live.astype(jnp.int32) + 127) // 128) * 128
            bulk = end // tile_width
            copy_tiles(src,dst,scratch,tile_width,0,bulk)
            if tile_width > 128:
                copy_tiles(src,dst,scratch.at[:,:128],128,
                           bulk * (tile_width // 128),end // 128)

        copy(ci,state)
        copy(n,num)
        clean_count = num[0,0]
        if canonical_bank_tail:
            old_live = state[0,0] + state[1,0]
            live = jnp.minimum(jnp.maximum(old_live,clean_count),records.shape[1])
            copy_prefix(source,ro,record_tile,live,record_tile_width)
        else:
            copy_rows(source, ro, record_tile, resident.shape[1], record_tile_width)
        active = state[3,0]&jnp.uint32(1)

        def publish_histogram(out):
            if compact_histograms:
                copy(hist.at[:, score_width:],num)
                live = jnp.minimum(num[0,0],score_width)
                copy_prefix(hist,out,hist_tile,live,histogram_tile_width)
                copy(num,out.at[:,resident.shape[1]:])
            else:
                copy_rows(hist,out,hist_tile,a.shape[1],histogram_tile_width)

        @pl.when(active == 0)
        def write_b():
            publish_histogram(bo)

        @pl.when(active != 0)
        def write_a():
            publish_histogram(ao)

        rows = jnp.arange(4,dtype=jnp.int32)[:,None]
        values = jnp.where(rows == 0,clean_count,
            jnp.where(rows == 3,active^jnp.uint32(1),jnp.uint32(0)))
        state[...] = jnp.where(jnp.arange(128)[None] == 0,values,state[...])
        copy(state,co)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(x.shape,x.dtype) for x in (resident,a,b,control)),
        in_specs=(hbm,)*7,out_specs=(hbm,)*4,
        input_output_aliases={0:0,1:1,2:2,3:3},
        scratch_shapes=(pltpu.VMEM((8,record_tile_width),jnp.uint32),
            pltpu.VMEM((1,histogram_tile_width),jnp.uint32),
            pltpu.VMEM((4,128),jnp.uint32),pltpu.VMEM((1,128),jnp.uint32),pltpu.SemaphoreType.DMA),
        interpret=interpret,name='beam_s4_records_hist_release')(resident,a,b,control,records,histogram,count)
