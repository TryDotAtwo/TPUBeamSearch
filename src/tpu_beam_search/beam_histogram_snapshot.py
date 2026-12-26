"""Local committed histogram sum; coordinated S5 transport remains separate."""
import os

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_ab_union import bounded_bank_union, short_union_span
from .beam_s4_histogram import score_histogram_width
from .beam_stream3_capacity import (
    MAX_BANK_CAPACITY, MAX_LOGICAL_SHARDS, SIGNED_HISTOGRAM_LIMIT,
)
from .beam_threshold import (
    _periodic_threshold_result, distributed_exact_score_threshold, distributed_exact_threshold,
)


def histogram_version_width(physical_rows):
    """Pad one version selector per physical histogram row to a TPU tile."""
    return ((physical_rows + 127) // 128) * 128


def pallas_sum_committed_histograms(a,b,active,*,interpret=False):
    """Histograms [physical_shards,bins_padded], active lane per physical shard.

    Returns [low32/high32,bins_padded]. Caller freezes selected versions through
    snapshot completion; this call is not a concurrent-writer snapshot protocol.
    At most128 physical shards in this control ABI. No local host count read.
    """
    if (a.ndim != 2 or not 1 <= a.shape[0] <= 128 or not a.shape[1] or a.shape[1]%128
            or b.shape != a.shape or active.shape != (1,128)
            or any(x.dtype != jnp.uint32 for x in (a,b,active))):
        raise ValueError('invalid committed histogram geometry')
    shards,width = a.shape
    def kernel(ha,hb,index,out):
        low = jnp.zeros((128,),jnp.uint32)
        high = jnp.zeros((128,),jnp.uint32)
        for shard in range(shards):
            value = jnp.where((index[0,shard]&jnp.uint32(1)) == 0,ha[shard],hb[shard])
            next_low = low+value
            high += (next_low < low).astype(jnp.uint32)
            low = next_low
        out[...] = jnp.stack((low,high))
    tile = pl.BlockSpec((shards,128),lambda i:(0,i))
    return pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((2,width),jnp.uint32),
        in_specs=(tile,tile,pl.BlockSpec((1,128))),
        out_specs=pl.BlockSpec((2,128),lambda i:(0,i)),
        grid=(width//128,),interpret=interpret,name='beam_committed_histogram_uint64_pair')(a,b,active)


def pallas_conservative_union_histogram(a,b,active,*,interpret=False):
    """Build the donor's safe periodic histogram for logical A/B unions.

    Physical rows are paired A/B banks per logical shard. For each shard,
    compute ``max(CDF_A, CDF_B)`` and difference it back into bins; this is a
    lower bound on the logical union when the two banks may share hashes.
    Return a uint64-pair histogram summed across logical shards. Histogram
    version reads must be frozen by the caller for the duration of this call.
    XLA owns this full-width scan so the TPU kernel does not reserve an
    oversized VMEM block for all shards and bins at once.
    """
    del interpret
    if (a.ndim != 2 or a.shape[0] % 2
            or not 2 <= a.shape[0] <= 2 * MAX_LOGICAL_SHARDS
            or not a.shape[1] or a.shape[1] % 128
            or b.shape != a.shape or active.shape != (1, histogram_version_width(a.shape[0]))
            or any(x.dtype != jnp.uint32 for x in (a,b,active))):
        raise ValueError('invalid A/B union histogram geometry')
    physical,width = a.shape
    shards = physical//2
    tiles = width//128
    hist_a_v0 = a[0:physical:2].reshape((shards,tiles,128))
    hist_b_v0 = b[0:physical:2].reshape((shards,tiles,128))
    hist_a_v1 = a[1:physical:2].reshape((shards,tiles,128))
    hist_b_v1 = b[1:physical:2].reshape((shards,tiles,128))
    version_a = active[0,0:physical:2]
    version_b = active[0,1:physical:2]
    hist_a = jnp.where(version_a[:,None,None] == 0,hist_a_v0,hist_b_v0)
    hist_b = jnp.where(version_b[:,None,None] == 0,hist_a_v1,hist_b_v1)

    # Compute exact per-shard CDFs one 128-bin tile at a time in XLA. This
    # keeps the full logical histogram in HBM instead of one full-width Pallas
    # VMEM allocation. Version rows remain selected on device.
    local_a = jnp.cumsum(hist_a,axis=2,dtype=jnp.uint32)
    local_b = jnp.cumsum(hist_b,axis=2,dtype=jnp.uint32)
    tile_total_a = local_a[:,:,127]
    tile_total_b = local_b[:,:,127]
    tile_cdf_a = jnp.cumsum(tile_total_a,axis=1,dtype=jnp.uint32)
    tile_cdf_b = jnp.cumsum(tile_total_b,axis=1,dtype=jnp.uint32)
    cdf_a = local_a+(tile_cdf_a-tile_total_a)[:,:,None]
    cdf_b = local_b+(tile_cdf_b-tile_total_b)[:,:,None]
    cdf = jnp.where(cdf_a > cdf_b,cdf_a,cdf_b)
    tile_cdf = jnp.where(tile_cdf_a > tile_cdf_b,tile_cdf_a,tile_cdf_b)
    previous_tile_cdf = jnp.concatenate((
        jnp.zeros((shards,1),jnp.uint32),tile_cdf[:,:-1]),axis=1)
    previous = jnp.concatenate((previous_tile_cdf[:,:,None],
                                cdf[:,:,:-1]),axis=2)
    conservative = cdf-previous

    def add_shard(carry,row):
        low,high = carry
        next_low = low+row
        next_high = high+(next_low < low).astype(jnp.uint32)
        return (next_low,next_high),None

    initial = (jnp.zeros((tiles,128),jnp.uint32),
               jnp.zeros((tiles,128),jnp.uint32))
    (low,high),_ = lax.scan(add_shard,initial,conservative)
    return jnp.stack((low.reshape((width,)),high.reshape((width,))))


def _compact_histogram_capacity(a, b, active, bins):
    if (a.ndim != 2 or not 2 <= a.shape[0] <= 2 * MAX_LOGICAL_SHARDS or a.shape[0] % 2
            or not 256 <= a.shape[1] <= MAX_BANK_CAPACITY + 128 or a.shape[1] % 128
            or b.shape != a.shape or active.shape != (1, histogram_version_width(a.shape[0]))
            or not 0 < bins <= 0x7fffff80
            or any(value.dtype != jnp.uint32 for value in (a, b, active))):
        raise ValueError('invalid compact A/B histogram geometry')
    capacity = a.shape[1] - 128
    # Periodic max-CDF contributes at most one bank per logical shard and
    # sums those contributions as signed32. The session plan additionally
    # bounds the combined exact two-bank count across all physical ranks.
    if a.shape[0] // 2 * capacity > SIGNED_HISTOGRAM_LIMIT:
        raise ValueError('compact A/B periodic CDF can exceed signed32')
    return capacity


def conservative_score_prefix_histogram(a, b, active, *, bins):
    """Exact periodic max-CDF snapshot from versioned, sorted score prefixes."""
    capacity = _compact_histogram_capacity(a, b, active, bins)
    physical = a.shape[0]
    width = score_histogram_width(bins=bins, bank_capacity=capacity)
    use_a = active[0, :physical] == 0
    counts = jnp.where(use_a, a[:, capacity], b[:, capacity])
    spans = (0, *(n for n in (128, 1024, 8192, 16384) if n < capacity), capacity)

    def build_prefix(span):
        def build():
            histogram = jnp.zeros((width,), jnp.uint32)
            if span == 0:
                return histogram
            selected = jnp.where(use_a[:, None], a[:, :span], b[:, :span])
            lanes = jnp.arange(span, dtype=jnp.uint32)[None, :]
            keys = jnp.where(lanes < counts[:, None], selected, jnp.uint32(0xffffffff))
            # At any threshold, the accepted ordinals in each sorted row
            # form a prefix. Their union has size max(CDF_A, CDF_B).
            minima = jnp.minimum(keys[0::2], keys[1::2]).reshape(-1)
            live = minima < jnp.uint32(bins)
            destination = jnp.where(live, minima, jnp.uint32(width)).astype(jnp.int32)
            # The stock bank and shard limits bound the local sum to uint32.
            return histogram.at[destination].add(live.astype(jnp.uint32), mode='drop')
        return build

    # Select from the active count tiles first. Inactive versions can retain
    # old counts and keys. The final branch covers the entire physical row.
    branch = jnp.sum(jnp.max(counts) > jnp.asarray(spans[:-1], jnp.uint32), dtype=jnp.int32)
    histogram = lax.switch(branch, tuple(map(build_prefix, spans)))
    return jnp.stack((histogram, jnp.zeros_like(histogram)))


@jax.named_call
def compact_periodic_threshold(a, b, active, beam, prior, *, bins, axis_name=None):
    """Find the periodic key from frozen, sorted S4 score prefixes.

    For each logical shard the CDF of the ordinal minima is the maximum of
    the two CDFs. Query those counts at 15 keys per round, refining four bits
    after each mesh sum. The input arrays need no dense key-domain staging.
    """
    capacity = _compact_histogram_capacity(a, b, active, bins)
    if (beam.shape != (2, 128) or prior.shape != (2, 128)
            or beam.dtype != jnp.uint32 or prior.dtype != jnp.uint32):
        raise ValueError('invalid periodic threshold ABI')
    physical = a.shape[0]
    use_a = active[0, :physical] == 0
    selected = jnp.where(use_a, a[:, capacity], b[:, capacity])
    counts = jnp.minimum(selected, jnp.uint32(capacity)).astype(jnp.int32)
    end = jnp.broadcast_to(counts[:, None], (physical, 15))
    steps = (bins.bit_length() + 3) // 4
    boundaries = jnp.arange(1, 16, dtype=jnp.uint32)

    def refine(step, base):
        stride = jnp.uint32(1) << jnp.asarray(4 * (steps - step - 1), jnp.uint32)
        # Queries past the key domain use the final real bin. If even that
        # CDF is insufficient, every digit is 15 and the result is >= bins.
        probes = jnp.minimum(base + stride * boundaries - jnp.uint32(1),
                             jnp.uint32(bins - 1))

        def upper_bound(_, interval):
            lo, hi = interval
            mid = (lo + hi) // 2
            index = jnp.minimum(mid, capacity - 1)
            words_a = jnp.take_along_axis(a, index, axis=1, mode='clip')
            words_b = jnp.take_along_axis(b, index, axis=1, mode='clip')
            in_range = lo < hi
            accept = jnp.where(use_a[:, None], words_a, words_b) <= probes[None, :]
            return (jnp.where(in_range & accept, mid + 1, lo),
                    jnp.where(in_range & ~accept, mid, hi))

        limits, _ = lax.fori_loop(0, capacity.bit_length(), upper_bound,
                                  (jnp.zeros_like(end), end))
        # Each logical shard contributes at most one bank to this lower
        # bound, so the exact two-bank limit also protects the periodic CDF.
        cdf = jnp.maximum(limits[0::2], limits[1::2]).sum(axis=0, dtype=jnp.int32)
        if axis_name is not None:
            cdf = lax.psum(cdf, axis_name)
        missed = (beam[1, 0] != 0) | (cdf.astype(jnp.uint32) < beam[0, 0])
        return base + stride * missed.sum(dtype=jnp.uint32)

    candidate = lax.fori_loop(0, steps, refine, jnp.uint32(0))
    return _periodic_threshold_result(candidate, candidate < jnp.uint32(bins), prior)


def _rank_union_span(shards, capacity, width):
    """Bound score indices by one A/B shard and the removed histogram passes."""
    # Each of the (shards - 1) intermediate histograms has width u32 entries.
    # Keep at most one shard pair's worth of additional indices live. As in
    # bounded_bank_union, merge widths must be powers of two >= one TPU tile.
    limit = min(short_union_span(capacity), 2 * 8 * capacity // shards,
                (shards - 1) * width // shards)
    return 0 if limit < 128 else 1 << (limit.bit_length() - 1)


def _scatter_union_scores(indices, width):
    dest = indices.reshape(-1)
    histogram = jnp.zeros((width,), jnp.uint32)
    return histogram.at[dest].add((dest < width).astype(jnp.uint32), mode='drop')


def pallas_exact_bank_union_histogram(a,b,controls,*,bins,interpret=False,
                                     strict_sorted=False):
    """Exact score histogram of the Hash128 union of clean A/B prefixes.

    This follows the donor's pressure histogram: for each hash shared by the
    two banks, count the smaller score once; count bank-only hashes once.
    Caller must drain S4 so both clean prefixes are sorted/unique. The device
    selects a bounded union span covering both prefixes and returns a sticky
    error if either clean count exceeds its bank capacity. The default repairs
    arbitrary prefix order. ``strict_sorted`` checks strict Hash128 order in
    each count-selected span and fails closed instead of compiling that repair.
    """
    return _exact_bank_union(a, b, controls, bins=bins, interpret=interpret,
                             strict_sorted=strict_sorted, selection=None)


def distributed_bank_union_threshold(a, b, controls, beam, prior, *, bins, ranks, agree,
                                     interpret=False):
    """Request 2, with a mesh-wide choice of staging or full histogram.

    Return a candidate and the common error before publication. Every rank
    completes the same merge validation and the same collective sequence.
    """
    if (a.ndim != 3 or not 1 <= ranks <= 128
            or 2 * ranks * a.shape[0] * a.shape[2] > SIGNED_HISTOGRAM_LIMIT):
        raise ValueError('distributed A/B count exceeds signed histogram limit')
    return _exact_bank_union(a, b, controls, bins=bins, interpret=interpret,
                             strict_sorted=True, selection=(beam, prior, ranks, agree))


def _exact_bank_union(a, b, controls, *, bins, interpret, strict_sorted, selection):
    if (a.ndim != 3 or not 1 <= a.shape[0] <= MAX_LOGICAL_SHARDS
            or a.shape[1] != 8 or b.shape != a.shape
            or a.shape[2] < 128 or a.shape[2] > MAX_BANK_CAPACITY
            or a.shape[2] & (a.shape[2]-1)
            or controls.shape != (a.shape[0],8,128)
            or type(bins) is not int or not 0 < bins < 0x7fffffff
            or (bins+127)//128*128 > 0x7fffffff
            or any(x.dtype != jnp.uint32 for x in (a,b,controls))):
        raise ValueError('invalid exact A/B bank histogram geometry')
    shards,_,capacity = a.shape
    width = ((bins+127)//128)*128
    union_capacity = 2*capacity
    if shards*union_capacity > 0xffffffff:
        raise ValueError('exact A/B histogram count can exceed uint32')

    def read_counts(c,banks,bad):
        amount_a,amount_b = c[0,0],c[1,0]
        invalid = ((amount_a > capacity)|(amount_b > capacity)
                   |(c[2,0] != 0)|(c[3,0] != 0)
                   |(c[4,0] != 0)|(c[5,0] != 0)|(c[7,0] != 0))
        bad[...] = (invalid
                    .astype(jnp.uint32)[None])
        banks[...] = jnp.stack((jnp.minimum(amount_a,jnp.uint32(capacity)),
                                jnp.minimum(amount_b,jnp.uint32(capacity))))
    counts_call = pl.pallas_call(read_counts,
        out_shape=(jax.ShapeDtypeStruct((2,),jnp.uint32),
                   jax.ShapeDtypeStruct((1,),jnp.uint32)),
        in_specs=(pl.BlockSpec((8,128)),),
        out_specs=(pl.BlockSpec((2,)),pl.BlockSpec((1,))),grid=(),
        interpret=interpret,name='beam_exact_bank_union_counts')

    threshold = jnp.asarray([0xffffffff],jnp.uint32)

    def one_shard(carry, inputs):
        histogram, fatal = carry
        bank_a,bank_b,control = inputs
        bank_counts,bad = counts_call(control)

        def add_winners(score, keep):
            keep = keep & (score < jnp.uint32(bins))
            destination = jnp.where(keep, score, jnp.uint32(width)).astype(jnp.int32)
            updated = histogram.at[destination].add(keep.astype(jnp.uint32), mode='drop')
            return updated, jnp.bool_(False)

        def invalid_order():
            return histogram, jnp.bool_(True)

        fatal |= bad[0] != 0
        histogram, bad_order = lax.cond(
            ~fatal & (jnp.sum(bank_counts, dtype=jnp.uint32) != 0),
            lambda: bounded_bank_union(bank_a,bank_b,bank_counts[0],bank_counts[1],
                                       threshold,add_winners,scores_only=True,interpret=interpret,
                                       assume_sorted=strict_sorted,
                                       on_unsorted=invalid_order if strict_sorted else None),
            lambda: (histogram, jnp.bool_(False)))
        return (histogram, fatal | bad_order), None

    def per_shard():
        initial = (jnp.zeros((width,), jnp.uint32), jnp.bool_(False))
        result, _ = lax.scan(one_shard, initial, (a, b, controls))
        return result

    span = _rank_union_span(shards, capacity, width)
    stage_scores = (strict_sorted and span > 0
                    and os.environ.get('TPUBS_EXPERIMENTAL_R8_UNION', '1') == '1')
    if stage_scores:
        # Each shard validates both complete sorted prefixes before
        # contributing one score per winning hash. Each row holds indices.
        counts = controls[:, :2, 0]
        fits = jnp.all(counts <= span) & jnp.all(counts[:, 0] + counts[:, 1] <= span)
        omitted = jnp.int32(width)
        empty = jnp.full((span,), omitted, dtype=jnp.int32)

        def collect(fatal, inputs):
            bank_a, bank_b, control = inputs
            bank_counts, bad = counts_call(control)
            fatal |= bad[0] != 0

            def indices(score, keep):
                # The dispatch guard bounds the sum before dedup. Even the
                # widest static merge branch can only contribute this span.
                score, keep = score[:span], keep[:span]
                dest = jnp.where(keep & (score < bins), score, jnp.uint32(width))
                return jnp.bool_(False), jnp.pad(
                    dest.astype(jnp.int32), (0, span - score.shape[0]), constant_values=omitted)

            return lax.cond(
                ~fatal & (jnp.sum(bank_counts, dtype=jnp.uint32) != 0),
                lambda: bounded_bank_union(
                    bank_a[:, :span], bank_b[:, :span], bank_counts[0], bank_counts[1],
                    threshold, indices, scores_only=True, interpret=interpret,
                    assume_sorted=True, on_unsorted=lambda: (jnp.bool_(True), empty)),
                lambda: (fatal, empty))

        def rank_scores():
            with jax.named_scope('request2_r8_union_scores'):
                return lax.scan(collect, jnp.bool_(False), (a, b, controls))

        def rank_histogram():
            failed, indices = rank_scores()
            with jax.named_scope('request2_r8_union_histogram'):
                return _scatter_union_scores(indices, width), failed

    def checked_histogram(local, fatal):
        low_high = jnp.stack((local, jnp.zeros((width,), jnp.uint32)))
        low_high = jnp.where(fatal, jnp.zeros_like(low_high), low_high)
        status = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(fatal.astype(jnp.uint32))
        return low_high, status

    if selection is None:
        result = lax.cond(fits, rank_histogram, per_shard) if stage_scores else per_shard()
        return checked_histogram(*result)

    beam, prior, ranks, agree = selection

    def decide(data, status, select_key):
        error = agree(status)
        key = lax.cond(error[0, 0] == 0,
                       lambda: select_key(data, beam, prior, bins=bins, ranks=ranks),
                       lambda: prior)
        return key, error

    def dense():
        histogram, status = checked_histogram(*per_shard())
        return decide(histogram, status, distributed_exact_threshold)

    if not stage_scores:
        return dense()

    def indexed():
        failed, scores = rank_scores()
        status = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(failed.astype(jnp.uint32))
        return decide(scores, status, distributed_exact_score_threshold)

    # One skewed shard on a single peer must switch the whole mesh. This
    # vote precedes any choice between scalar reductions and reduce-scatter.
    all_fit = fits if ranks == 1 else lax.pmin(fits.astype(jnp.int32), 'core') != 0
    return lax.cond(all_fit, indexed, dense)
