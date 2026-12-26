"""Merge newly sorted S4 records into a clean, Hash128-ordered prefix."""

from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


TILE = 128
HASH_KEYS = (3, 2, 1, 0)
TIE_KEYS = (6, 5, 4, 7)
WINNER_KEYS = HASH_KEYS + TIE_KEYS


def _lex_less(left, right, planes):
    less = left[planes[-1]] < right[planes[-1]]
    for plane in reversed(planes[:-1]):
        less = (left[plane] < right[plane]) | ((left[plane] == right[plane]) & less)
    return less


def clean_prefix_is_sorted(words, count):
    adjacent = _lex_less(words[:4, :-1], words[:4, 1:], HASH_KEYS)
    return jnp.all(adjacent | (jnp.arange(1, words.shape[1]) >= count))


def _prefix(mask):
    return jnp.concatenate((jnp.zeros((1,), jnp.int32), jnp.cumsum(mask, dtype=jnp.int32)))


def _scatter_live(out, records, keep, destination):
    omitted = out.shape[1] + jnp.arange(records.shape[1], dtype=jnp.int32)
    return out.at[:, jnp.where(keep, destination, omitted)].set(
        records, mode='drop', unique_indices=True)


def _count_tile(count):
    return jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(count.astype(jnp.uint32))


def merge_sorted_dirty(words, clean_count, cutoff, dirty=None, dirty_count=None, *,
                       interpret=False):
    """Keep the best record of each hash in ascending Hash128 order.

    Both live prefixes are unique and sorted by the four hash words. Their
    combined live count fits the result width. The cutoff is inclusive.
    """
    if dirty is None:
        positions = jnp.arange(words.shape[1], dtype=jnp.int32)
        keep = (positions < clean_count) & (words[6] <= cutoff)

        def compact_xla(records, live):
            neutral = jnp.zeros_like(records).at[6, :].set(jnp.uint32(0xffffffff))
            prefix = _prefix(live)
            return _scatter_live(neutral, records, live, prefix[:-1]), _count_tile(prefix[-1])

        width = words.shape[1]
        if (words.shape[0] == 8 and words.dtype == jnp.uint32
                and width >= TILE and width % min(width, 1024) == 0):
            def compact_tiles(records, live):
                packed, count = _compact_sorted_tiles(
                    records[None], live[None], interpret=interpret)
                return packed[0], count[0]

            # Reuse the ordered tile writer instead of a full-bank neutral
            # constant followed by a full-width masked scatter on TPU.
            if interpret:
                return compact_tiles(words, keep)
            return lax.platform_dependent(words, keep, tpu=compact_tiles, default=compact_xla)
        return compact_xla(words, keep)

    args = (words, clean_count, cutoff, dirty, dirty_count)
    if any(records.shape[0] != 8 or records.dtype != jnp.uint32
           or records.shape[1] < TILE or records.shape[1] % TILE
           for records in (words, dirty)):
        return _merge_sorted_xla(*args)
    if interpret:
        return _merge_sorted_tiles(*args, interpret=interpret)
    return lax.platform_dependent(*args, tpu=_merge_sorted_tiles, default=_merge_sorted_xla)


def _merge_sorted_xla(words, clean_count, cutoff, dirty, dirty_count):
    # Locate the dirty hashes in the clean run and insert them in the gaps.
    width = words.shape[1]
    positions = jnp.arange(width, dtype=jnp.int32)
    neutral = jnp.zeros_like(words).at[6, :].set(jnp.uint32(0xffffffff))
    dirty_pos = jnp.arange(dirty.shape[1], dtype=jnp.int32)

    def search_step(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) // 2
        clean_hash = jnp.take(words[:4], mid, axis=1, mode='clip')
        move_right = ~_lex_less(dirty, clean_hash, HASH_KEYS)
        searching = lo < hi
        return (jnp.where(searching & move_right, mid + 1, lo),
                jnp.where(searching & ~move_right, mid, hi))

    gap, _ = lax.fori_loop(0, width.bit_length(), search_step,
                          (jnp.zeros_like(dirty_pos), jnp.full_like(dirty_pos, clean_count)))
    matching_clean = jnp.take(words, jnp.maximum(gap - 1, 0), axis=1, mode='clip')
    live_dirty = (dirty_pos < dirty_count) & (dirty[6] <= cutoff)
    same_hash = (gap != 0) & jnp.all(dirty[:4] == matching_clean[:4], axis=0)
    replace = live_dirty & same_hash & _lex_less(dirty, matching_clean, TIE_KEYS)
    words = _scatter_live(words, dirty, replace, gap - 1)

    keep_clean = (positions < clean_count) & (words[6] <= cutoff)
    clean_prefix = _prefix(keep_clean)
    keep_dirty = live_dirty & ~same_hash
    dirty_prefix = _prefix(keep_dirty)
    gap_counts = jnp.zeros((width + 1,), jnp.int32).at[gap].add(keep_dirty.astype(jnp.int32))
    dirty_before_clean = jnp.cumsum(gap_counts[:-1], dtype=jnp.int32)
    result = _scatter_live(neutral, words, keep_clean, clean_prefix[:-1] + dirty_before_clean)
    result = _scatter_live(result, dirty, keep_dirty, dirty_prefix[:-1] + clean_prefix[gap])
    return result, _count_tile(clean_prefix[-1] + dirty_prefix[-1])


def _neutral():
    return jnp.where(jnp.arange(8)[:, None] == 6, jnp.uint32(0xffffffff), jnp.uint32(0))


def _co_ranks(a, b, n_a, n_b):
    """For each output boundary, find how many A and B records precede it."""
    hash_a, hash_b = a[:4], b[:4]
    diagonals = jnp.minimum(jnp.arange(a.shape[1] // TILE + 1, dtype=jnp.int32) * TILE,
                            n_a + n_b)
    lo = jnp.maximum(0, diagonals - n_b)
    hi = jnp.minimum(diagonals, n_a)

    def step(_, bounds):
        lo, hi = bounds
        i = (lo + hi) // 2
        j = diagonals - i
        a_next = jnp.take(hash_a, i, axis=1, mode='clip')
        b_prev = jnp.take(hash_b, j-1, axis=1, mode='clip')
        # Equal hashes split A first. The winner is decided after tiling.
        advance = (j != 0) & (i < n_a) & ~_lex_less(b_prev, a_next, HASH_KEYS)
        searching = lo < hi
        return jnp.where(searching & advance, i+1, lo), jnp.where(searching & ~advance, i, hi)

    i, _ = lax.fori_loop(0, a.shape[1].bit_length(), step, (lo,hi))
    return jnp.stack((i, diagonals-i))


def _merge_tiles(a, b, cuts, *, scores_only=False, interpret):
    batched = a.ndim == 3
    tiles = a.shape[-1] // TILE
    jobs = a.shape[0] if batched else 1
    planes_out = 5 if scores_only else 8
    score_plane = 4 if scores_only else 6
    keys = (*HASH_KEYS, score_plane) if scores_only else WINNER_KEYS
    result_shape = (*a.shape[:-2], planes_out, a.shape[-1])
    if batched:
        a = a.reshape(-1, a.shape[-1])
        b = b.reshape(-1, b.shape[-1])
        cuts = cuts.transpose(1, 0, 2).reshape(2, -1)

    def kernel(bounds, ar, br, out, staging, sem):
        pid = pl.program_id(0)
        job = pid // tiles if batched else 0
        tile = pid + job if batched else pid
        a_start,b_start = bounds[0,tile],bounds[1,tile]
        a_length,b_length = bounds[0,tile+1]-a_start,bounds[1,tile+1]-b_start
        shape = (planes_out, TILE)
        lanes = lax.broadcasted_iota(jnp.int32,shape,1)
        planes = lax.broadcasted_iota(jnp.int32,shape,0)
        neutral = jnp.where(planes == score_plane,jnp.uint32(0xffffffff),jnp.uint32(0))
        sort_padding = jnp.full(shape,jnp.uint32(0xffffffff))

        def take(words, indices):
            return jnp.take_along_axis(words,indices,axis=1,mode='promise_in_bounds')

        def copy(src, offset):
            rows = pl.ds(job * 8, 8) if batched else slice(None)
            dma = pltpu.make_async_copy(src.at[rows, pl.ds(offset,TILE)], staging, sem)
            dma.start()
            dma.wait()
            if scores_only:
                return jnp.concatenate((staging[:4, :], staging[6:7, :]), axis=0)
            return staging[...]

        def load(src, start, length, padding):
            def nonempty():
                boundary = (start//TILE)*TILE
                unaligned = start-boundary
                positions = lanes + unaligned
                indices = positions & (TILE-1)
                words = take(copy(src, boundary),indices)
                # Reading a following aligned tile is necessary only for a
                # live entry crossing the boundary, so this DMA is in range.
                words = lax.cond(unaligned+length > TILE,
                    lambda: jnp.where(positions<TILE,words,
                                      take(copy(src,boundary+TILE),indices)),
                    lambda: words)
                return jnp.where(lanes<length,words,padding)

            return lax.cond(length != 0,nonempty,lambda: padding)

        def less(lhs,rhs):
            # Slicing a whole row keeps its minor tile rank. Rank-one vector
            # results from a marker gather or a keyed comparison gave Mosaic
            # incompatible implicit layouts in the previous kernel.
            smaller = jnp.zeros((1,TILE),jnp.bool_)
            for plane in reversed(keys):
                left = lhs[plane:plane+1,:]
                right = rhs[plane:plane+1,:]
                smaller = (left < right) | ((left == right) & smaller)
            return jnp.broadcast_to(smaller,shape)

        def both():
            left = load(ar,a_start,a_length,sort_padding)
            right = take(load(br,b_start,b_length,sort_padding),TILE-1-lanes)
            right_live = (TILE-1-lanes)<b_length
            # Ascending left + descending right is one bitonic run. Only
            # compute the low half of the first compare stage, because the
            # two co-rank slices together contain at most 128 live records.
            records = jnp.where(right_live,right,left)
            for stride in (64,32,16,8,4,2,1):
                partner_lane = lanes ^ stride
                partner = take(records,partner_lane)
                want_min = (lanes & stride)==0
                # Equal keys imply identical transported words, so the max
                # lane can select its partner on equality with no change.
                change = want_min == less(partner, records)
                records = jnp.where(change,partner,records)
            # The known live count distinguishes a live all-ones record
            # from identical temporary sort padding.
            return jnp.where(lanes < a_length + b_length,records,neutral)

        out[...] = lax.cond(
            (a_length != 0) & (b_length != 0),both,
            lambda: lax.cond(a_length != 0, lambda: load(ar,a_start,a_length,neutral),
                             lambda: load(br,b_start,b_length,neutral)))

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    def output_tile(i, bounds):
        return (i // tiles, i % tiles) if batched else (0, i)

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,grid=(jobs * tiles,),in_specs=(hbm,hbm),
        out_specs=pl.BlockSpec((planes_out,TILE),output_tile),
        scratch_shapes=(pltpu.VMEM((8,TILE),jnp.uint32),pltpu.SemaphoreType.DMA))
    name = ('beam_s4_coranked_merge_score_tiles' if scores_only else
            'beam_s4_coranked_merge_batch' if batched else 'beam_s4_coranked_merge_tiles_sentinel')
    merged = pl.pallas_call(kernel,grid_spec=grid,
        out_shape=jax.ShapeDtypeStruct((jobs * planes_out, a.shape[-1]),a.dtype),
        interpret=interpret,name=name)(cuts,a,b)
    return merged.reshape(result_shape) if batched else merged


def _merge_runs(words, dirty, n_a, n_b, *, scores_only=False, interpret):
    cuts = _co_ranks(words, dirty, n_a, n_b)
    return _merge_tiles(words, dirty, cuts, scores_only=scores_only, interpret=interpret)


def _merge_sorted_tiles(words, clean_count, cutoff, dirty, dirty_count, *, interpret=False):
    """Merge each co-ranked tile, then compact the first live record per hash."""
    n_a, n_b = clean_count.astype(jnp.int32), dirty_count.astype(jnp.int32)
    merged = _merge_runs(words, dirty, n_a, n_b, interpret=interpret)
    return _compact_merge(merged, n_a + n_b, cutoff)


def _merged_winners(merged, count, cutoff, *, tie_keys=TIE_KEYS):
    score_plane = tie_keys[0]
    width = merged.shape[1]
    first = jnp.concatenate((jnp.ones((1,),jnp.bool_),
                            jnp.any(merged[:4,1:] != merged[:4,:-1],axis=0)))
    if width > TILE:
        # Each input is unique. Only a pair crossing a tile boundary can
        # be out of full-key order, since the tile merge uses WINNER_KEYS.
        tiles = width // TILE
        by_tile = merged.reshape(merged.shape[0], tiles, TILE)
        first = first.reshape(tiles, TILE)
        right_live = jnp.arange(1, tiles, dtype=jnp.int32) * TILE < count
        right_wins = (right_live & ~first[1:, 0]
                      & _lex_less(by_tile[:, 1:, 0], by_tile[:, :-1, -1], tie_keys))
        first = jnp.concatenate((first[:, :1] | jnp.pad(right_wins, (1, 0))[:, None],
                                 first[:, 1:-1],
                                 first[:, -1:] & ~jnp.pad(right_wins, (0, 1))[:, None]), axis=1)
        first = first.reshape(width)
    return ((jnp.arange(width,dtype=jnp.int32) < count)
            & first & (merged[score_plane] <= cutoff))


def _compact_merge(merged, count, cutoff):
    keep = _merged_winners(merged, count, cutoff)
    prefix = _prefix(keep)
    width = merged.shape[1]
    source = jnp.arange(width, dtype=jnp.int32)
    # Scatter only the source ordinals, then gather the same ordered records.
    # Each discarded lane has its own out-of-range destination.
    destination = jnp.where(keep, prefix[:-1], width + source)
    order = jnp.zeros_like(source).at[destination].set(source, mode='drop', unique_indices=True)
    records = jnp.take(merged, order, axis=1, mode='clip')
    records = jnp.where((source < prefix[-1])[None, :], records, _neutral())
    return records,_count_tile(prefix[-1])


def sorted_union_score_mask(a, n_a, b, n_b, cutoff, *, interpret=False):
    """Return the exact winning scores and a mask instead of packing records."""
    n_a, n_b = n_a.astype(jnp.int32), n_b.astype(jnp.int32)

    def tiled(a, n_a, b, n_b, cutoff):
        merged = _merge_runs(a, b, n_a, n_b, scores_only=True, interpret=interpret)
        # Comparing adjacent hashes after assembling the merged tiles also
        # suppresses repeats across the boundary between two tiles.
        return merged[4], _merged_winners(merged, n_a + n_b, cutoff, tie_keys=(4,))

    def cpu(a, n_a, b, n_b, cutoff):
        winners, count = _merge_sorted_xla(a, n_a, cutoff, b, n_b)
        return winners[6], jnp.arange(a.shape[1]) < count[0, 0]

    args = a, n_a, b, n_b, cutoff
    if interpret:
        return tiled(*args)
    return lax.platform_dependent(*args, tpu=tiled, default=cpu)


def merge_sorted_dirty_batch(words, clean, cutoff, dirty, dirty_count, *, interpret=False):
    """Merge disjoint ready prefixes without mixing records across jobs."""
    def on_tpu(words, clean, cutoff, dirty, dirty_count):
        n_a, n_b = clean.astype(jnp.int32), dirty_count.astype(jnp.int32)
        cuts = jax.vmap(_co_ranks)(words, dirty, n_a, n_b)
        merged = _merge_tiles(words, dirty, cuts, interpret=interpret)
        return jax.vmap(_compact_merge, in_axes=(0, 0, None))(merged, n_a + n_b, cutoff)

    args = words, clean, cutoff, dirty, dirty_count
    if interpret:
        return on_tpu(*args)
    on_cpu = jax.vmap(_merge_sorted_xla, in_axes=(0, 0, None, 0, 0))
    return lax.platform_dependent(*args, tpu=on_tpu, default=on_cpu)


def _ordinal_span(width):
    # The gather takes the low log2(width) bits and the compactor reads
    # whole 128-column tiles. Smaller siblings already sort natively.
    from .beam_external_sort import NATIVE_WINNER_SORT_LIMIT
    return width > NATIVE_WINNER_SORT_LIMIT and width % TILE == 0 and not width & (width - 1)


class OrdinalLayout(NamedTuple):
    score_bits: int
    parent_bits: int
    rank_bits: int
    move_bits: int
    lane_bits: int


def plan_s4_ordinals(width, *, bins, ranks, moves, parents):
    """Fit the ordinal and route in one word and retain at least all of h3.

    Use the minimum whole words for complete provenance and the score.
    Its all-ones code separates padding even from a maximal live Hash128.
    """
    if not _ordinal_span(width):
        return None
    if not (1 <= ranks <= 256 and 1 <= moves <= 256 and bins >= 1 and parents >= 1):
        return None
    layout = OrdinalLayout(int(bins).bit_length(), (int(parents) - 1).bit_length(),
                           (int(ranks) - 1).bit_length(), (int(moves) - 1).bit_length(),
                           (width - 1).bit_length())
    route_lane = 2 * layout.rank_bits + layout.move_bits + layout.lane_bits
    if route_lane >= 32 or layout.parent_bits > 32 or layout.score_bits >= 32:
        return None
    return layout


def _sort_s4_ordinals(words, live, layout=None):
    """Certify complete Hash128 order after sorting projected keys.

    Every live tie field is packed losslessly or the caller uses the wide
    path. The final ordinal orders only identical records. If distinct full
    hashes share the prefix and produce an inversion, the caller retries
    with a complete comparator. No probability of a collision is assumed.
    """
    if layout is None:
        # Preserve the original low-level eight-rank 19/17/11/15 ABI.
        layout = OrdinalLayout(19, 17, 3, 5, 15)
    score_bits, parent_bits, rank_bits, move_bits, lane_bits = layout
    parent, high, score, route = words[4], words[5], words[6], words[7]
    width = words.shape[1]
    rank_mask = (1 << rank_bits) - 1
    move_mask = (1 << move_bits) - 1
    route_mask = (rank_mask << 16) | (rank_mask << 8) | move_mask
    fits = ((high == 0) & ((parent & ~jnp.uint32((1 << parent_bits) - 1)) == 0)
            & (score < jnp.uint32((1 << score_bits) - 1))
            & ((route & ~jnp.uint32(route_mask)) == 0))
    source, owner = (route >> 16) & rank_mask, (route >> 8) & rank_mask
    packed_route = (((source << rank_bits) | owner) << move_bits) | (route & move_mask)
    shift = 2 * rank_bits + move_bits + lane_bits
    high_bits = max(0, parent_bits - (32 - shift))
    lane = jnp.arange(width, dtype=jnp.uint32)
    last = (parent << shift) | (packed_route << lane_bits) | lane
    middle = (score << high_bits) | (parent >> (32 - shift))
    used = score_bits + high_bits
    if used <= 32:
        spare = jnp.uint32(0xffffffff ^ ((1 << used) - 1))
        keys = (words[3], (words[2] & spare) | middle, last)
    else:
        # Keep the complete score above both parent fragments. Reducing
        # hash coverage to absorb the overflow would cause frequent retries
        # at wide spans. The upper word still holds a contiguous h2 prefix.
        spare = jnp.uint32(0xffffffff ^ ((1 << (used - 32)) - 1))
        upper = (words[2] & spare) | (score >> (32 - high_bits))
        keys = (words[3], upper, middle, last)
    masked = tuple(jnp.where(live, key, jnp.uint32(0xffffffff)) for key in keys)
    ordered_keys = lax.sort(masked, num_keys=len(keys), is_stable=False)
    ordered = jnp.take(words, ordered_keys[-1] & (width - 1), axis=1, mode='clip')
    inverted = _lex_less(ordered[:, 1:], ordered[:, :-1], HASH_KEYS)
    # With a split score either half can be all ones on a live row.
    valid = (ordered_keys[1][1:] != jnp.uint32(0xffffffff) if used <= 32
             else lane[1:] < jnp.sum(live, dtype=jnp.uint32))
    failed = jnp.any(live & ~fits) | jnp.any(valid & inverted)
    return ordered, failed


def sort_s4_batch(records, clean, dirty, threshold, *, eight_rank_routes=False,
                  ordinal_sort=False, ordinal_layout=None):
    """Sort bounded complete siblings and keep the best live row per Hash128."""
    sentinel = jnp.uint32(0xffffffff)
    lane = jnp.arange(records.shape[-1], dtype=jnp.uint32)
    live = (lane[None] < (clean + dirty)[:, None]) & (records[:, 6] <= threshold[0])
    parent, parent_high, route = (records[:, plane] for plane in (4, 5, 7))
    # Source precedes owner, then move. Remove only holes in the route
    # word so unsigned comparisons preserve the complete tie order.
    route_bits, route_mask = (11, 0x7071f) if eight_rank_routes else (12, 0x303ff)
    narrow = ((parent_high == 0) & (parent < 1 << (32 - route_bits))
              & ((route & ~jnp.uint32(route_mask)) == 0))

    def ordered(keys):
        masked = tuple(jnp.where(live, key, sentinel) for key in keys)
        return jax.lax.sort(masked, num_keys=len(masked), is_stable=False)

    def sort_packed():
        if eight_rank_routes:
            packed_route = ((route >> 8) & 0x700) | ((route >> 3) & 0xe0) | (route & 31)
        else:
            packed_route = ((route >> 6) & 0xc00) | (route & 0x3ff)
        keys = (*(records[:, plane] for plane in (3, 2, 1, 0, 6)),
                (parent << route_bits) | packed_route)
        masked = tuple(jnp.where(live, key, sentinel) for key in keys)
        h3, h2, score, origin, h1, h0 = lax.sort(
            tuple(masked[i] for i in (0, 1, 4, 5, 2, 3)), num_keys=4, is_stable=False)
        # A high-64 group is contiguous after the short sort. Include the
        # padding group since a live maximal quartet can tie padded lanes.
        collision = ((h3[:, 1:] == h3[:, :-1]) & (h2[:, 1:] == h2[:, :-1])
                     & ((h1[:, 1:] != h1[:, :-1]) | (h0[:, 1:] != h0[:, :-1])))
        h3, h2, h1, h0, score, origin = lax.cond(
            jnp.any(collision), lambda: lax.sort(masked, num_keys=6, is_stable=False),
            lambda: (h3, h2, h1, h0, score, origin))
        packed_parent = origin >> route_bits
        if eight_rank_routes:
            unpacked_route = ((origin & 0x700) << 8) | ((origin & 0xe0) << 3) | (origin & 31)
        else:
            unpacked_route = ((origin & 0xc00) << 6) | (origin & 0x3ff)
        return jnp.stack((h0, h1, h2, h3, packed_parent, jnp.zeros_like(h0),
                          score, unpacked_route), axis=1)

    def sort_wide():
        sorted_keys = ordered(tuple(records[:, plane] for plane in WINNER_KEYS))
        return jnp.stack(tuple(sorted_keys[WINNER_KEYS.index(i)] for i in range(8)), axis=1)

    def original():
        return jax.lax.cond(jnp.all(~live | narrow), sort_packed, sort_wide)

    if ordinal_sort or ordinal_layout is not None:
        if records.shape[:2] != (1, 8) or not _ordinal_span(records.shape[2]):
            raise ValueError('ordinal sort requires one supported complete sibling')
        if ordinal_layout is None and (not eight_rank_routes or records.shape[2] > 1 << 15):
            raise ValueError('legacy ordinal sort requires eight-rank routes and 15-bit ordinals')
        with jax.named_scope(f's4_ordinal_sort_{records.shape[-1] // 1024}k'):
            gathered, failed = _sort_s4_ordinals(records[0], live[0], ordinal_layout)
            sorted_records = lax.cond(failed, original, lambda: gathered[None])
    else:
        sorted_records = original()
    count = jnp.sum(live, axis=1, dtype=jnp.uint32)

    different_hash = jnp.any(sorted_records[:, :4, 1:] != sorted_records[:, :4, :-1], axis=1)
    first = jnp.pad(different_hash, ((0, 0), (1, 0)), constant_values=True)
    keep = first & (lane[None] < count[:, None])

    def scatter_compact(words, keep):
        def scatter(row, live):
            prefix = _prefix(live)
            output = _scatter_live(jnp.broadcast_to(_neutral(), row.shape), row, live, prefix[:-1])
            return output, _count_tile(prefix[-1])

        return jax.vmap(scatter)(words, keep)

    if (ordinal_layout is not None
            or (records.shape[0] in (1, 4) and records.shape[-1] == 16384)
            or records.shape in ((1, 8, 32768), (4, 8, 8192))):
        return lax.platform_dependent(sorted_records, keep, tpu=_compact_sorted_tiles,
                                      default=scatter_compact)
    return scatter_compact(sorted_records, keep)


def _tile_ordinals(keep):
    jobs, width = keep.shape
    lanes = jnp.arange(TILE, dtype=jnp.int32)
    mask = keep.reshape(jobs, width // TILE, TILE)
    return jnp.sort(jnp.where(mask, lanes, TILE), axis=2).reshape(jobs, 1, width)


def _compact_bands(sorted_rows, ordinals, destination, source_band, order_band,
                   output_band, sem, *, row, order_row, input_end, clear_end=None):
    """Compact one ordered row, optionally aliasing its HBM source and destination.

    Every survivor moves left or stays in place. Finish reading an entire
    band into VMEM before flushing any of its results back into that band.
    The trailing neutral stores run only after all source reads finish.
    """
    tile, band = TILE, source_band.shape[-1]
    lanes = jnp.arange(tile, dtype=jnp.int32)
    neutral = _neutral()[None]

    def copy(src, dst):
        dma = pltpu.make_async_copy(src, dst, sem)
        dma.start()
        dma.wait()

    def flush(out_base):
        copy(output_band, destination.at[pl.ds(row, 1), :, pl.ds(out_base, band)])
        output_band[...] = jnp.broadcast_to(neutral, output_band.shape)

    def compact_band(index, written):
        base = index * band
        copy(sorted_rows.at[pl.ds(row, 1), :, pl.ds(base, band)], source_band)
        copy(ordinals.at[pl.ds(order_row, 1), :, pl.ds(base, band)], order_band)

        def append(source_tile, written):
            source = source_tile * tile
            ordinals = order_band[0, :, pl.ds(source, tile)]
            count = jnp.sum(ordinals < tile, dtype=jnp.int32)

            def append_live():
                values = source_band[0, :, pl.ds(source, tile)]
                position = written % tile
                compacted = lax.cond(count == tile, lambda: values, lambda:
                    jnp.take_along_axis(values, jnp.broadcast_to(
                        jnp.minimum(ordinals, tile - 1), values.shape),
                        axis=1, mode='promise_in_bounds'))
                rotated = pltpu.roll(compacted, position, axis=1)[None]
                out_tile = ((written % band) // tile) * tile
                end = position + count
                writing = ((lanes >= position) & (lanes < end))[None, None]
                target = output_band.at[:, :, pl.ds(out_tile, tile)]
                target[...] = jnp.where(writing, rotated, target[...])
                next_tile = (written // tile + 1) * tile

                @pl.when((end >= tile) & (next_tile % band == 0))
                def flush_full_band():
                    flush(next_tile - band)

                @pl.when(end > tile)
                def carry_into_next_tile():
                    target = output_band.at[:, :, pl.ds(next_tile % band, tile)]
                    target[...] = jnp.where(lanes[None, None] < end - tile,
                                            rotated, neutral)

            lax.cond(count != 0, append_live, lambda: None)
            return written + count

        return lax.fori_loop(0, band // tile, append, written)

    output_band[...] = jnp.broadcast_to(neutral, output_band.shape)
    written = lax.fori_loop(0, (input_end + band - 1) // band, compact_band, jnp.int32(0))
    end = destination.shape[-1] if clear_end is None else clear_end
    lax.fori_loop(written // band, end // band,
                  lambda index, _: flush(index * band), None)
    if clear_end is not None:
        # Match the existing writeback ABI even for a short final band.
        full = (end // band) * (band // tile)

        def tail(index, _):
            start = (index - full) * tile
            copy(output_band.at[:, :, pl.ds(start, tile)],
                 destination.at[pl.ds(row, 1), :, pl.ds(index * tile, tile)])

        lax.fori_loop(full, end // tile, tail, None)


def _compact_sorted_tiles(records, keep, *, interpret=False):
    jobs, planes, width = records.shape
    tile = TILE
    band = min(width, 1024)
    if width < tile or width % band or keep.shape != (jobs, width):
        raise ValueError('expected aligned records and one keep flag per record')
    order = _tile_ordinals(keep)
    survivor_counts = jnp.sum(keep.reshape(jobs, width // tile, tile),
                              axis=(1, 2), dtype=jnp.int32)
    input_ends = jnp.max(jnp.where(keep, jnp.arange(width) + 1, 0), axis=1)
    ends = jnp.pad(input_ends[:, None, None], ((0, 0), (0, 0), (0, 127)))

    def kernel(sorted_rows, ordinals, ends, destination,
               source_band, order_band, output_band, sem):
        job = pl.program_id(0)
        _compact_bands(sorted_rows, ordinals, destination, source_band, order_band,
                       output_band, sem, row=job, order_row=job, input_end=ends[0, 0])

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    packed = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(records.shape, records.dtype),
        in_specs=(hbm, hbm, pl.BlockSpec((None, 1, 128), lambda job: (job, 0, 0))),
        out_specs=hbm, grid=(jobs,),
        scratch_shapes=(pltpu.VMEM((1, planes, band), jnp.uint32),
                        pltpu.VMEM((1, 1, band), jnp.int32),
                        pltpu.VMEM((1, planes, band), jnp.uint32),
                        pltpu.SemaphoreType.DMA),
        compiler_params=pltpu.CompilerParams(dimension_semantics=('parallel',)),
        interpret=interpret, name='s4_source_ordered_compact')(records, order, ends)
    return packed, jax.vmap(_count_tile)(survivor_counts)
