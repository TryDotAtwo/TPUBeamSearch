"""HBM-staged compare/exchange primitives for scalable candidate sorting.

Inter-tile passes exchange aligned blocks through HBM. Consecutive passes
whose partners share a tile run together while the tile is in VMEM.
"""
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_hash import hash128_owner, hash128_shard, pallas_route_hashes
from .beam_stream3_capacity import MAX_BANK_CAPACITY, MAX_CANDIDATE_CAPACITY, fits_score_ordinal

_STREAM3_HASH_ORDER = (3, 2, 1, 0, 4, 5, 6)
NATIVE_WINNER_SORT_LIMIT = 8192

def pallas_mark_sorted_unique(data, *, tile_candidates=128, interpret=False):
    """Mark first valid Hash128 in globally sorted 11-plane records.

    Input must be valid-first and Hash128/score/payload sorted. Planes 9/10
    become survivor validity/global sorted position for stable compaction.
    The predecessor tile is read from the original immutable input, so a
    duplicate spanning any number of tiles is suppressed without scan state.
    """
    if data.ndim != 2 or data.shape[0] != 11 or data.dtype != jnp.uint32:
        raise ValueError('data must be uint32 [11,N]')
    n = data.shape[1]
    if (not isinstance(tile_candidates, int) or tile_candidates < 128
            or tile_candidates & (tile_candidates - 1)
            or n < tile_candidates or n % tile_candidates):
        raise ValueError('tile must be a power of two >=128 dividing capacity')

    def kernel(current_ref, previous_ref, output_ref):
        block = pl.program_id(0)
        local = jnp.arange(tile_candidates, dtype=jnp.int32)
        value = current_ref[...]
        prior_tile = previous_ref[...]
        predecessor = local - (local != 0).astype(jnp.int32)
        indices = jnp.broadcast_to(predecessor[None, :], (4, tile_candidates))
        previous = jnp.take_along_axis(value[:4], indices, axis=1)
        last_indices = jnp.full((4, tile_candidates), tile_candidates - 1,
                               dtype=jnp.int32)
        boundary = jnp.take_along_axis(prior_tile[:4], last_indices, axis=1)
        previous = jnp.where((local == 0)[None, :], boundary, previous)
        position = block * tile_candidates + local
        unique = (value[9] != 0) & ((position == 0)
                   | jnp.any(value[:4] != previous, axis=0))
        output_ref[...] = jnp.concatenate((value[:9],
            unique[None, :].astype(jnp.uint32),
            position[None, :].astype(jnp.uint32)), axis=0)

    shape = (11, tile_candidates)
    own = pl.BlockSpec(shape, lambda block: (0, block))
    prior = pl.BlockSpec(shape, lambda block: (0, jnp.maximum(block - 1, 0)))
    return pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct(data.shape, jnp.uint32),
        in_specs=(own, prior), out_specs=own,
        grid=(n // tile_candidates,), interpret=interpret,
        name='beam_external_mark_unique')(data, data)


def _exchange_candidates(value, partner, position, *, key_planes, size, stride,
                         validity_plane):
    less = jnp.zeros(position.shape, jnp.bool_)
    equal = jnp.ones(position.shape, jnp.bool_)
    for plane in key_planes:
        a, b = value[plane], partner[plane]
        if plane == validity_plane:
            a, b = jnp.uint32(1) - a, jnp.uint32(1) - b
        less = less | (equal & (a < b))
        equal = equal & (a == b)
    want_min = (((position & jnp.uint32(size)) == 0)
                == ((position & jnp.uint32(stride)) == 0))
    swap = (want_min & ~less & ~equal) | (~want_min & less)
    return jnp.where(swap[None, :], partner, value)


def _xor_tile_partner(value, local_index, stride):
    """Keep dynamic gathers within one native TPU register along columns."""
    columns = value.shape[1]
    if columns == 128:
        indices = jnp.broadcast_to((local_index ^ jnp.uint32(stride))[None, :], value.shape)
        return jnp.take_along_axis(value, indices, axis=1)

    blocks = tuple(value[:, start:start + 128] for start in range(0, columns, 128))
    if stride >= 128:
        # A high XOR bit changes only the 128-column block index.
        block_xor = stride // 128
        return jnp.concatenate(tuple(blocks[index ^ block_xor] for index in range(len(blocks))),
                               axis=1)

    indices = jnp.broadcast_to(
        (jnp.arange(128, dtype=jnp.uint32) ^ jnp.uint32(stride))[None, :], blocks[0].shape)
    return jnp.concatenate(tuple(jnp.take_along_axis(block, indices, axis=1)
                                 for block in blocks), axis=1)


def pallas_compare_exchange_pass(data, *, key_planes, size, stride,
                                 tile_candidates=128, validity_plane=None,
                                 interpret=False):
    """Apply one global bitonic compare/exchange pass to uint32 SoA data."""
    if data.ndim != 2 or data.dtype != jnp.uint32:
        raise ValueError('data must be uint32 [planes,N]')
    planes, capacity = data.shape
    if (not isinstance(tile_candidates, int) or tile_candidates < 128
            or tile_candidates & (tile_candidates - 1)
            or capacity % tile_candidates):
        raise ValueError('tile must be a power of two >=128 dividing capacity')
    if (not isinstance(size, int) or not isinstance(stride, int)
            or size < 2 or size & (size - 1) or size > capacity
            or stride < 1 or stride & (stride - 1)
            or stride >= size):
        raise ValueError('size and stride must describe a valid bitonic pass')
    key_planes = tuple(key_planes)
    if (not key_planes or any(not isinstance(p, int) or p < 0 or p >= planes
                              for p in key_planes)):
        raise ValueError('key planes must index data')
    if validity_plane is not None and validity_plane not in key_planes:
        raise ValueError('validity plane must be one of the key planes')
    tile_shape = (planes, tile_candidates)
    partner_block_xor = stride // tile_candidates

    def kernel(self_ref, partner_ref, output_ref):
        block = pl.program_id(0)
        local_index = jnp.arange(tile_candidates, dtype=jnp.uint32)
        global_index = (jnp.uint32(block * tile_candidates) + local_index)
        value = self_ref[...]
        if stride < tile_candidates:
            partner = _xor_tile_partner(value, local_index, stride)
        else:
            partner = partner_ref[...]
        output_ref[...] = _exchange_candidates(
            value, partner, global_index, key_planes=key_planes, size=size,
            stride=stride, validity_plane=validity_plane)

    own_spec = pl.BlockSpec(tile_shape, lambda block: (0, block))
    partner_spec = pl.BlockSpec(
        tile_shape,
        lambda block: (0, block ^ partner_block_xor)
        if stride >= tile_candidates else (0, block))
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(data.shape, jnp.uint32),
        in_specs=(own_spec, partner_spec),
        out_specs=own_spec,
        grid=(capacity // tile_candidates,),
        interpret=interpret,
        name=f'beam_external_bitonic_s{size}_d{stride}',
    )(data, data)


def _pallas_tile_sort_passes(data, *, passes, key_planes, tile_candidates,
                             validity_plane, interpret):
    """Run a contiguous section of the network with tile-local partners."""
    def kernel(source, output):
        local = jnp.arange(tile_candidates, dtype=jnp.uint32)
        position = jnp.uint32(pl.program_id(0) * tile_candidates) + local
        value = source[...]
        for size, stride in passes:
            partner = _xor_tile_partner(value, local, stride)
            value = _exchange_candidates(
                value, partner, position, key_planes=key_planes, size=size,
                stride=stride, validity_plane=validity_plane)
        output[...] = value

    tile = pl.BlockSpec((data.shape[0], tile_candidates), lambda block: (0, block))
    return pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(data.shape, jnp.uint32),
        in_specs=(tile,), out_specs=tile, grid=(data.shape[1] // tile_candidates,),
        interpret=interpret, name=f'beam_external_bitonic_tile_s{passes[-1][0]}',
    )(data)


def pallas_external_bitonic_sort(data, *, key_planes, tile_candidates=128,
                                 validity_plane=None, interpret=False):
    """Run the bitonic network with tile-local passes fused between exchanges."""
    if data.ndim != 2 or data.dtype != jnp.uint32:
        raise ValueError('data must be uint32 [planes,N]')
    planes, capacity = data.shape
    if capacity < 2 or capacity & (capacity - 1):
        raise ValueError('capacity must be a power of two')
    if (not isinstance(tile_candidates, int) or tile_candidates < 128
            or tile_candidates & (tile_candidates - 1) or capacity % tile_candidates):
        raise ValueError('tile must be a power of two >=128 dividing capacity')
    key_planes = tuple(key_planes)
    if (not key_planes or any(not isinstance(p, int) or not 0 <= p < planes
                              for p in key_planes)):
        raise ValueError('key planes must index data')
    if validity_plane is not None and validity_plane not in key_planes:
        raise ValueError('validity plane must be one of the key planes')

    local_passes = tuple((size, stride)
                         for size in (1 << k for k in range(1, tile_candidates.bit_length()))
                         for stride in (size >> k for k in range(1, size.bit_length())))
    options = dict(key_planes=key_planes, tile_candidates=tile_candidates,
                   validity_plane=validity_plane, interpret=interpret)
    result = _pallas_tile_sort_passes(data, passes=local_passes, **options)
    size = 2 * tile_candidates
    while size <= capacity:
        stride = size // 2
        while stride >= tile_candidates:
            result = pallas_compare_exchange_pass(
                result, size=size, stride=stride, **options)
            stride //= 2
        local_passes = tuple((size, tile_candidates >> k)
                             for k in range(1, tile_candidates.bit_length()))
        result = _pallas_tile_sort_passes(result, passes=local_passes, **options)
        size *= 2
    return result


def _sort_and_mark_winners(data, *, mode, tile_candidates, interpret):
    if mode == 'stream3':
        keys = (9, 3, 2, 1, 0, 6, 8, 10)
    elif mode == 'stream4':
        keys = (9, 3, 2, 1, 0, 6, 5, 4, 7, 10)
    else:
        raise ValueError('unknown candidate winner order')
    data = pallas_external_bitonic_sort(
        data, key_planes=keys, validity_plane=9,
        tile_candidates=tile_candidates, interpret=interpret)
    return pallas_mark_sorted_unique(
        data, tile_candidates=tile_candidates, interpret=interpret)


def _survivor_ranks(live, tile_candidates):
    """Count predecessors with a device prefix inside and across tiles."""
    tiles = live.reshape((-1, tile_candidates)).astype(jnp.int32)
    prefixes = jax.lax.cumsum(tiles, axis=1)
    tile_counts = prefixes[:, -1]
    totals = jax.lax.associative_scan(jnp.add, tile_counts)
    tile_offsets = (totals - tile_counts)[:, None]
    return (tile_offsets + prefixes - tiles).reshape(live.shape), totals[-1]


def pallas_sort_unique_candidates(data, *, mode, tile_candidates=128, interpret=False):
    """Choose one winner per Hash128 and stably move winners to the front.

    Stream4 chooses by score, full parent index, packed route, then input
    position. A prefix partition retains Hash128 order for the winners and
    the existing relative order of the remaining records.
    """
    data = _sort_and_mark_winners(
        data, mode=mode, tile_candidates=tile_candidates, interpret=interpret)
    live = data[9] != 0
    preceding_live, count = _survivor_ranks(live, tile_candidates)
    source = jnp.arange(data.shape[1], dtype=jnp.int32)
    destination = jnp.where(live, preceding_live, count + source - preceding_live)
    return jnp.zeros_like(data).at[:, destination].set(data, unique_indices=True)


def pallas_external_stream3_dedup(words, payload, count, threshold, *,
                                  valid_mask=None, tile_candidates=128,
                                  interpret=False):
    return _pallas_external_dedup(words,payload,count,threshold,
        mode='stream3',valid_mask=valid_mask,
        tile_candidates=tile_candidates,interpret=interpret)


def pallas_external_stream4_dedup(words,count,threshold,*,valid_mask=None,
                                 tile_candidates=128,interpret=False,
                                 pack_wide_provenance=False,packed_sort_tile_candidates=128,
                                 direct_packed_reconstruction=False):
    """Return S4 winners by score, full uint64 parent index, then route."""
    return _pallas_external_dedup(words,None,count,threshold,
        mode='stream4',valid_mask=valid_mask,
        tile_candidates=tile_candidates,interpret=interpret,
        pack_wide_provenance=pack_wide_provenance,
        packed_sort_tile_candidates=packed_sort_tile_candidates,
        direct_packed_reconstruction=direct_packed_reconstruction)


def pallas_external_stream4_dedup_batch(words, counts, threshold, *, interpret=False):
    """Apply the S4 winner order to independent native sort rows."""
    if not _use_packed_stream4_provenance(words.shape[-1]):
        def dedup(record, count):
            return pallas_external_stream4_dedup(record, count[None], threshold, interpret=interpret)

        return jax.vmap(dedup)(words, counts)

    def live_mask(record, count):
        return _external_live_mask(record, None, count[None], threshold, None, 'stream4', 128)

    return _packed_stream4_prefix(words, jax.vmap(live_mask)(words, counts))


def _native_sort_keys(keys, key_planes):
    columns = jax.lax.sort(tuple(keys[plane] for plane in key_planes),
                           num_keys=len(key_planes), is_stable=False)
    return jnp.stack(tuple(columns[key_planes.index(plane)]
                           for plane in range(keys.shape[0])))


def _first_sorted_group(keys):
    starts = jnp.any(keys[..., 1:] != keys[..., :-1], axis=0)
    return jnp.concatenate((jnp.ones((*starts.shape[:-1], 1), jnp.bool_), starts), axis=-1)


def _compact_winner_ordinals(ordinal, survivor, capacity):
    width = ordinal.size
    positions, size = _survivor_ranks(survivor, 128)
    positions = jnp.where(survivor, positions, width + jnp.arange(width, dtype=jnp.int32))
    selected = jnp.full((width,), capacity, jnp.int32).at[positions].set(
        ordinal.astype(jnp.int32), mode='drop', unique_indices=True)
    return jnp.pad(selected, (0, capacity - width), constant_values=capacity), size


def _read_winner_ordinals(words, selected, size):
    capacity = words.shape[1]
    records = jnp.take(words, selected, axis=1, mode='clip')
    result = jnp.where(selected[None] < capacity, records, _neutral_records(capacity))
    count = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(size.astype(jnp.uint32))
    return result, count


def _use_packed_stream4_provenance(width):
    return width in (4096, NATIVE_WINNER_SORT_LIMIT)


def _packed_stream4_prefix(words, live):
    """Sort by full hash and score, with an exact packed provenance option."""
    jobs, _, width = words.shape
    sentinel = jnp.uint32(0xffffffff)

    def dedup():
        parent_lo, parent_hi, route = words[:, 4], words[:, 5], words[:, 7]
        # All live Cube555 routes have two rank bytes and one action byte.
        # When both ranks fit two bits, their holes can be removed without
        # changing route order. The remaining 20 bits hold the parent low.
        fits = ((parent_hi == 0) & (parent_lo < (1 << 20))
                & ((route & jnp.uint32(0xfffcfc00)) == 0))
        use_packed = jnp.all(~live | fits)
        ordinal = jnp.where(live, jnp.arange(width, dtype=jnp.uint32), sentinel)
        hash_score = tuple(words[:, plane] for plane in (3, 2, 1, 0, 6))
        hash_score = tuple(jnp.where(live, key, sentinel) for key in hash_score)

        def sort_provenance(*provenance):
            keys = (*hash_score, *(jnp.where(live, key, sentinel) for key in provenance), ordinal)
            ordered = jax.lax.sort(keys, num_keys=len(keys), is_stable=False)
            return ordered[-1], _first_sorted_group(jnp.stack(ordered[:4]))

        def packed():
            packed_route = ((route >> 6) & 0xc00) | (route & 0x3ff)
            return sort_provenance((parent_lo << 12) | packed_route)

        # One branch for the batch. A vmap over per-job conditions would
        # execute both sorts and select their results afterwards.
        with jax.named_scope('s4_packed_provenance'):
            ordered, first = jax.lax.cond(use_packed, packed,
                                         lambda: sort_provenance(parent_hi, parent_lo, route))
        compact = jax.vmap(_compact_winner_ordinals, in_axes=(0, 0, None))
        selected, size = compact(ordered, first & (ordered != sentinel), width)
        return jax.vmap(_read_winner_ordinals)(words, selected, size)

    def empty():
        return (jnp.broadcast_to(_neutral_records(width), words.shape),
                jnp.zeros((jobs, 1, 128), jnp.uint32))

    return jax.lax.cond(jnp.any(live), dedup, empty)


def _compact_admitted_ordinals(live, width):
    """Compact increasing source ordinals without building destination ranks."""
    capacity = live.size
    lane = jnp.arange(capacity, dtype=jnp.int32)
    return jax.lax.sort(jnp.where(live, lane, capacity), is_stable=False)[:width]


def _pack_wire_ordinals(ordinal, owner, owner_bucket, survivor, wire_starts, totals,
                       ordinal_bits):
    """Pack owner-ordered live lanes and insert the exact inter-owner gaps."""
    world_size = totals.size
    source_width = ordinal.size
    lane = jnp.arange(source_width, dtype=jnp.uint32)
    sentinel = jnp.uint32(0xffffffff)
    # Original sort order increases monotonically within an owner's span.
    # Reserved ordinals put each gap after its owner's last actual lane.
    stride = jnp.uint32(source_width + 128)
    live_order = jnp.where(survivor, owner_bucket * stride + lane, sentinel)
    packed = jnp.where(survivor, ordinal | (owner << ordinal_bits), sentinel)
    gap_lane = jnp.arange(128, dtype=jnp.uint32)
    gap_end = wire_starts[:-1] + totals[:-1]
    gap = wire_starts[1:] - gap_end
    gap_order = (jnp.arange(world_size - 1, dtype=jnp.uint32)[:, None] * stride
                 + jnp.uint32(source_width) + gap_lane[None, :])
    gap_order = jnp.where(gap_lane[None, :] < gap[:, None], gap_order, sentinel)
    dummy = jnp.full((128 * (world_size - 1),), sentinel, jnp.uint32)
    _, ordered = jax.lax.sort_key_val(
        jnp.concatenate((live_order, gap_order.reshape(-1))),
        jnp.concatenate((packed, dummy)), is_stable=False)
    return ordered


def _select_hash_winners(keys, live, key_planes, widths, select, empty, *, interpret,
                         prepare_sort=None, native_sort_limit=NATIVE_WINNER_SORT_LIMIT,
                         append_position=True, native_order=None, compact_by_sort=False,
                         sort_tile_candidates=128):
    """Select winners inside the smallest sort width that holds admitted keys."""
    capacity = keys.shape[1]
    ordinal = jnp.arange(capacity, dtype=jnp.int32)
    sentinel = jnp.uint32(0xffffffff)
    if append_position:
        keys = jnp.concatenate((keys, ordinal[None].astype(jnp.uint32)))

    def select_width(width):
        def winners():
            if width == capacity:
                # Masking keeps every live key at its original ordinal.
                # The full-width sort needs no admission compaction.
                compact_keys = jnp.where(live[None], keys, sentinel)
            else:
                with jax.named_scope('bounded_winner_ordinals'):
                    if compact_by_sort:
                        source = _compact_admitted_ordinals(live, width)
                    else:
                        positions, _ = _survivor_ranks(live, 128)
                        positions = jnp.where(live, positions, capacity + ordinal)
                        source = jnp.full((width,), capacity, jnp.int32).at[positions].set(
                            ordinal, mode='drop', unique_indices=True)
                    compact_keys = jnp.take(keys, source, axis=1, mode='clip')
                    compact_keys = jnp.where(source[None] < capacity, compact_keys, sentinel)
            if prepare_sort is not None:
                compact_keys = prepare_sort(compact_keys)
            if width <= native_sort_limit:
                if native_order is not None:
                    ordered, first = native_order(compact_keys, key_planes)
                    return select(ordered, first & (ordered[-1] != sentinel))
                sorted_keys = _native_sort_keys(compact_keys, key_planes)
            else:
                sorted_keys = pallas_external_bitonic_sort(
                    compact_keys, key_planes=key_planes, tile_candidates=sort_tile_candidates,
                    interpret=interpret)
            # Padding sorts after even an all-ones live hash. Callers that
            # omit the ordinal must reserve the sentinel in the last plane.
            first = _first_sorted_group(sorted_keys[:4])
            survivor = first & (sorted_keys[-1] != sentinel)
            return select(sorted_keys, survivor)
        return winners

    if len(widths) == 1:
        return jax.lax.cond(jnp.any(live), select_width(capacity), empty)
    admitted = jnp.sum(live, dtype=jnp.int32)

    def sort_live():
        branch = jnp.sum(admitted > jnp.asarray(widths[:-1], jnp.int32), dtype=jnp.int32)
        return jax.lax.switch(branch, tuple(map(select_width, widths)))

    return jax.lax.cond(admitted != 0, sort_live, empty)


def _external_hash_prefix(words, keys, live, key_planes, widths, *, interpret,
                          sort_tile_candidates=128):
    """Rebuild the records as a contiguous Hash128-ordered prefix."""
    capacity = words.shape[1]

    def compact(sorted_keys, survivor):
        return _compact_winner_ordinals(sorted_keys[-1], survivor, capacity)

    def empty():
        return jnp.full((capacity,), capacity, jnp.int32), jnp.int32(0)

    selected, size = _select_hash_winners(
        keys, live, key_planes, widths, compact, empty, interpret=interpret,
        sort_tile_candidates=sort_tile_candidates)
    return _read_winner_ordinals(words, selected, size)


def _direct_packed_s4_prefix(keys, live, *, interpret, sort_tile_candidates):
    """Keep ordered six-word winners and decode the complete S4 records."""
    width = keys.shape[1]

    def compact(sorted_keys, survivor):
        positions, size = _survivor_ranks(survivor, 128)
        lanes = jnp.arange(width, dtype=jnp.int32)
        positions = jnp.where(survivor, positions, width + lanes)
        packed = jnp.zeros_like(sorted_keys).at[:, positions].set(
            sorted_keys, mode='drop', unique_indices=True)
        low, high = packed[4:]
        parent = (low >> 11) | ((high & 31) << 21)
        route = ((low & 0x700) << 8) | ((low & 0xe0) << 3) | (low & 31)
        score = jnp.where(lanes < size, high >> 5, jnp.uint32(0xffffffff))
        meta = jnp.stack((parent, jnp.zeros_like(parent), score, route))
        count = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(size.astype(jnp.uint32))
        return jnp.concatenate((packed[:4], meta)), count

    def empty():
        return _neutral_records(width), jnp.zeros((1, 128), jnp.uint32)

    return _select_hash_winners(
        keys, live, (3, 2, 1, 0, 5, 4), (width,), compact, empty,
        interpret=interpret, append_position=False, sort_tile_candidates=sort_tile_candidates)


def _external_live_mask(words, payload, count, threshold, valid_mask, mode, tile_candidates,
                        *, implicit_ordinals=False):
    if words.ndim != 2 or words.shape[0] != 8 or words.dtype != jnp.uint32:
        raise ValueError('words must be uint32 [8,N]')
    n = words.shape[1]
    # The exact A/B union can sort both full siblings as one stream.
    max_capacity = 2 * MAX_BANK_CAPACITY if mode == 'stream4' else 16384
    if (n < 128 or n > max_capacity or n & (n - 1)
            or tile_candidates != 128):
        raise ValueError(
            f'capacity must be power of two in [128,{max_capacity}], tile=128')
    if mode == 'stream3' and not implicit_ordinals:
        if payload is None or payload.shape != (1, n) or payload.dtype != jnp.uint32:
            raise ValueError('payload must be uint32 [1,N]')
    if valid_mask is None:
        valid_mask = jnp.ones((1,n),jnp.uint32)
    if valid_mask.shape != (1,n) or valid_mask.dtype != jnp.uint32:
        raise ValueError('valid_mask must be uint32 [1,N]')
    if any(x.shape != (1,) or x.dtype != jnp.uint32 for x in (count, threshold)):
        raise ValueError('count and threshold must be uint32 [1]')
    return ((jnp.arange(n, dtype=jnp.uint32) < count[0]) & (valid_mask[0] != 0)
            & (words[6] <= threshold[0]))


def _stream3_sort_widths(capacity):
    # Small branches avoid wide networks after S3 thresholding.
    return tuple(dict.fromkeys((max(128, capacity // 8), max(128, capacity // 2), capacity)))


def _stream3_sort_args(words, payload):
    return jnp.concatenate((words[:4], words[6:7], payload)), _stream3_sort_widths(words.shape[1])


def _pallas_external_dedup(words,payload,count,threshold,*,mode,
                          valid_mask=None,tile_candidates=128,interpret=False,
                          pack_wide_provenance=False,packed_sort_tile_candidates=128,
                          direct_packed_reconstruction=False):
    """Threshold and emit one record per Hash128 as an ordered prefix."""
    live = _external_live_mask(words, payload, count, threshold, valid_mask,
                               mode, tile_candidates)
    if mode == 'stream3':
        keys, widths = _stream3_sort_args(words, payload)
        return _external_hash_prefix(words, keys, live, _STREAM3_HASH_ORDER,
                                     widths, interpret=interpret)
    if _use_packed_stream4_provenance(words.shape[1]):
        records, counts = _packed_stream4_prefix(words[None], live[None])
        return records[0], counts[0]

    widths = (words.shape[1],)

    def full_provenance():
        return _external_hash_prefix(words, words, live, (3, 2, 1, 0, 6, 5, 4, 7, 8),
                                     widths, interpret=interpret)

    if not pack_wide_provenance:
        return full_provenance()

    parent, parent_hi, score, route = words[4:]
    route_mask = jnp.uint32(0x0007071f)
    fits = ((parent_hi == 0) & (parent < (1 << 26)) & (score < (1 << 27))
            & ((route & ~route_mask) == 0))

    def packed_provenance():
        # Preserve numeric route order while storing 3+3+5 bits. The two
        # comparison words order the score, 26 parent bits, then 11 route bits.
        route_key = ((route >> 8) & 0x700) | ((route >> 3) & 0xe0) | (route & 0x1f)
        low = (parent << 11) | route_key
        high = (score << 5) | (parent >> 21)
        keys = jnp.concatenate((words[:4], low[None], high[None]))

        def read_original():
            return _external_hash_prefix(words, keys, live, (3, 2, 1, 0, 5, 4, 6),
                                         widths, interpret=interpret,
                                         sort_tile_candidates=packed_sort_tile_candidates)

        if not direct_packed_reconstruction:
            return read_original()

        def reconstruct():
            return _direct_packed_s4_prefix(
                keys, live, interpret=interpret, sort_tile_candidates=packed_sort_tile_candidates)

        # One spare high bit leaves an unambiguous sentinel even for max hash.
        return jax.lax.cond(jnp.all(~live | (score < (1 << 26))), reconstruct, read_original)

    with jax.named_scope('s4_wide_provenance'):
        return jax.lax.cond(jnp.all(~live | fits), packed_provenance, full_provenance)


def _neutral_records(width):
    neutral = jnp.where(jnp.arange(8)[:, None] == 6, jnp.uint32(0xffffffff), jnp.uint32(0))
    return jnp.broadcast_to(neutral, (8, width))


def _validate_stream3_rank(local_rank, world_size):
    if not isinstance(world_size, int) or not 1 <= world_size <= 256:
        raise ValueError('invalid world_size')
    if local_rank is not None and not 0 <= local_rank < world_size:
        raise ValueError('invalid local_rank')


def pallas_external_stream3_split(words, owners, count, *, local_rank,
                                  world_size, packed_peer_payload=False,
                                  pack_local_with_peers=False, interpret=False):
    """Partition a live prefix into local and owner-ordered remote records.

    Count is aligned [1,128], lane zero; owners must be < world_size.
    Preserve the input order within every owner. ``interpret`` keeps the
    existing caller ABI. The prefix and scatter run on XLA. In packed mode,
    the second result contains aligned ICI segments and the last two results
    are DMA counts and sender-local count/offset controls in peer epoch order.
    With ``pack_local_with_peers``, the first result is a view of that workspace
    and only its counted prefix contains local records.
    """
    _validate_stream3_rank(local_rank, world_size)
    if pack_local_with_peers and not packed_peer_payload:
        raise ValueError('shared local workspace requires packed peer payload')
    if words.ndim != 2 or words.shape[0] != 8 or words.dtype != jnp.uint32:
        raise ValueError('words must be uint32 [8,N]')
    n = words.shape[1]
    if n < 128 or n > 16384 or n & (n-1):
        raise ValueError('capacity must be power of two in [128,16384]')
    if owners.shape != (1, n) or owners.dtype != jnp.uint32:
        raise ValueError('owners must be uint32 [1,N]')
    if count.shape != (1, 128) or count.dtype != jnp.uint32:
        raise ValueError('count must be uint32 [1,128]')
    owner = owners[0]
    live = (jnp.arange(n, dtype=jnp.uint32) < count[0,0]) & (owner < world_size)
    return _split_stream3_lanes(words, owner, live, capacity=n,
        local_rank=local_rank, world_size=world_size,
        packed_peer_payload=packed_peer_payload, pack_local_with_peers=pack_local_with_peers,
        interpret=interpret)


def _split_stream3_lanes(words, owner, live, *, capacity, local_rank, world_size,
                         packed_peer_payload, pack_local_with_peers, interpret):
    from .beam_collector import stable_bucket_positions

    n = capacity
    width = ((world_size + 128) // 128) * 128
    rank = jnp.asarray(jax.lax.axis_index('core') if local_rank is None
                       else local_rank, jnp.uint32)
    is_local = owner == rank
    # Local records occupy bucket zero. Remote buckets preserve absolute
    # owner order with the local owner omitted.
    shifted = owner + (owner < rank).astype(jnp.uint32)
    buckets = jnp.where(is_local, jnp.uint32(0), shifted)
    destination, totals, ends = stable_bucket_positions(
        buckets, live, shard_count=world_size, interpret=interpret)
    local_count = totals[0]
    route = (rank << 16) | (owner << 8) | (words[7] & 255)
    records = jnp.concatenate((words[:7], route[None]), axis=0)
    if not pack_local_with_peers:
        empty = _neutral_records(n)
        local_index = jnp.where(live & is_local, destination, jnp.int32(n))
        local = empty.at[:,local_index].set(records, mode='drop')

    peer = jnp.arange(world_size, dtype=jnp.uint32)
    # At the local owner index the cumulative remote count is unchanged.
    end_bucket = peer + (peer < rank).astype(jnp.uint32)
    counts = jnp.where(peer == rank, jnp.uint32(0), totals[end_bucket])
    lc = jnp.pad(local_count[None], (0,width - 1))[None]
    if packed_peer_payload:
        padded = (counts + jnp.uint32(127)) & jnp.uint32(0xffffff80)
        starts = jnp.cumsum(padded, dtype=jnp.uint32) - padded
        if pack_local_with_peers:
            starts += (local_count + jnp.uint32(127)) & jnp.uint32(0xffffff80)
        # Replace the original bucket base with the aligned ICI start. Live
        # slots stay disjoint and preserve their original order within owner.
        safe_owner = jnp.where(live, owner, jnp.uint32(0))
        owner_bases = (ends - totals)[end_bucket].astype(jnp.int32)
        wire_index = destination - owner_bases[safe_owner] + starts[safe_owner].astype(jnp.int32)
        wire_width = n + 128 * (world_size - 1)
        if pack_local_with_peers:
            wire_index = jnp.where(is_local, destination, wire_index)
            wire_live = live
        else:
            wire_live = live & ~is_local
        wire_index = jnp.where(wire_live, wire_index,
                               wire_width + jnp.arange(live.size, dtype=jnp.int32))
        wire = _neutral_records(wire_width).at[:,wire_index].set(
            records, mode='drop', unique_indices=True)
        if pack_local_with_peers:
            local = wire[:, :n]
        peers = (rank + peer[1:]) % jnp.uint32(world_size)
        dma_counts = jnp.zeros((world_size - 1, 128), jnp.uint32).at[:,0].set(counts[peers])
        return local, wire, lc, dma_counts, dma_counts.at[:,1].set(starts[peers])

    remote_index = jnp.where(live & ~is_local, destination - local_count.astype(jnp.int32),
                             jnp.int32(n))
    remote = empty.at[:,remote_index].set(records, mode='drop')
    remote_ends = ends[end_bucket] - local_count
    counts = jnp.pad(counts, (0,width - world_size))[None]
    offsets = jnp.pad(remote_ends, (1,width - world_size - 1))[None]
    return local, remote, lc, counts, offsets


def _pack_stream3_winners(words, payload, live, *, local_rank, world_size, interpret):
    capacity = words.shape[1]
    keys, widths = _stream3_sort_args(words, payload)

    def pack(sorted_keys, survivor):
        owner = hash128_owner(sorted_keys[:4], world_size)
        ordinal = jnp.where(survivor, sorted_keys[-1], jnp.uint32(0)).astype(jnp.int32)
        records = jnp.take(words, ordinal, axis=1, mode='clip')
        _, wire, local_count, peer_counts, controls = _split_stream3_lanes(
            records, owner, survivor, capacity=capacity,
            local_rank=local_rank, world_size=world_size, packed_peer_payload=True,
            pack_local_with_peers=True, interpret=interpret)
        return wire, local_count, peer_counts, controls

    def empty():
        wire = _neutral_records(capacity + 128 * (world_size - 1))
        local_count = jnp.zeros((1, ((world_size + 128) // 128) * 128), jnp.uint32)
        peer_controls = jnp.zeros((world_size - 1, 128), jnp.uint32)
        return wire, local_count, peer_controls, peer_controls

    wire, local_count, peer_counts, controls = _select_hash_winners(
        keys, live, _STREAM3_HASH_ORDER, widths, pack, empty, interpret=interpret)
    return wire[:, :capacity], wire, local_count, peer_counts, controls


def _projected_stream3_order(words, keys, key_planes, *, bins, buckets):
    """Sort route, a leading Hash128 prefix and all score/ordinal bits.

    Coordinates are derived from the input ABI. All records sharing a
    route and prefix are contiguous. If any run contains different full
    hashes, resolve the entire job with the original comparator before
    removing any candidate. Neither a score rank nor a float is needed.
    """
    lane_bits = (words.shape[1] - 1).bit_length()
    route_bits = (buckets - 1).bit_length()
    # bins.bit_length() reserves one unused score code for all-ones padding.
    spill = max(0, int(bins).bit_length() + lane_bits - 32)
    if not 0 < route_bits < 32 or spill + route_bits > 32:
        raise ValueError("S3 projection must retain all of the leading hash word")
    sentinel = jnp.uint32(0xffffffff)
    h2, h3, route, score, lane = keys[2], keys[3], keys[4], keys[5], keys[6]
    live = lane != sentinel
    prefix_mask = jnp.uint32(0xffffffff ^ ((1 << spill) - 1))
    hi = (route << (32 - route_bits)) | (h3 >> route_bits)
    middle = ((h3 << (32 - route_bits)) | ((h2 >> route_bits) & prefix_mask)
              | (score >> (32 - lane_bits)))
    lo = (score << lane_bits) | lane
    hi, middle, lo = jax.lax.sort(
        tuple(jnp.where(live, part, sentinel) for part in (hi, middle, lo)),
        num_keys=3, is_stable=False)
    # Either split word can be 0xffffffff on its own for a legal record.
    present = (middle != sentinel) | (lo != sentinel)
    ordinal = lo & jnp.uint32(words.shape[1] - 1)
    prefix = middle & prefix_mask
    same = (hi[1:] == hi[:-1]) & (prefix[1:] == prefix[:-1])
    low = jnp.take(words[:3], ordinal.astype(jnp.int32), axis=1, mode="clip")
    alias = jnp.any(same & present[1:] & jnp.any(low[:, 1:] != low[:, :-1], axis=0))
    invalid = jnp.any(live & (score >= jnp.uint32(bins)))

    def exact():
        ordered = _native_sort_keys(keys, key_planes)
        return jnp.stack((ordered[4], ordered[6])), _first_sorted_group(ordered[:4])

    def verified():
        rows = jnp.stack((hi >> (32 - route_bits), ordinal))
        return jnp.where(present[None], rows, sentinel), jnp.pad(~same, (1, 0), constant_values=True)

    return jax.lax.cond(alias | invalid, exact, verified)


def _rank11_stream3_order(words, keys, key_planes):
    """Compare route7/hash32/rank11/lane14, with a full local fallback.

    keys contains admitted rows (possibly compacted) and the original lane
    as its last plane. Only that lane indexes the original candidate records.
    """
    sentinel = jnp.uint32(0xffffffff)
    high, route, score, lane = keys[3], keys[4], keys[5], keys[6]
    live = lane != sentinel
    # BF16 represents every integer below 256. Its positive codes from
    # BF16(256) = 0x4380 upwards are monotone. An 11-bit rank ends at
    # (0x4380 - 256) + 2047 = 0x4a7f, below 2**24, so the f32 conversion
    # of *any accepted integer* is exact. Reject 257 and all other gaps.
    bits = jax.lax.bitcast_convert_type(score.astype(jnp.float32), jnp.uint32)
    rank = jnp.where(score < 256, score, (bits >> 16) - jnp.uint32(0x4380 - 256))
    hi = (route << 25) | (high >> 7)
    lo = jnp.where(live, (high << 25) | (rank << 14) | lane, sentinel)
    fits = (((bits & 0xffff) == 0) & (rank < (1 << 11)) & (route < (1 << 7))
            & (lane < (1 << 14)) & (lo != sentinel))
    hi, lo = jax.lax.sort((hi, lo), num_keys=2, is_stable=False)

    # A live hi can be all ones. Only lo reserves that code for padding.
    present = lo != sentinel
    ordinal = lo & jnp.uint32(0x3fff)
    same = (hi[1:] == hi[:-1]) & ((lo[1:] >> 25) == (lo[:-1] >> 25))
    # Check every adjacent pair in every prefix run before dropping repeats.
    low = jnp.take(words[:3], ordinal.astype(jnp.int32), axis=1, mode='clip')
    different = jnp.any(low[:, 1:] != low[:, :-1], axis=0)
    alias = jnp.any(same & present[1:] & present[:-1] & different)

    def exact():
        ordered = _native_sort_keys(keys, key_planes)
        return jnp.stack((ordered[4], ordered[6])), _first_sorted_group(ordered[:4])

    def verified():
        ordered = jnp.where(present[None], jnp.stack((hi >> 25, ordinal)), sentinel)
        return ordered, jnp.pad(~same, (1, 0), constant_values=True)

    return jax.lax.cond(jnp.any(live & ~fits) | alias, exact, verified)


def pack_stream3_shard_directory(words, payload, count, threshold, *, local_rank,
                                 world_size, shard_count, valid_mask=None,
                                 ordinal_key_bounds=None, hash_prefix_min_width=None,
                                 interpret=False):
    """Pack records after exact source-ring dedup and owner/shard ordering.

    An implicit payload uses the original lane as the tie key. That form
    requires the producer's live mask. With ordinal_key_bounds it also
    requires the producer to have validated each live key and lane against
    the supplied bins and logical pitch. At the requested minimum width,
    the implicit radix path checks a short sort key against the full hash.
    """
    _validate_stream3_rank(local_rank, world_size)
    if type(shard_count) is not int or not 1 <= shard_count <= 127:
        raise ValueError('shard directory requires 1..127 shards')
    implicit = payload is None
    if implicit and valid_mask is None:
        raise ValueError('implicit candidate ordinals require a live mask')
    live = _external_live_mask(words, payload, count, threshold, valid_mask, 'stream3', 128,
                               implicit_ordinals=implicit)
    capacity = words.shape[1]
    wire_width = capacity + 128 * (world_size - 1)
    buckets = world_size * shard_count
    sentinel = jnp.uint32(0xffffffff)
    ordinal_bits = (capacity - 1).bit_length()
    rank = jnp.asarray(jax.lax.axis_index('core') if local_rank is None
                       else local_rank, jnp.uint32)
    peers = (rank + jnp.arange(1, world_size, dtype=jnp.uint32)) % jnp.uint32(world_size)
    peer_buckets = peers + (peers < rank).astype(jnp.uint32)
    widths = _stream3_sort_widths(capacity)
    # The gap sort needs a unique u32 below the padding sentinel per
    # (owner, lane-or-gap). The response carries the original ordinal
    # and owner in another u32. Neither bound depends on a puzzle profile.
    native_pack = (implicit and not interpret and world_size > 1
                   and world_size * (capacity + 128) <= 0xffffffff
                   and (world_size << ordinal_bits) <= 0xffffffff)

    def add_route(keys):
        owner = hash128_owner(keys[:4], world_size)
        shard = hash128_shard(keys[:4], shard_count)
        # Bucket zero is local. Other owner buckets ascend with self omitted.
        owner_bucket = jnp.where(owner == rank, 0, owner + (owner < rank).astype(jnp.uint32))
        route = owner_bucket * jnp.uint32(shard_count) + shard
        route = jnp.where(keys[-1] != sentinel, route, sentinel)
        return jnp.concatenate((keys[:4], route[None], keys[4:]))

    def pack(route, sorted_ordinal, survivor, *, radix=None):
        width = route.size
        lane = jnp.arange(width, dtype=jnp.int32)
        prior, _ = _survivor_ranks(survivor, 128)
        after = prior + survivor.astype(jnp.int32)
        if buckets <= 512 and width >= 2048:
            with jax.named_scope('s3_sorted_route_ends'):
                # Each bucket's upper bound is in the first tile whose last
                # route exceeds it. Query just that tile instead of scattering
                # run ends over the full sort width and filling empty buckets.
                tiles = route.reshape(-1, 128)
                bucket = jnp.arange(buckets, dtype=jnp.uint32)[:, None]
                tile = jnp.sum(tiles[:, -1] <= bucket, axis=1, dtype=jnp.int32)
                routes = jnp.take(tiles, tile, axis=0, mode='clip')
                end = tile * 128 + jnp.sum(routes <= bucket, axis=1, dtype=jnp.int32)
                # At the end of a full sort, take clips to the last prefix.
                ends = jnp.where(end > 0, jnp.take(after, jnp.maximum(0, end - 1), mode='clip'), 0)
        else:
            run_end = (route != sentinel) & (route != jnp.pad(route[1:], (0, 1),
                                                              constant_values=sentinel))
            bucket_index = jnp.where(run_end, route.astype(jnp.int32), buckets + lane)
            ends = jnp.zeros((buckets,), jnp.int32).at[bucket_index].set(
                after, mode='drop', unique_indices=True)
            ends = jax.lax.associative_scan(jnp.maximum, ends)
        starts = jnp.pad(ends[:-1], (1, 0))
        counts = (ends - starts).reshape(world_size, shard_count).astype(jnp.uint32)
        totals = jnp.sum(counts, axis=1, dtype=jnp.uint32)
        directory = jnp.pad(jnp.concatenate((totals[:, None], counts), axis=1),
                            ((0, 0), (0, 127 - shard_count)))
        aligned = (totals + jnp.uint32(127)) & jnp.uint32(0xffffff80)
        wire_starts = jnp.cumsum(aligned, dtype=jnp.uint32) - aligned
        owner_bucket = jnp.where(survivor, route, jnp.uint32(0)) // jnp.uint32(shard_count)
        owner = jnp.where(owner_bucket == 0, rank,
                          owner_bucket - (owner_bucket <= rank).astype(jnp.uint32))
        ordinal = jnp.where(survivor, sorted_ordinal, jnp.uint32(0))
        if radix is not None:
            ordinal = ordinal % radix
        # Owner spans round up by less than 128 each.
        packed_width = width + 128 * (world_size - 1)
        with jax.named_scope('s3_wire_ordinals'):
            if native_pack:
                packed = _pack_wire_ordinals(ordinal, owner, owner_bucket, survivor,
                                             wire_starts, totals, ordinal_bits)
            else:
                owner_gaps = wire_starts.astype(jnp.int32) - starts[::shard_count]
                if world_size <= 4:
                    gap = owner_gaps[0]
                    for bucket in range(1, world_size):
                        gap = jnp.where(owner_bucket == bucket, owner_gaps[bucket], gap)
                else:
                    gap = owner_gaps[owner_bucket]
                position = jnp.where(survivor, prior + gap, packed_width + lane)
                packed = ordinal | (owner << ordinal_bits)
                packed = jnp.full((packed_width,), sentinel, jnp.uint32).at[position].set(
                    packed, mode='drop', unique_indices=True)
            occupied = packed != sentinel
            ordinal = (packed & jnp.uint32(capacity - 1)).astype(jnp.int32)
            records = jnp.take(words, ordinal, axis=1, mode='clip')
            owner = packed >> ordinal_bits
            route_word = (rank << 16) | (owner << 8) | (records[7] & 255)
            records = jnp.concatenate((records[:7], route_word[None]))
            wire = jnp.where(occupied[None], records, _neutral_records(packed_width))
        if packed_width < wire_width:
            wire = jnp.concatenate((wire, _neutral_records(wire_width - packed_width)), axis=1)
        peer_directory = directory[peer_buckets]
        send_controls = jnp.zeros_like(peer_directory).at[:, 0].set(peer_directory[:, 0])
        send_controls = send_controls.at[:, 1].set(wire_starts[peer_buckets])
        return wire, directory[:1], peer_directory, send_controls

    def empty():
        local = jnp.zeros((1, 128), jnp.uint32)
        peer = jnp.zeros((world_size - 1, 128), jnp.uint32)
        return _neutral_records(wire_width), local, peer, peer

    def generic(*, rank11=False, projected=False):
        key_parts = (words[:4], words[6:7])
        key_order = (4, 3, 2, 1, 0, 5, 6)
        if not implicit:
            key_parts += (payload,)
            key_order += (7,)
        keys = jnp.concatenate(key_parts)

        def rank11_order(compact, planes):
            with jax.named_scope('s3_checked_rank11'):
                return _rank11_stream3_order(words, compact, planes)

        def projected_order(compact, planes):
            with jax.named_scope('s3_checked_projection'):
                return _projected_stream3_order(words, compact, planes, bins=bins, buckets=buckets)

        native = projected_order if projected else (rank11_order if rank11 else None)
        return _select_hash_winners(
            keys, live, key_order, widths,
            lambda keys, survivor: pack(keys[0 if native else 4], keys[-1], survivor), empty,
            interpret=interpret, prepare_sort=add_route, native_sort_limit=16384,
            compact_by_sort=native_pack, native_order=native)

    if ordinal_key_bounds is None:
        return generic()
    bins, pitch = ordinal_key_bounds
    if (native_pack and buckets <= 1 << 7 and 0 < pitch <= capacity <= 1 << 14
            and os.environ.get('TPUBS_EXPERIMENTAL_S3_RANK11') == '1'):
        return generic(rank11=True)
    if (native_pack and hash_prefix_min_width is None and 0 < bins <= 0xffffffff
            and 0 < pitch <= capacity <= MAX_CANDIDATE_CAPACITY
            and (buckets - 1).bit_length() + max(0, int(bins).bit_length() + ordinal_bits - 32) <= 32):
        return generic(projected=True)
    if not fits_score_ordinal(bins, pitch, capacity):
        return generic()

    ordinal = jnp.arange(capacity, dtype=jnp.uint32)
    radix = jnp.uint32(pitch)

    def checked_prefix_order(keys, key_planes):
        def exact():
            ordered = _native_sort_keys(keys, key_planes)
            return ordered[-2:], _first_sorted_group(ordered[:4])

        if keys.shape[1] < hash_prefix_min_width:
            return exact()

        with jax.named_scope('s3_checked_hash_prefix'):
            route, high_hi, high_lo, score_lane = jax.lax.sort(
                (keys[4], keys[3], keys[2], keys[5]), num_keys=4, is_stable=False)
            first = _first_sorted_group(jnp.stack((route, high_hi, high_lo)))
            live_order = score_lane != sentinel
            # An entire route/high64 run is contiguous. If adjacent live
            # members differ in the low words, restore exact full ordering.
            source = jnp.where(live_order, score_lane % radix, jnp.uint32(0))
            low = jnp.take(words[:2], source.astype(jnp.int32), axis=1, mode='clip')
            mismatch = jnp.any(low[:, 1:] != low[:, :-1], axis=0)
            alias = jnp.any(~first[1:] & live_order[1:] & live_order[:-1] & mismatch)
            return jax.lax.cond(alias, exact, lambda: (jnp.stack((route, score_lane)), first))

    def packed_ordinal():
        key = words[6] * radix + ordinal
        keys = jnp.concatenate((words[:4], key[None]))
        return _select_hash_winners(
            keys, live, (4, 3, 2, 1, 0, 5), widths,
            lambda keys, survivor: pack(keys[-2], keys[-1], survivor, radix=radix), empty,
            interpret=interpret, prepare_sort=add_route, native_sort_limit=16384,
            append_position=False, compact_by_sort=native_pack, native_order=(
                checked_prefix_order if implicit and hash_prefix_min_width is not None else None))

    if implicit:
        return packed_ordinal()
    base = payload[0, 0]
    has_ordinal_order = ((ordinal < radix) & (words[6] < jnp.uint32(bins))
                         & (payload[0] == base + ordinal) & (payload[0] >= base))
    return jax.lax.cond(jnp.all(~live | has_ordinal_order), packed_ordinal, generic)


def pallas_external_stream3(words, payload, count, threshold, *, local_rank,
                            world_size, valid_mask=None, packed_peer_payload=False,
                            pack_local_with_peers=False, shard_count=None, interpret=False):
    """S3 threshold/dedup then real owner and split, before collector/RDMA.

    Candidate parent/move metadata must already correspond to each payload.
    The optional directory sorts each packed owner span by collector shard
    and carries its shard counts in count-tile lanes 1 through shard_count.
    """
    if shard_count is not None:
        if not (packed_peer_payload and pack_local_with_peers):
            raise ValueError('shard directory requires shared packed payload')
        wire, local_count, peer_counts, controls = pack_stream3_shard_directory(
            words, payload, count, threshold, valid_mask=valid_mask, local_rank=local_rank,
            world_size=world_size, shard_count=shard_count, interpret=interpret)
        return wire[:, :words.shape[1]], wire, local_count, peer_counts, controls
    if packed_peer_payload and pack_local_with_peers:
        _validate_stream3_rank(local_rank, world_size)
        live = _external_live_mask(words, payload, count, threshold, valid_mask,
                                   'stream3', 128)
        return _pack_stream3_winners(words, payload, live, local_rank=local_rank,
                                     world_size=world_size, interpret=interpret)
    unique, amount = pallas_external_stream3_dedup(
        words, payload, count, threshold, valid_mask=valid_mask,
        interpret=interpret)
    routing = pallas_route_hashes(unique[:4], world_size=world_size,
                                  shard_count=1, interpret=interpret)
    return pallas_external_stream3_split(unique, routing[:1], amount,
        local_rank=local_rank, world_size=world_size,
        packed_peer_payload=packed_peer_payload,
        pack_local_with_peers=pack_local_with_peers, interpret=interpret)
