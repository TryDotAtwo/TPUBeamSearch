"""Count and compact exact final records directly from resident tiles."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


OWNED_ORDINAL_PAD = 0xffffffff
OWNED_ORDINAL_INVALID = 0xfffffffe


def scan_final_live_tiles(meta, clean, threshold, *, interpret):
    shards, planes, capacity = meta.shape
    locators_only = planes == 2
    tiles = capacity // 128
    total_tiles = shards * tiles
    padded_tiles = (total_tiles + 127) // 128 * 128
    scores = jnp.pad(meta[:, -2, :].reshape(total_tiles, 128),
                     ((0, padded_tiles - total_tiles), (0, 0)))
    limits = jnp.pad(jnp.repeat(clean[0, :shards], tiles),
                    (0, padded_tiles - total_tiles))[None, :]

    def kernel(score, counts, cutoff, output):
        lanes = jnp.arange(128, dtype=jnp.int32)
        tile = pl.program_id(0) * 128 + lanes
        positions = (tile % tiles)[:, None] * 128 + lanes[None, :]
        live = (tile[:, None] < total_tiles) & (positions < counts[0, :][:, None])
        if locators_only:
            live &= score[...] != jnp.uint32(0xffffffff)
        less = jnp.sum(live & (score[...] < cutoff[0]), axis=1, dtype=jnp.int32)
        equal = jnp.sum(live & (score[...] == cutoff[0]), axis=1, dtype=jnp.int32)
        output[...] = jnp.stack((less, equal)).astype(jnp.uint32)

    counts = pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((2, padded_tiles), jnp.uint32),
        in_specs=(pl.BlockSpec((128, 128), lambda i: (i, 0)),
                  pl.BlockSpec((1, 128), lambda i: (0, i)), pl.BlockSpec((1,))),
        out_specs=pl.BlockSpec((2, 128), lambda i: (0, i)),
        grid=(padded_tiles // 128,), interpret=interpret,
        name='beam_final_live_tile_counts')(scores, limits, threshold)
    return lax.associative_scan(jnp.add, counts, axis=1)


def compact_final_live_tiles(meta, clean, threshold, inclusive, bases, keep, error, *,
             rank, capacity, interpret, compact_ordinals=False):
    """Fill disjoint output tiles, reading each contributing source tile once.

    The exact prefix is searched only at output-tile phase boundaries. Each
    source phase tile has at most 128 records, so it overlaps at most two
    output tiles. Sparse gaps are skipped through a suffix-min pointer table.
    """
    shards, source_planes, source_capacity = meta.shape
    delivery_only = source_planes == 4
    locators_only = source_planes == 2
    if compact_ordinals and not delivery_only:
        raise ValueError('compact owned ordinals require projected delivery metadata')
    payload_planes = 1 if locators_only else 3 if delivery_only else 8
    packed_planes = payload_planes + (1 if compact_ordinals else 3)
    score_plane = source_planes - 2
    tiles_per_shard = source_capacity // 128
    total_tiles = shards * tiles_per_shard
    table_tiles = inclusive.shape[1]
    output_tiles = capacity // 128
    plan_tiles = (output_tiles + 127) // 128 * 128
    source_rank = lax.axis_index('core') if rank is None else jnp.int32(rank)
    low_base = jnp.stack((bases[0, source_rank], bases[2, source_rank]))
    high_base = jnp.stack((bases[1, source_rank], bases[3, source_rank]))
    room = keep[0, 0] - jnp.minimum(low_base, keep[0, 0])
    selected = jnp.where(high_base == 0, jnp.minimum(inclusive[:, -1], room), jnp.uint32(0))
    local_count = jnp.sum(selected, dtype=jnp.uint32)
    bad = ((error[0, 0] != 0) | (keep[1, 0] != 0)
           | (local_count > capacity)
           | (local_count > keep[0, 0]))
    exclusive = jnp.pad(inclusive[:, :-1], ((0, 0), (1, 0)))
    tile_ids = jnp.arange(table_tiles, dtype=jnp.uint32)
    next_live = lax.associative_scan(jnp.minimum,
        jnp.where(inclusive != exclusive, tile_ids[None, :], jnp.uint32(total_tiles)),
        axis=1, reverse=True)
    next_after = jnp.concatenate((next_live[:, 1:],
        jnp.full((2, 1), total_tiles, jnp.uint32)), axis=1)

    # One 6-word plan per output tile: source tile, source skip, count for
    # each phase. Padded/aligned tables avoid scalar HBM gathers inside Pallas.
    output_start = jnp.arange(plan_tiles, dtype=jnp.uint32) * jnp.uint32(128)
    less_need = jnp.minimum(selected[0] - jnp.minimum(output_start, selected[0]), 128)
    equal_start = output_start - jnp.minimum(output_start, selected[0])
    equal_need = jnp.minimum(selected[1] - jnp.minimum(equal_start, selected[1]),
                             128 - less_need)
    need = jnp.stack((less_need, equal_need))
    need = jnp.where((~bad) & (output_start[None, :] < capacity), need, jnp.uint32(0))
    ordinal = jnp.stack((output_start, equal_start))

    def search(_, bounds):
        first, last = bounds
        mid = (first + last) // 2
        prefix = jnp.take_along_axis(inclusive, jnp.minimum(mid, table_tiles - 1), axis=1)
        right = (first < last) & (prefix <= ordinal)
        return jnp.where(right, mid + 1, first), jnp.where((first < last) & ~right, mid, last)

    first = jnp.zeros((2, plan_tiles), jnp.int32)
    last = jnp.full(first.shape, table_tiles, jnp.int32)
    first, _ = lax.fori_loop(0, table_tiles.bit_length(), search, (first, last))
    first = jnp.minimum(first, table_tiles - 1)
    skip = ordinal - jnp.take_along_axis(exclusive, first, axis=1)
    plan = jnp.stack((first[0].astype(jnp.uint32), skip[0], need[0],
                      first[1].astype(jnp.uint32), skip[1], need[1]))
    info = jnp.stack((threshold[0], low_base[0], high_base[0],
                       low_base[1], high_base[1], selected[0]))

    def kernel(resident, live_counts, pointers, plans, params, output,
               source_stage, pointer_stage, sem):
        output_tile = pl.program_id(0)
        lanes = jnp.arange(128, dtype=jnp.int32)
        count_lanes = jnp.arange(clean.shape[1], dtype=jnp.int32)

        def plan_word(row):
            return jnp.sum(jnp.where(lanes == output_tile % 128, plans[row], 0),
                           dtype=jnp.int32)

        less_count, equal_count = plan_word(2), plan_word(5)
        output[...] = jnp.zeros((packed_planes, 128), jnp.uint32)

        for phase in range(2):
            initial_tile = plan_word(3 * phase)
            initial_skip = plan_word(3 * phase + 1)
            count = less_count if phase == 0 else equal_count
            destination_start = jnp.int32(0) if phase == 0 else less_count

            def contribute(state):
                tile, skip_rows, written = state
                shard = tile // tiles_per_shard
                slot = (tile % tiles_per_shard) * 128
                read = pltpu.make_async_copy(
                    resident.at[pl.ds(shard, 1), :, pl.ds(slot, 128)], source_stage, sem)
                read.start()
                read.wait()
                value = source_stage[0]
                limit = jnp.sum(jnp.where(count_lanes == shard, live_counts[0], 0),
                                dtype=jnp.int32)
                score = value[score_plane]
                live = slot + lanes < limit
                if locators_only:
                    live &= score != jnp.uint32(0xffffffff)
                match = live & (score < params[0] if phase == 0 else score == params[0])
                prefix = match.astype(jnp.int32)
                # Explicit shifts avoid empty slices from associative_scan's
                # recursive lowering and keep this scan entirely in VMEM.
                for shift in (1, 2, 4, 8, 16, 32, 64):
                    prefix += jnp.concatenate((jnp.zeros((shift,), jnp.int32), prefix[:-shift]))
                source_count = jnp.sum(match, dtype=jnp.int32)
                take = jnp.minimum(source_count - skip_rows, count - written)
                target = destination_start + written
                wanted = lanes - target + skip_rows + 1
                # Match in the two-axis tile before reducing to source lanes.
                # Rank-one gathers inside this loop abort Mosaic layout inference.
                source_lane = jnp.min(jnp.where(
                    match[None, :] & (prefix[None, :] == wanted[:, None]),
                    lanes[None, :], jnp.int32(127)), axis=1)
                gathered = jnp.take_along_axis(value,
                    jnp.broadcast_to(source_lane[None, :], (source_planes, 128)), axis=1)
                if delivery_only:
                    gathered = jnp.concatenate((gathered[:2], gathered[3:4]), axis=0)
                elif locators_only:
                    gathered = gathered[1:2]
                writing = (lanes >= target) & (lanes < target + take)
                output[:payload_planes, :] = jnp.where(
                    writing[None, :], gathered, output[:payload_planes, :])
                written += take

                def advance():
                    read_pointer = pltpu.make_async_copy(
                        pointers.at[:, pl.ds((tile // 128) * 128, 128)], pointer_stage, sem)
                    read_pointer.start()
                    read_pointer.wait()
                    return jnp.sum(jnp.where(lanes == tile % 128, pointer_stage[phase], 0),
                                   dtype=jnp.int32)

                tile = lax.cond(written < count, advance, lambda: tile)
                return tile, jnp.int32(0), written

            lax.while_loop(lambda state: state[2] < count, contribute,
                           (initial_tile, initial_skip, jnp.int32(0)))

        live = lanes < less_count + equal_count
        equal = lanes >= less_count
        ordinal = (output_tile * 128 + lanes).astype(jnp.uint32)
        ordinal = jnp.where(equal, ordinal - params[5], ordinal)
        base_low = jnp.where(equal, params[3], params[1])
        base_high = jnp.where(equal, params[4], params[2])
        low = base_low + ordinal
        high = base_high + (low < base_low).astype(jnp.uint32)
        if compact_ordinals:
            representable = (high == 0) & (low < jnp.uint32(1 << 31))
            live_ordinal = jnp.where(representable, low, jnp.uint32(OWNED_ORDINAL_INVALID))
            output[payload_planes, :] = jnp.where(live, live_ordinal, jnp.uint32(OWNED_ORDINAL_PAD))
        else:
            output[payload_planes:, :] = jnp.stack((jnp.where(live, low, jnp.uint32(0)),
                                                   jnp.where(live, high, jnp.uint32(0)),
                                                   live.astype(jnp.uint32)))

    packed = pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((packed_planes, capacity), jnp.uint32),
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(clean.shape),
                  pl.BlockSpec(memory_space=pltpu.HBM),
                  pl.BlockSpec((6, 128), lambda i: (0, i // 128)), pl.BlockSpec((6,))),
        out_specs=pl.BlockSpec((packed_planes, 128), lambda i: (0, i)), grid=(output_tiles,),
        scratch_shapes=(pltpu.VMEM((1, source_planes, 128), jnp.uint32),
                        pltpu.VMEM((2, 128), jnp.uint32), pltpu.SemaphoreType.DMA),
        compiler_params=pltpu.CompilerParams(dimension_semantics=('parallel',)),
        interpret=interpret, name='beam_final_parallel_live_tiles')(
            meta, clean, next_after, plan, info)
    error = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(bad.astype(jnp.uint32))
    return packed, error
