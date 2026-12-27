"""Serialized collector reference and experimental Pallas building blocks.

One logical shard has two resident siblings. This module does not publish
dirty counts to concurrent consumers; a device implementation must complete
record stores before committing counts. No group splitting or spill fallback.
"""
from dataclasses import dataclass
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    import jax


@dataclass(frozen=True)
class Reservation:
    buffer: int | None
    offset: int
    dirty: tuple[int, int]
    fatal_overflow: bool


def reserve_group(*, capacity, clean, dirty, processing, current, amount):
    """Choose current if writable and fitting, otherwise its sole sibling.

    Inputs are validated host scalars; fatal overflow leaves counts untouched.
    Empty groups are no-ops even if both buffers are full or processing.
    """
    if (not isinstance(capacity, int) or not 0 < capacity <= 0xffffffff
            or not isinstance(amount, int) or not 0 <= amount <= 0xffffffff
            or current not in (0,1)
            or len(clean) != 2 or len(dirty) != 2 or len(processing) != 2):
        raise ValueError('invalid collector geometry')
    if any(not isinstance(x,int) or x < 0 for x in (*clean,*dirty)):
        raise ValueError('invalid resident counts')
    if any(clean[i]+dirty[i] > capacity for i in (0,1)):
        raise ValueError('resident counts exceed capacity')
    if amount == 0:
        return Reservation(None,0,tuple(dirty),False)
    for index in (current,1-current):
        used = clean[index]+dirty[index]
        if not processing[index] and amount <= capacity-used:
            updated = list(dirty)
            updated[index] += amount
            return Reservation(index,used,tuple(updated),False)
    return Reservation(None,0,tuple(dirty),True)


def pallas_collector_append(a, b, incoming, control, count, *, interpret=False):
    """Serialized functional append of <=128 records to one resident A/B pair.

    Control [8,128] lane zero: clean A/B, dirty A/B, busy A/B, current, fatal.
    Caller must await this entire call before publishing returned state. There
    is no concurrent S4 reader, in-place alias guarantee or DMA overlap here.
    Valid controls/counts are required; prior fatal is sticky and blocks writes.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    if (a.ndim != 2 or a.shape[0] != 8 or b.shape != a.shape
            or a.shape[1] < 128 or a.shape[1] % 128):
        raise ValueError('resident buffers must be [8,128*k]')
    if incoming.shape != (8,128) or control.shape != (8,128) or count.shape != (1,128):
        raise ValueError('invalid collector input geometry')
    if any(x.dtype != jnp.uint32 for x in (a,b,incoming,control,count)):
        raise ValueError('collector requires uint32')
    capacity = a.shape[1]

    def decision(c,n):
        used_a, used_b = c[0,0]+c[2,0], c[1,0]+c[3,0]
        amount = n[0,0]
        fit_a = (c[4,0] == 0) & (amount <= capacity-used_a)
        fit_b = (c[5,0] == 0) & (amount <= capacity-used_b)
        active = (amount != 0) & (c[7,0] == 0)
        choose_a = active & fit_a & ((c[6,0] == 0) | ~fit_b)
        choose_b = active & fit_b & ((c[6,0] != 0) | ~fit_a)
        failed = (c[7,0] != 0) | (active & ~fit_a & ~fit_b)
        return used_a,used_b,amount,choose_a,choose_b,failed

    def append(ar,br,ir,cr,nr,ao,bo):
        ua,ub,amount,ca,cb,_ = decision(cr,nr)
        index = (pl.program_id(0)*128+jnp.arange(128)).astype(jnp.uint32)
        for old,out,offset,chosen in ((ar,ao,ua,ca),(br,bo,ub,cb)):
            relative = index-offset
            # Safe modulo addressing for masked-off lanes; incoming is one tile.
            indices = jnp.broadcast_to((relative & 127).astype(jnp.int32)[None],(8,128))
            values = jnp.take_along_axis(ir[...],indices,axis=1)
            mask = chosen & (index >= offset) & (relative < amount)
            out[...] = jnp.where(mask[None],values,old[...])

    spec = pl.BlockSpec((8,128),lambda tile:(0,tile))
    aa,bb = pl.pallas_call(append,
        out_shape=(jax.ShapeDtypeStruct(a.shape,jnp.uint32),)*2,
        in_specs=(spec,spec,pl.BlockSpec(incoming.shape),pl.BlockSpec(control.shape),pl.BlockSpec(count.shape)),
        out_specs=(spec,spec),grid=(capacity//128,),interpret=interpret,
        name='beam_collector_append_records')(a,b,incoming,control,count)

    def commit(cr,nr,out):
        _,_,amount,ca,cb,failed = decision(cr,nr)
        rows = jnp.arange(8)[:,None]
        lane = jnp.arange(128)[None] == 0
        result = cr[...]
        result = result + ((rows == 2)&lane).astype(jnp.uint32)*ca.astype(jnp.uint32)*amount
        result = result + ((rows == 3)&lane).astype(jnp.uint32)*cb.astype(jnp.uint32)*amount
        current = jnp.where(ca,jnp.uint32(0),jnp.where(cb,jnp.uint32(1),cr[6,0]))
        result = jnp.where((rows == 6)&lane,current,result)
        out[...] = jnp.where((rows == 7)&lane,failed.astype(jnp.uint32),result)

    updated = pl.pallas_call(commit,out_shape=jax.ShapeDtypeStruct(control.shape,jnp.uint32),
        in_specs=(pl.BlockSpec(control.shape),pl.BlockSpec(count.shape)),
        out_specs=pl.BlockSpec(control.shape),grid=(),interpret=interpret,
        name='beam_collector_next_control')(control,count)
    return aa,bb,updated


def pallas_collector_append_group(a,b,incoming,control,count,*,interpret=False):
    """Serialized multi-tile group: preflight the whole group before appending.

    Functional correctness implementation, not an in-place resident scheduler.
    The full returned tuple must complete before publication to any consumer.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    if (incoming.ndim != 2 or incoming.shape[0] != 8
            or incoming.shape[1] < 128 or incoming.shape[1] % 128
            or control.shape != (8,128) or count.shape != (1,128)
            or a.ndim != 2 or a.shape[0] != 8 or b.shape != a.shape
            or a.shape[1] < 128 or a.shape[1] % 128):
        raise ValueError('invalid group geometry')
    if any(x.dtype != jnp.uint32 for x in (a,b,incoming,control,count)):
        raise ValueError('collector requires uint32')
    capacity = a.shape[1]

    def reserve(c,n,out):
        amount = n[0,0]
        ua,ub = c[0,0]+c[2,0],c[1,0]+c[3,0]
        fa = (c[4,0] == 0)&(ua <= capacity)&(amount <= capacity-ua)
        fb = (c[5,0] == 0)&(ub <= capacity)&(amount <= capacity-ub)
        active = (amount != 0)&(c[7,0] == 0)
        ca = fa&((c[6,0] == 0)|~fb)
        chosen = jnp.where(ca,jnp.uint32(0),jnp.uint32(1))
        failed = (c[7,0] != 0)|(amount > incoming.shape[1])|(active&~fa&~fb)
        rows, lane = jnp.arange(8)[:,None],jnp.arange(128)[None] == 0
        result = jnp.where((rows == 6)&lane&active&~failed,chosen,c[...])
        out[...] = jnp.where((rows == 7)&lane,failed.astype(jnp.uint32),result)

    control = pl.pallas_call(reserve,out_shape=jax.ShapeDtypeStruct(control.shape,jnp.uint32),
        in_specs=(pl.BlockSpec(control.shape),pl.BlockSpec(count.shape)),
        out_specs=pl.BlockSpec(control.shape),grid=(),interpret=interpret,
        name='beam_collector_reserve_whole_group')(control,count)
    for offset in range(0,incoming.shape[1],128):
        def tile_amount(n,out,offset=offset):
            # Signed clamping avoids unsigned underflow for exhausted tiles.
            remaining = n[0,0].astype(jnp.int32)-offset
            amount = jnp.minimum(jnp.maximum(remaining,0),128).astype(jnp.uint32)
            out[...] = (jnp.arange(128)[None] == 0).astype(jnp.uint32)*amount
        amount = pl.pallas_call(tile_amount,out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
            in_specs=(pl.BlockSpec(count.shape),),out_specs=pl.BlockSpec(count.shape),
            grid=(),interpret=interpret,name='beam_collector_tile_count')(count)
        a,b,control = pallas_collector_append(a,b,incoming[:,offset:offset+128],
                                             control,amount,interpret=interpret)
    return a,b,control


def _pallas_bucket_tile_prefixes(shard, live, *, shard_count, interpret):
    """Compute within-tile ordinals and counts for four buckets per word."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    n = shard.shape[0]
    tiles = n // 128
    groups = (shard_count + 3) // 4
    group_rows = ((groups + 7) // 8) * 8

    def prefixes(shard_ref, live_ref, ordinal_ref, total_ref):
        ids = shard_ref[...]
        valid = live_ref[...] != 0
        rows = jnp.arange(group_rows, dtype=jnp.uint32)[:, None]
        hits = valid & ((ids >> 2) == rows)
        byte_shift = (ids & 3) * jnp.uint32(8)
        # Even a full tile in one bucket increments its byte only 128 times.
        prefix = jnp.where(hits, jnp.uint32(1) << byte_shift, jnp.uint32(0))
        for distance in (1, 2, 4, 8, 16, 32, 64):
            prior = jnp.pad(prefix[:, :-distance], ((0, 0), (distance, 0)))
            prefix = prefix + prior
        # Each reduction selects a single packed word. Signed addition keeps
        # all of its bits, including a count of 128 in the highest byte.
        signed_prefix = prefix.astype(jnp.int32)
        lane_prefix = jnp.sum(jnp.where(hits, signed_prefix, 0), axis=0,
                              keepdims=True).astype(jnp.uint32)
        lane_count = (lane_prefix >> byte_shift) & jnp.uint32(0xff)
        ordinal_ref[...] = jnp.where(valid, lane_count - jnp.uint32(1), jnp.uint32(0))
        last = jnp.arange(128)[None, :] == 127
        total = jnp.sum(jnp.where(last, signed_prefix, 0), axis=1).astype(jnp.uint32)
        total_ref[...] = jnp.pad(total, (0, 128 - group_rows))[None, None, :]

    lane_spec = pl.BlockSpec((1, 128), lambda tile: (0, tile))
    ordinal, packed = pl.pallas_call(
        prefixes,
        out_shape=(jax.ShapeDtypeStruct((1, n), jnp.uint32),
                   jax.ShapeDtypeStruct((tiles, 1, 128), jnp.uint32)),
        in_specs=(lane_spec, lane_spec),
        out_specs=(lane_spec, pl.BlockSpec((1, 1, 128), lambda tile: (tile, 0, 0))),
        grid=(tiles,), interpret=interpret, name='beam_s3_bucket_tile_prefixes',
    )(shard[None, :], live[None, :].astype(jnp.uint32))
    shifts = jnp.arange(4, dtype=jnp.uint32) * jnp.uint32(8)
    counts = (packed[:, 0, :groups, None] >> shifts) & jnp.uint32(0xff)
    return ordinal.reshape(tiles, 128), counts.reshape(tiles, groups * 4)[:, :shard_count]


def stable_bucket_positions(shard, live, *, shard_count, interpret=False):
    """Return a stable destination per live lane and its bucket counts/ends."""
    from jax import lax
    import jax.numpy as jnp
    n = shard.shape[0]
    tiles = n // 128
    counters_per_word = 4 if shard_count >= 8 else 1
    groups = jnp.arange((shard_count + counters_per_word - 1) // counters_per_word,
                        dtype=jnp.uint32)
    source = jnp.arange(n,dtype=jnp.int32)

    def count_tile(tile):
        ids, valid = tile
        hits = valid[None,:] & (ids[None,:] // counters_per_word == groups[:,None])
        increment = jnp.uint32(1)
        if counters_per_word != 1:
            # At most 128 lanes reach any byte, so prefixes cannot carry
            # into the next shard's byte, even when every record has one key.
            byte_shift = (ids & 3) * jnp.uint32(8)
            increment = increment << byte_shift
        prefix = lax.cumsum(jnp.where(hits,increment,jnp.uint32(0)),axis=1)
        lane_prefix = jnp.sum(jnp.where(hits,prefix,jnp.uint32(0)),axis=0,
                              dtype=jnp.uint32)
        totals = prefix[:,-1]
        if counters_per_word != 1:
            lane_prefix = (lane_prefix >> byte_shift) & jnp.uint32(0xff)
            shifts = jnp.arange(counters_per_word,dtype=jnp.uint32) * jnp.uint32(8)
            shard_totals = (totals[:,None] >> shifts) & jnp.uint32(0xff)
            totals = shard_totals.reshape(-1)[:shard_count]
        ordinals = jnp.where(valid,lane_prefix - jnp.uint32(1),jnp.uint32(0))
        return ordinals,totals

    def xla_prefixes(ids, valid):
        # Bound prefix scratch by processing eight input tiles at a time.
        return lax.map(count_tile, (ids.reshape(tiles, 128), valid.reshape(tiles, 128)),
                       batch_size=min(8, tiles))

    def tpu_prefixes(ids, valid):
        return _pallas_bucket_tile_prefixes(ids, valid, shard_count=shard_count,
                                           interpret=interpret)

    if interpret:
        ordinals, tile_counts = tpu_prefixes(shard, live)
    else:
        ordinals, tile_counts = lax.platform_dependent(
            shard, live, tpu=tpu_prefixes, default=xla_prefixes)
    tile_ends = lax.associative_scan(jnp.add,tile_counts,axis=0)
    tile_bases = tile_ends - tile_counts
    totals = tile_ends[-1]
    shard_ends = lax.associative_scan(jnp.add,totals,axis=0)
    shard_bases = shard_ends - totals

    safe_shard = jnp.where(live,shard,jnp.uint32(0)).astype(jnp.int32)
    destination = shard_bases[safe_shard] + tile_bases[source >> 7,safe_shard]
    destination = (destination + ordinals.reshape(n)).astype(jnp.int32)
    return destination,totals,shard_ends


def _collector_partition_geometry(words,count,shard_count):
    import jax.numpy as jnp
    if (words.ndim != 2 or words.shape[0] != 8 or words.shape[1] < 128
            or words.shape[1] > 16384 or words.shape[1] & (words.shape[1]-1)
            or count.shape != (1,128)
            or not isinstance(shard_count,int) or not 1 <= shard_count <= 256):
        raise ValueError('invalid partition geometry')
    if words.dtype != jnp.uint32 or count.dtype != jnp.uint32:
        raise ValueError('partition requires uint32')
    return words.shape[1], ((shard_count+128)//128)*128


def pallas_collector_partition(words,shards,count,*,shard_count,interpret=False):
    """Group live records by shard without reordering any shard's records.

    Out-of-range routes are excluded from counts, so remote wire validation
    rejects them before append.
    """
    import jax.numpy as jnp
    n,width = _collector_partition_geometry(words,count,shard_count)
    if shards.shape != (1,n):
        raise ValueError('invalid partition geometry')
    if shards.dtype != jnp.uint32:
        raise ValueError('partition requires uint32')
    shard = shards[0]
    live = (jnp.arange(n,dtype=jnp.uint32) < count[0,0]) & (shard < shard_count)
    destination,totals,shard_ends = stable_bucket_positions(
        shard, live, shard_count=shard_count, interpret=interpret)
    scatter_index = jnp.where(live,destination,jnp.int32(n))
    neutral = jnp.where(jnp.arange(8,dtype=jnp.uint32)[:,None] == 6,
                        jnp.uint32(0xffffffff),jnp.uint32(0))
    grouped = jnp.broadcast_to(neutral,words.shape).at[:,scatter_index].set(
        words,mode='drop')
    counts = jnp.pad(totals,(0,width-shard_count))[None,:]
    offsets = jnp.pad(shard_ends,(1,width-shard_count-1))[None,:]
    return grouped,counts,offsets


def pallas_collector_hash_partition(words,count,*,shard_count,interpret=False):
    """Group already owner-routed metadata by the independent Hash128 shard salt.

    Only a live prefix is hashed and partitioned. Pad the grouped output to
    the candidate pitch so the read-only admission and bank scatter ABI stay
    fixed. No owner/source/move payload is rewritten.
    """
    from jax import lax
    import jax.numpy as jnp
    from .beam_hash import pallas_route_hashes
    capacity,count_width = _collector_partition_geometry(words,count,shard_count)
    neutral = jnp.where(jnp.arange(8,dtype=jnp.uint32)[:,None] == 6,
                        jnp.uint32(0xffffffff),jnp.uint32(0))
    widths = tuple(dict.fromkeys((128,max(128,capacity//8),
                                 max(128,capacity//2),capacity)))

    def partition_prefix(width):
        def partition(_):
            prefix = words[:,:width]
            routing = pallas_route_hashes(prefix[:4],world_size=1,
                                          shard_count=shard_count,interpret=interpret)
            grouped,counts,offsets = pallas_collector_partition(
                prefix,routing[1:2],count,shard_count=shard_count,interpret=interpret)
            if width < capacity:
                grouped = jnp.concatenate((grouped,
                    jnp.broadcast_to(neutral,(8,capacity-width))),axis=1)
            return grouped,counts,offsets
        return partition

    def partition_nonempty(_):
        if len(widths) == 1:
            return partition_prefix(capacity)(None)
        branch = jnp.sum(count[0,0] > jnp.asarray(widths[:-1],jnp.uint32),dtype=jnp.int32)
        return lax.switch(branch,tuple(map(partition_prefix,widths)),None)

    def empty(_):
        zeros = jnp.zeros((1,count_width),jnp.uint32)
        return jnp.broadcast_to(neutral,words.shape),zeros,zeros

    return lax.cond(count[0,0] != 0,partition_nonempty,empty,None)


def pallas_collector_preflight(controls,counts,*,capacity,interpret=False):
    """Read-only admission for an entire partition; no dirty publication.

    Controls are [shards,8,128] in the single-shard ABI. Counts are aligned
    [1,W]. Plan [shards,4,128] lane zero holds sibling, offset, amount, enabled.
    Any overflow/prior fatal zeros ALL plans. Consumers must depend on this
    complete result before writes. Valid resident counts are a caller contract.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    if (controls.ndim != 3 or controls.shape[1:] != (8,128)
            or not 1 <= controls.shape[0] <= 256
            or counts.ndim != 2 or counts.shape[0] != 1
            or counts.shape[1] < controls.shape[0] or counts.shape[1] % 128
            or not isinstance(capacity,int) or not 0 < capacity <= 0xffffffff
            or capacity % 128):
        raise ValueError('invalid partition admission geometry')
    if controls.dtype != jnp.uint32 or counts.dtype != jnp.uint32:
        raise ValueError('admission requires uint32')
    shard_count = controls.shape[0]
    def kernel(c,n,out,status):
        failed = jnp.bool_(False)
        plans = []
        for s in range(shard_count):
            ua,ub = c[s,0,0]+c[s,2,0],c[s,1,0]+c[s,3,0]
            amount = n[0,s]
            fa = (c[s,4,0] == 0)&(ua <= capacity)&(amount <= capacity-ua)
            fb = (c[s,5,0] == 0)&(ub <= capacity)&(amount <= capacity-ub)
            active = amount != 0
            ca = fa&((c[s,6,0] == 0)|~fb)
            failed |= (c[s,7,0] != 0)|(active&~fa&~fb)
            entry = jnp.stack((jnp.where(ca,jnp.uint32(0),jnp.uint32(1)),
                               jnp.where(ca,ua,ub),amount,active.astype(jnp.uint32)))
            plans.append(jnp.where(active,entry,jnp.uint32(0)))
        lane = (jnp.arange(128,dtype=jnp.int32) == 0).astype(jnp.uint32)
        out[...] = jnp.where(failed,jnp.uint32(0),jnp.stack(plans)[:,:,None]*lane)
        status[...] = failed.astype(jnp.uint32)*lane[None]
    shape = (shard_count,4,128)
    return pl.pallas_call(kernel,
        out_shape=(jax.ShapeDtypeStruct(shape,jnp.uint32),jax.ShapeDtypeStruct((1,128),jnp.uint32)),
        in_specs=(pl.BlockSpec(controls.shape),pl.BlockSpec(counts.shape)),
        out_specs=(pl.BlockSpec(shape),pl.BlockSpec((1,128))),grid=(),
        interpret=interpret,name='beam_collector_partition_preflight')(controls,counts)


def pallas_collector_scatter(a,b,grouped,controls,counts,offsets,*,interpret=False):
    """Append admitted ranges to bank tiles, preserving functional outputs.

    The kernel aliases its A/B operands and touches only tiles intersecting
    the selected sibling's append range. Callers must depend on all outputs
    before publishing counts, and retain the old banks if they need rollback.
    """
    import jax
    import jax.numpy as jnp
    if (a.ndim != 3 or a.shape[1] != 8 or b.shape != a.shape
            or a.shape[2] < 128 or a.shape[2] % 128
            or controls.shape != (a.shape[0],8,128)
            or grouped.ndim != 2 or grouped.shape[0] != 8
            or grouped.shape[1] < 128 or grouped.shape[1] > 16384
            or grouped.shape[1] & (grouped.shape[1]-1)
            or offsets.shape != counts.shape):
        raise ValueError('invalid partition scatter geometry')
    if any(x.dtype != jnp.uint32 for x in (a,b,grouped,controls,counts,offsets)):
        raise ValueError('scatter requires uint32')
    plan,fatal = pallas_collector_preflight(
        controls,counts,capacity=a.shape[2],interpret=interpret)
    aa,bb = pallas_apply_collector_partition(a,b,grouped,plan,offsets,interpret=interpret)
    cc = pallas_advance_collector_controls(controls,plan,fatal,interpret=interpret)
    return aa,bb,cc,fatal


def pallas_apply_collector_partition(a,b,grouped,plan,offsets,*,interpret=False):
    """Write a previously checked partition plan to the selected bank tiles."""
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    shards = a.shape[0]
    # Directory admission produces [S,4,1] plans and [1,S] offsets. Both
    # local and peer calls use a complete control tile at this boundary.
    if plan.shape[2] == 1:
        plan = jnp.pad(plan, ((0, 0), (0, 0), (0, 127)))
    if offsets.shape[1] % 128:
        offsets = jnp.pad(offsets, ((0, 0), (0, -offsets.shape[1] % 128)))
    gather_dims = lax.GatherDimensionNumbers(
        offset_dims=(), collapsed_slice_dims=(1,), start_index_map=(1,),
        operand_batching_dims=(0,), start_indices_batching_dims=(0,))

    def scatter(ar,br,g,p,o,ao,bo,source_tile,bank_tile,sem):
        shard = pl.program_id(0)
        sibling, dest, amount, enabled = (p[0,i,0].astype(jnp.int32) for i in range(4))

        def copy(src,dst):
            dma = pltpu.make_async_copy(src,dst,sem)
            dma.start()
            dma.wait()

        @pl.when(enabled != 0)
        def append():
            # Select from an aligned offset tile instead of a dynamic scalar VMEM load.
            matches = jnp.arange(offsets.shape[1],dtype=jnp.int32)[None] == shard
            masked_offsets = jnp.where(matches,o[...],jnp.uint32(0)).astype(jnp.int32)
            offset = jnp.sum(masked_offsets,axis=1,dtype=jnp.int32)[0]
            end = dest + amount
            lanes = jnp.arange(128,dtype=jnp.int32)

            def write_tile(tile, _):
                start = tile * 128
                first = jnp.maximum(start, dest)
                last = jnp.minimum(start + 128, end)
                source = offset + first - dest
                source_in_tile = source & 127
                source_base = (source >> 7) * 128
                source_lane = source_in_tile + start - first + lanes
                indices = jnp.broadcast_to((source_lane & 127)[None,:,None],(8,128,1))

                def read_source(base):
                    copy(g.at[:,pl.ds(base,128)],source_tile)
                    return lax.gather(source_tile[...],indices,gather_dims,(1,1),
                                      mode='promise_in_bounds')

                values = read_source(source_base)

                # An unaligned append may straddle two aligned source tiles.
                def gather_next(previous):
                    following = read_source(source_base+128)
                    return jnp.where(source_lane[None] >= 128,following,previous)

                values = lax.cond(source_in_tile + last - first > 128, gather_next,
                                  lambda previous: previous, values)
                address = (pl.ds(shard,1),slice(None),pl.ds(start,128))
                position = start + lanes
                live = (position >= first) & (position < last)

                def write(old,out):
                    copy(old.at[address],bank_tile)
                    bank_tile[...] = jnp.where(live[None,None],values[None],bank_tile[...])
                    copy(bank_tile,out.at[address])

                @pl.when(sibling == 0)
                def write_a():
                    write(ar,ao)

                @pl.when(sibling != 0)
                def write_b():
                    write(br,bo)

            lax.fori_loop(dest >> 7, (end + 127) >> 7, write_tile, None)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(scatter,
        out_shape=(jax.ShapeDtypeStruct(a.shape,jnp.uint32),)*2,
        in_specs=(hbm,hbm,hbm,pl.BlockSpec((1,4,128),lambda s:(s,0,0)),
                  pl.BlockSpec(offsets.shape)),
        out_specs=(hbm,hbm),input_output_aliases={0:0,1:1},grid=(shards,),
        scratch_shapes=(pltpu.VMEM((8,128),jnp.uint32),
                        pltpu.VMEM((1,8,128),jnp.uint32),pltpu.SemaphoreType.DMA),
        interpret=interpret,
        name='beam_collector_partition_scatter')(a,b,grouped,plan,offsets)


def pallas_advance_collector_controls(controls,plan,fatal,*,interpret=False):
    """Compute next control values without depending on bank data."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    shards = controls.shape[0]

    def control_kernel(c,p,f,out):
        sibling,_,amount,enabled = (p[0,i,0] for i in range(4))
        enabled = enabled * (f[0,0] == 0).astype(jnp.uint32)
        rows = jnp.arange(8,dtype=jnp.uint32)[None,:,None]
        lane = jnp.arange(128,dtype=jnp.int32)[None,None] == 0
        result = c[...]+((rows == (2+sibling))&lane).astype(jnp.uint32)*amount*enabled
        result = jnp.where((rows == 6)&lane&(enabled != 0),sibling,result)
        out[...] = jnp.where((rows == 7)&lane,f[0,0],result)
    cs = pl.BlockSpec((1,8,128),lambda s:(s,0,0))
    return pl.pallas_call(control_kernel,out_shape=jax.ShapeDtypeStruct(controls.shape,jnp.uint32),
        in_specs=(cs,pl.BlockSpec((1,4,128),lambda s:(s,0,0)),pl.BlockSpec(fatal.shape)),
        out_specs=cs,grid=(shards,),interpret=interpret,
        name='beam_collector_partition_next_control')(controls,plan,fatal)


def pallas_collect(a,b,words,controls,count,*,interpret=False):
    """Owner-local input to functional hash-sharded A/B collector baseline.

    The caller owns transport/local input lifetime and must await the full
    result before consumer publication. No S4 scheduling or RDMA ACK here.
    """
    grouped,counts,offsets = pallas_collector_hash_partition(
        words,count,shard_count=a.shape[0],interpret=interpret)
    return pallas_collector_scatter(a,b,grouped,controls,counts,offsets,interpret=interpret)


class _ReceivePlan(NamedTuple):
    grouped: "jax.Array"
    counts: "jax.Array"
    offsets: "jax.Array"
    group: "jax.Array"
    error: "jax.Array"


def _stream3_shard_spans(local, local_directory, peers, peer_directories, *,
                         shard_count, receive_capacity, interpret):
    """Validate shard-ordered live prefixes in place and return their extents."""
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from .beam_hash import hash128_shard

    if peers.ndim != 3 or peers.shape[1] != 8:
        raise ValueError('invalid S3 shard directory geometry')
    capacity = peers.shape[2]
    wire_width = capacity + 128 * peers.shape[0]
    # Shared wire padding belongs to the sender, not to the local prefix.
    if (not 128 <= capacity <= 16384 or capacity % 128
            or local.shape not in ((8, capacity), (8, wire_width))
            or local_directory.shape != (1, 128)
            or peer_directories.shape != (peers.shape[0], 128)
            or not 1 <= shard_count <= 127
            or any(x.dtype != jnp.uint32 for x in (local, local_directory, peers, peer_directories))):
        raise ValueError('invalid S3 shard directory geometry')

    directory = jnp.concatenate((local_directory, peer_directories), axis=0)
    totals = directory[:, 0]
    advertised = directory[:, 1:shard_count + 1]
    bounded = jnp.minimum(advertised, jnp.uint32(capacity))
    malformed = ((totals > capacity) | jnp.any(advertised != bounded, axis=1)
                 | (jnp.sum(bounded, axis=1, dtype=jnp.uint32) != totals)
                 | jnp.any(directory[:, shard_count + 1:] != 0, axis=1))
    amounts = jnp.where(malformed[:, None], jnp.uint32(0), bounded)
    totals = jnp.where(malformed, jnp.uint32(0), totals)
    ends = jnp.cumsum(amounts, axis=1, dtype=jnp.uint32)
    offsets = ends - amounts
    receive_overflow = jnp.sum(totals[1:], dtype=jnp.uint32) > jnp.uint32(receive_capacity)
    # The candidate pitch is at most 16384; both endpoints fit in 15 bits.
    span_bits = 15
    spans = offsets | (ends << span_bits)
    spans = jnp.pad(spans, ((0, 0), (0, 128 - shard_count)))[:, None, :]
    gather_dims = lax.GatherDimensionNumbers(
        offset_dims=(), collapsed_slice_dims=(1,), start_index_map=(1,),
        operand_batching_dims=(0,), start_indices_batching_dims=(0,))

    def check(total_ref, span_ref, local_ref, peer_ref, error_ref, tile_ref, semaphore):
        source = pl.program_id(0)
        count = total_ref[source].astype(jnp.int32)
        lane = jnp.arange(128, dtype=jnp.int32)
        limits = span_ref[...]

        def read_tile(tile_index, failed):
            base = tile_index * 128
            section = pl.ds(base, 128)

            @pl.when(source == 0)
            def read_local():
                pltpu.async_copy(local_ref.at[:, section], tile_ref, semaphore).wait()

            @pl.when(source != 0)
            def read_peer():
                pltpu.async_copy(peer_ref.at[source - 1, :, section], tile_ref, semaphore).wait()

            shard = hash128_shard(tile_ref[:4, :], shard_count).astype(jnp.int32)
            span = lax.gather(limits, shard[None, :, None], gather_dims, (1, 1),
                              mode='promise_in_bounds')[0]
            start = (span & ((1 << span_bits) - 1)).astype(jnp.int32)
            end = (span >> span_bits).astype(jnp.int32)
            ordinal = base + lane
            outside = (ordinal < start) | (ordinal >= end)
            return failed | jnp.any((ordinal < count) & outside)

        failed = lax.fori_loop(0, (count + 127) // 128, read_tile, jnp.bool_(False))
        error_ref[...] = ((lane[None] == 0) & failed).astype(jnp.uint32)

    sources = directory.shape[0]
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    tiled = pl.BlockSpec((None, 1, 128), lambda source, totals_ref: (source, 0, 0))
    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(sources,), in_specs=(tiled, hbm, hbm),
        out_specs=tiled, scratch_shapes=(pltpu.VMEM((8, 128), jnp.uint32),
                                         pltpu.SemaphoreType.DMA))
    invalid_spans = pl.pallas_call(
        check, out_shape=jax.ShapeDtypeStruct((sources, 1, 128), jnp.uint32),
        grid_spec=spec, interpret=interpret,
        name='beam_collector_validate_shard_spans')(totals, spans, local, peers)
    failed = jnp.any(malformed) | receive_overflow | jnp.any(invalid_spans[:, 0, 0] != 0)
    error = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(failed.astype(jnp.uint32))
    return amounts, offsets[:, None, :], error


def _plan_received_segments(segments,counts,controls,*,capacity,max_total_count,
                            interpret=False):
    """Partition and reserve the complete remote group without touching A/B."""
    import jax.numpy as jnp
    from jax import lax
    if (segments.ndim != 3 or segments.shape[1] != 8
            or not 1 <= segments.shape[0] <= 255
            or segments.shape[2] < 128 or segments.shape[2] > 16384
            or segments.shape[2] & (segments.shape[2]-1)
            or counts.shape != (segments.shape[0],128)
            or (max_total_count is not None
                and (type(max_total_count) is not int
                     or not 0 <= max_total_count <= 0xffffffff))):
        raise ValueError('invalid aggregate collector geometry')
    if any(x.dtype != jnp.uint32 for x in (segments,counts,controls)):
        raise ValueError('collector requires uint32')

    shard_count = controls.shape[0]

    def partition_one(inputs):
        segment,amount = inputs
        return pallas_collector_hash_partition(
            segment,amount[None,:],shard_count=shard_count,interpret=interpret)

    grouped,shard_counts,offsets = lax.map(partition_one,(segments,counts))
    total_counts = jnp.sum(shard_counts,axis=0,dtype=jnp.uint32)
    plan,preflight_fatal = pallas_collector_preflight(
        controls,total_counts,capacity=capacity,interpret=interpret)
    invalid_count = (jnp.any(counts[:,0] > jnp.uint32(segments.shape[2]))
                     | jnp.any(counts[:,1:] != 0))
    shard_counts = shard_counts[:,0,:shard_count]
    partition_mismatch = jnp.any(counts[:,0] != jnp.sum(shard_counts,axis=1,dtype=jnp.uint32))
    bounded_counts = jnp.minimum(counts[:,0],jnp.uint32(segments.shape[2]))
    total_count = jnp.sum(bounded_counts,dtype=jnp.uint32)
    receive_overflow = jnp.bool_(False) if max_total_count is None else (
        total_count > jnp.uint32(max_total_count))
    failed = ((preflight_fatal[0,0] != 0) | invalid_count
              | partition_mismatch | receive_overflow)
    error = jnp.zeros((1,128),jnp.uint32).at[0,0].set(failed.astype(jnp.uint32))
    return _ReceivePlan(grouped,shard_counts,offsets,plan,error)


def _apply_received_segments(a,b,prepared,*,interpret=False):
    """Write admitted peer segments in their original source order."""
    from jax import lax
    import jax.numpy as jnp

    def append_one(carry,segment):
        a,b,positions = carry
        words,amounts,offsets = segment

        def append(banks):
            plan = prepared.group.at[:,1,0].set(positions)
            plan = plan.at[:,2,0].set(amounts)
            plan = plan.at[:,3,0].set((amounts != 0).astype(jnp.uint32))
            return pallas_apply_collector_partition(
                *banks,words,plan,offsets,interpret=interpret)

        a,b = lax.cond(jnp.any(amounts != 0),append,lambda banks: banks,(a,b))
        return (a,b,positions + amounts),None

    (a,b,_),_ = lax.scan(
        append_one,(a,b,prepared.group[:,1,0]),
        (prepared.grouped,prepared.counts,prepared.offsets))
    return a,b


def _apply_collector_round(a, b, local, local_plan, local_offsets, received, *,
                           admitted, interpret=False):
    """Apply both checked plans with at most one read and write per bank tile."""
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    shards = a.shape[0]
    source_count = received.grouped.shape[0] + 1
    # Keep the scalar-prefetched table bounded to 8 KiB for search meshes.
    # Larger tables still use the validated source spans, in source order.
    from .beam_stream3_capacity import uses_extent_table
    if not uses_extent_table(shards, source_count):
        def apply_by_source():
            next_a, next_b = pallas_apply_collector_partition(
                a, b, local, local_plan, local_offsets, interpret=interpret)
            return _apply_received_segments(next_a, next_b, received, interpret=interpret)

        return lax.cond(admitted, apply_by_source, lambda: (a, b))
    local_slot, local_start, local_amount, enabled = local_plan[:, :, 0].T
    local_end = local_start + jnp.where(enabled != 0, local_amount, jnp.uint32(0))
    local_extents = jnp.stack((local_slot, local_start, local_end,
                               local_offsets[0, :shards]), axis=1)[:, None, :]
    peer_slot, peer_start = received.group[:, :2, 0].T
    peer_ends = peer_start[None, :] + jnp.cumsum(received.counts, axis=0, dtype=jnp.uint32)
    peer_starts = peer_ends - received.counts
    peer_extents = jnp.stack((jnp.broadcast_to(peer_slot, peer_ends.shape), peer_starts,
                              peer_ends, received.offsets[:, 0, :shards]), axis=-1)
    extents = jnp.concatenate((local_extents, peer_extents.transpose((1, 0, 2))), axis=1)
    # A rejected round has no touched tiles. Keep one aliased bank output
    # path through the scatter and predicate the DMA on the agreed extents.
    ends = jnp.where(admitted, extents[..., 2], extents[..., 1])
    extents = extents.at[..., 2].set(ends)
    static_sources = source_count == 4
    all_sources_cached = source_count <= 8
    cache_slots = source_count if all_sources_cached else 1
    source_pitch = max(local.shape[1], received.grouped.shape[2])

    def scatter(plan, ar, br, local_ref, peers, ao, bo, source_tiles, tags, bank_tiles, sem,
                *write_sems):
        lanes = jnp.arange(128, dtype=jnp.int32)

        def copy(src, dst):
            dma = pltpu.make_async_copy(src, dst, sem)
            dma.start()
            dma.wait()

        def bank_scratch(tile):
            return bank_tiles.at[tile & 1] if all_sources_cached else bank_tiles

        def append_sibling(shard, sibling):
            def bounds(source, current):
                first, end, contiguous = current
                slot, start, stop = (plan[shard, source, i].astype(jnp.int32) for i in range(3))
                active = (slot == sibling) & (stop > start)
                contiguous &= ~active | (end == 0) | (start == end)
                return (jnp.where(active, jnp.minimum(first, start), first),
                        jnp.where(active, jnp.maximum(end, stop), end),
                        contiguous)

            first, end, contiguous = lax.fori_loop(
                0, source_count, bounds, (jnp.int32(a.shape[2]), jnp.int32(0), jnp.bool_(True)))
            first_tile, stop_tile = first >> 7, (end + 127) >> 7

            def write_tile(tile, *, wait):
                address = (pl.ds(shard, 1), slice(None), pl.ds(tile * 128, 128))
                scratch = bank_scratch(tile)
                write_sem = write_sems[0].at[tile & 1] if all_sources_cached else sem

                def transfer(target):
                    dma = pltpu.make_async_copy(scratch, target.at[address], write_sem)
                    if not wait:
                        dma.start()
                    if wait or not all_sources_cached:
                        dma.wait()

                @pl.when(sibling == 0)
                def write_a():
                    transfer(ao)

                @pl.when(sibling != 0)
                def write_b():
                    transfer(bo)

            def update_tile(tile, _):
                if all_sources_cached:
                    # Reconstruct the last DMA using this slot before any
                    # read or initialization can overwrite the buffer.
                    @pl.when(tile - first_tile >= 2)
                    def finish_previous():
                        write_tile(tile - 2, wait=True)

                base = tile * 128
                address = (pl.ds(shard, 1), slice(None), pl.ds(base, 128))
                bank_tile = bank_scratch(tile)
                fully_covered = contiguous & (base >= first) & (base + 128 <= end)

                @pl.when(~fully_covered & (sibling == 0))
                def read_a():
                    copy(ar.at[address], bank_tile)

                @pl.when(~fully_covered & (sibling != 0))
                def read_b():
                    copy(br.at[address], bank_tile)

                @pl.when(fully_covered)
                def init_tile():
                    bank_tile[...] = jnp.zeros(bank_tile.shape, bank_tile.dtype)

                def merge_source(source, _):
                    slot, start, stop, offset = (plan[shard, source, i].astype(jnp.int32)
                                                 for i in range(4))
                    first, end = jnp.maximum(base, start), jnp.minimum(base + 128, stop)

                    @pl.when((slot == sibling) & (first < end))
                    def merge():
                        position = offset + first - start
                        source_base = (position >> 7) * 128
                        source_lane = (position & 127) + base - first + lanes
                        cache_slot = source if all_sources_cached else 0
                        source_tile = source_tiles.at[cache_slot]

                        def tag(aligned):
                            # The fallback slot is shared by every source.
                            return aligned if all_sources_cached else source * source_pitch + aligned

                        def fill_source(aligned):
                            if static_sources:
                                ref = local_ref if source == 0 else peers.at[source - 1]
                                copy(ref.at[:, pl.ds(aligned, 128)], source_tile)
                            else:
                                @pl.when(source == 0)
                                def read_local():
                                    copy(local_ref.at[:, pl.ds(aligned, 128)], source_tile)

                                @pl.when(source != 0)
                                def read_peer():
                                    copy(peers.at[source - 1, :, pl.ds(aligned, 128)], source_tile)

                            tags[cache_slot] = tag(aligned)

                        def align_source():
                            # Each lane reads the source tile at the same cyclic offset.
                            shift = (first - base - (position & 127)) & 127
                            return pltpu.roll(source_tile[...], shift, axis=1)

                        @pl.when(tags[cache_slot] != tag(source_base))
                        def fill_first():
                            fill_source(source_base)

                        values = align_source()


                        def read_next(previous):
                            fill_source(source_base + 128)
                            return jnp.where(source_lane[None] >= 128, align_source(), previous)

                        values = lax.cond(
                            (position & 127) + end - first > 128, read_next,
                            lambda previous: previous, values)
                        live = (base + lanes >= first) & (base + lanes < end)
                        bank_tile[...] = jnp.where(live[None, None], values[None], bank_tile[...])

                if static_sources:
                    # Fixed slots keep the local/remote reference and cache index
                    # static while applying the extents in the original order.
                    for source in range(source_count):
                        merge_source(source, None)
                else:
                    lax.fori_loop(0, source_count, merge_source, None)

                write_tile(tile, wait=False)

            lax.fori_loop(first_tile, stop_tile, update_tile, None)
            if all_sources_cached:
                # No copies escape this sibling's loop, including a
                # single-tile interval. An untouched sibling waits on none.
                lax.fori_loop(jnp.maximum(first_tile, stop_tile - 2), stop_tile,
                              lambda tile, _: write_tile(tile, wait=True), None)

        def invalidate(cache_slot, _):
            tags[cache_slot] = jnp.int32(-1)

        def append_shard(shard, _):
            lax.fori_loop(0, 2, lambda sibling, _: append_sibling(shard, sibling), None)

        lax.fori_loop(0, cache_slots, invalidate, None)
        if all_sources_cached:
            # Traverse all shards within one program so the cache and its
            # tags have the same lifetime as the admitted, immutable sources.
            lax.fori_loop(0, shards, append_shard, None)
        else:
            append_shard(pl.program_id(0), None)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    bank_shape = (2, 1, 8, 128) if all_sources_cached else (1, 8, 128)
    write_sems = (pltpu.SemaphoreType.DMA((2,)),) if all_sources_cached else ()
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=() if all_sources_cached else (shards,),
        in_specs=(hbm, hbm, hbm, hbm),
        out_specs=(hbm, hbm), scratch_shapes=(pltpu.VMEM((cache_slots, 8, 128), jnp.uint32),
                                             pltpu.SMEM((cache_slots,), jnp.int32),
                                             pltpu.VMEM(bank_shape, jnp.uint32),
                                             pltpu.SemaphoreType.DMA, *write_sems))
    return pl.pallas_call(scatter, out_shape=(jax.ShapeDtypeStruct(a.shape, jnp.uint32),) * 2,
        grid_spec=grid, input_output_aliases={1: 0, 2: 1}, interpret=interpret,
        name='beam_collector_coalesced_round_scatter')(extents, a, b, local, received.grouped)


def pallas_collect_segments(a,b,segments,counts,controls,*,max_total_count=None,
                           interpret=False):
    """Reserve one A/B sibling per shard for the entire remote group."""
    import jax.numpy as jnp
    from jax import lax
    if (a.ndim != 3 or a.shape[1] != 8 or b.shape != a.shape
            or a.shape[2] < 128 or a.shape[2] % 128
            or controls.shape != (a.shape[0],8,128)
            or any(x.dtype != jnp.uint32 for x in (a,b))):
        raise ValueError('invalid aggregate collector geometry')
    prepared = _plan_received_segments(
        segments,counts,controls,capacity=a.shape[2],
        max_total_count=max_total_count,interpret=interpret)
    next_controls = pallas_advance_collector_controls(
        controls,prepared.group,prepared.error,interpret=interpret)
    a,b = lax.cond(
        prepared.error[0,0] == 0,
        lambda banks: _apply_received_segments(*banks,prepared,interpret=interpret),
        lambda banks: banks,(a,b))
    return a,b,next_controls,prepared.error
