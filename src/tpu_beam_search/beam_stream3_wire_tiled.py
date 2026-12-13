"""Bounded 128-lane staging of grouped S3 records into per-peer wire slots.

This correctness path uses aligned HBM DMA tiles instead of a gather spanning
the whole candidate buffer. It is connected to the experimental serialized
search path and has run on four v5e chips; it does not provide S3 overlap.
The caller must validate the complete send plan and coordinate any failure
across all ranks before transmitting or publishing the resulting slots.
"""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def pallas_stream3_wire_slots_tiled(remote, send_count, send_offset, *,
                                    local_rank, world_size, interpret=False):
    """Pack each peer's bounded prefix into a ring-ordered HBM wire slot.

    Input is an owner-grouped [8,capacity] buffer and padded count/offset
    controls. Output consists of [world_size-1,8,capacity] wire records and
    [world_size-1,128] counts with the amount in lane zero. Malformed plans
    remain subject to the caller's send-plan check; speculative source reads
    here are clamped even when offsets are corrupt.
    """
    if (type(world_size) is not int or not 2 <= world_size <= 256
            or (local_rank is not None
                and (type(local_rank) is not int or not 0 <= local_rank < world_size))):
        raise ValueError('invalid static topology')
    if remote.ndim != 2 or remote.shape[0] != 8 or remote.dtype != jnp.uint32:
        raise ValueError('remote must be uint32 [8,N]')
    capacity = remote.shape[1]
    if capacity < 128 or capacity > 4096 or capacity & (capacity - 1):
        raise ValueError('capacity must be power of two in [128,4096]')
    width = ((world_size + 128) // 128) * 128
    if any(x.shape != (1, width) or x.dtype != jnp.uint32
           for x in (send_count, send_offset)):
        raise ValueError('count and offset must use the padded control shape')
    epochs = world_size - 1

    def kernel(src, count_src, offset_src, slots_out, counts_out,
               first, second, tile, count_v, offset_v, count_tile, sem):
        def copy(src_ref, dst_ref):
            op = pltpu.make_async_copy(src_ref, dst_ref, sem)
            op.start()
            op.wait()

        copy(count_src, count_v)
        copy(offset_src, offset_v)
        rank = jnp.asarray(lax.axis_index('core') if local_rank is None
                           else local_rank, dtype=jnp.uint32)
        peers = jnp.arange(width, dtype=jnp.uint32)
        lanes = jnp.arange(128, dtype=jnp.int32)
        neutral = jnp.where(jnp.arange(8)[:, None] == 6,
                            jnp.uint32(0xffffffff), jnp.uint32(0))

        def pack_epoch(epoch, unused):
            peer = lax.rem(rank + jnp.uint32(epoch + 1), jnp.uint32(world_size))
            peer_mask = peers == peer
            amount = jnp.sum(jnp.where(peer_mask, count_v[0], jnp.uint32(0))
                             .astype(jnp.int32)).astype(jnp.uint32)
            start = jnp.sum(jnp.where(peer_mask, offset_v[0], jnp.uint32(0))
                            .astype(jnp.int32)).astype(jnp.uint32)
            # Only bounded values enter arithmetic, avoiding uint32 wrap.
            bounded_start = jnp.where(start < jnp.uint32(capacity), start,
                                      jnp.uint32(capacity - 1)).astype(jnp.int32)

            def pack_tile(tile_index, inner_unused):
                source_start = bounded_start + tile_index * 128
                first_index = jnp.minimum(source_start, capacity - 1)
                first_start = (first_index // 128) * 128
                second_start = jnp.minimum(first_start + 128, capacity - 128)
                copy(src.at[:, pl.ds(first_start, 128)], first)
                copy(src.at[:, pl.ds(second_start, 128)], second)
                source_index = jnp.minimum(source_start + lanes, capacity - 1)
                gather = jnp.broadcast_to((source_index % 128)[None, :], (8, 128))
                left = jnp.take_along_axis(first[...], gather, axis=1)
                right = jnp.take_along_axis(second[...], gather, axis=1)
                values = jnp.where((source_index // 128 == first_start // 128)[None, :],
                                   left, right)
                relative = (tile_index * 128 + lanes).astype(jnp.uint32)
                tile[0] = jnp.where(relative[None, :] < amount, values, neutral)
                copy(tile, slots_out.at[pl.ds(epoch, 1), :, pl.ds(tile_index * 128, 128)])
                return inner_unused

            lax.fori_loop(0, capacity // 128, pack_tile, None)
            count_tile[...] = jnp.where(lanes[None, :] == 0, amount, jnp.uint32(0))
            copy(count_tile, counts_out.at[pl.ds(epoch, 1), :])
            return unused

        lax.fori_loop(0, epochs, pack_epoch, None)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(kernel,
        out_shape=(jax.ShapeDtypeStruct((epochs, 8, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((epochs, 128), jnp.uint32)),
        in_specs=(hbm,) * 3, out_specs=(hbm,) * 2,
        scratch_shapes=(pltpu.VMEM((8, 128), jnp.uint32),
                        pltpu.VMEM((8, 128), jnp.uint32),
                        pltpu.VMEM((1, 8, 128), jnp.uint32),
                        pltpu.VMEM((1, width), jnp.uint32),
                        pltpu.VMEM((1, width), jnp.uint32),
                        pltpu.VMEM((1, 128), jnp.uint32),
                        pltpu.SemaphoreType.DMA),
        interpret=interpret, name='beam_stream3_wire_slots_tiled',
    )(remote, send_count, send_offset)
