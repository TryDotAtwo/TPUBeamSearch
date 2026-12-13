"""Bounded Pallas Stream3 split after dedup and owner computation.

Diagnostic bitonic implementation, not an HBM-scale partition. Caller supplies
valid owners (< world_size) and moves (low byte of route), count <= capacity.
Both destination buffers have full capacity; neutral tails remain invalid.
Counts/offsets use padded [1, round_up(world_size+1,128)] uint32 storage.
No host data-dependent operation or per-owner cap is used.
"""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_dedup import _sort


def pallas_stream3_split(words, owners, count, *, local_rank, world_size, interpret=False):
    if (not isinstance(world_size, int) or not 1 <= world_size <= 256
            or (local_rank is not None
                and (not isinstance(local_rank, int)
                     or not 0 <= local_rank < world_size))):
        raise ValueError('invalid static topology')
    if words.ndim != 2 or words.shape[0] != 8 or words.dtype != jnp.uint32:
        raise ValueError('words must be uint32 [8,N]')
    n = words.shape[1]
    if n < 128 or n > 4096 or n & (n - 1):
        raise ValueError('diagnostic split capacity must be power of two in [128,4096]')
    if owners.shape != (1, n) or owners.dtype != jnp.uint32:
        raise ValueError('owners must be uint32 [1,N]')
    if count.shape != (1,) or count.dtype != jnp.uint32:
        raise ValueError('count must be uint32 [1]')
    control_width = ((world_size + 128) // 128) * 128

    def kernel(w, o, c, local_out, remote_out, local_count, counts_out, offsets_out):
        rank = jnp.asarray(lax.axis_index('core') if local_rank is None
                           else local_rank, dtype=jnp.uint32)
        index = jnp.arange(n, dtype=jnp.uint32)
        owner = o[0, :]
        valid = index < c[0]
        is_local = valid & (owner == rank)
        is_remote = valid & (owner != rank)
        route = (rank.astype(jnp.uint32) << 16) | (owner << 8) | (w[7, :] & 255)
        records = jnp.concatenate((w[:7, :], route[None, :]), axis=0)
        # _sort plane 9 is descending validity; plane 10 preserves source order.
        local_data = jnp.concatenate((records, o[...], is_local[None, :].astype(jnp.uint32), index[None, :]))
        remote_data = jnp.concatenate((records, o[...], is_remote[None, :].astype(jnp.uint32), index[None, :]))
        local_data = _sort(local_data, (9, 10))
        remote_data = _sort(remote_data, (9, 8, 10))
        neutral = jnp.where(jnp.arange(8)[:, None] == 6, jnp.uint32(0xffffffff), jnp.uint32(0))
        local_out[...] = jnp.where(local_data[9:10] != 0, local_data[:8], neutral)
        remote_out[...] = jnp.where(remote_data[9:10] != 0, remote_data[:8], neutral)
        positions = jnp.arange(control_width, dtype=jnp.uint32)[None, :]
        local_total = jnp.sum(is_local.astype(jnp.int32)).astype(jnp.uint32)
        local_count[...] = (positions == 0).astype(jnp.uint32) * local_total
        counts = jnp.zeros((1, control_width), jnp.uint32)
        offsets = jnp.zeros((1, control_width), jnp.uint32)
        running = jnp.uint32(0)
        for peer in range(world_size):
            amount = jnp.sum((is_remote & (owner == peer)).astype(jnp.int32)).astype(jnp.uint32)
            counts = counts + (positions == peer).astype(jnp.uint32) * amount
            running = running + amount
            offsets = offsets + (positions == peer + 1).astype(jnp.uint32) * running
        counts_out[...] = counts
        offsets_out[...] = offsets

    shapes = ((8, n), (8, n), (1, control_width), (1, control_width), (1, control_width))
    return pl.pallas_call(kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(s, jnp.uint32) for s in shapes),
        in_specs=tuple(pl.BlockSpec(x.shape) for x in (words, owners, count)),
        out_specs=tuple(pl.BlockSpec(s) for s in shapes), grid=(),
        interpret=interpret, name='beam_stream3_split')(words, owners, count)


def pallas_stream3_wire_slots(remote, send_count, send_offset, *, local_rank,
                              world_size, interpret=False):
    """Pack owner-grouped Stream3 output into ring-ordered fixed wire slots."""
    if (not isinstance(world_size, int) or not 2 <= world_size <= 256
            or (local_rank is not None
                and (not isinstance(local_rank, int)
                     or not 0 <= local_rank < world_size))):
        raise ValueError('invalid static topology')
    if remote.ndim != 2 or remote.shape[0] != 8 or remote.dtype != jnp.uint32:
        raise ValueError('remote must be uint32 [8,N]')
    capacity = remote.shape[1]
    if capacity < 128 or capacity > 4096 or capacity & (capacity - 1):
        raise ValueError('capacity must be power of two in [128,4096]')
    control_width = ((world_size + 128) // 128) * 128
    control_shape = (1, control_width)
    if (send_count.shape != control_shape or send_count.dtype != jnp.uint32
            or send_offset.shape != control_shape
            or send_offset.dtype != jnp.uint32):
        raise ValueError('count and offset must use the padded control shape')
    epochs = world_size - 1

    def kernel(remote_ref, count_ref, offset_ref, slots_out, counts_out):
        rank = jnp.asarray(lax.axis_index('core') if local_rank is None
                           else local_rank, dtype=jnp.uint32)
        # Mosaic TPU does not allow advanced integer indexing directly on a
        # Ref. Materialize the aligned input block, then permute its value.
        remote_value = remote_ref[...]
        count_value = count_ref[...]
        offset_value = offset_ref[...]
        positions = jnp.arange(capacity, dtype=jnp.uint32)
        peers = jnp.arange(control_width, dtype=jnp.uint32)
        neutral = jnp.where(jnp.arange(8)[:, None] == 6,
                            jnp.uint32(0xffffffff), jnp.uint32(0))
        for epoch in range(epochs):
            peer = lax.rem(rank + jnp.uint32(epoch + 1),
                           jnp.uint32(world_size))
            peer_mask = peers == peer
            # Dynamic scalar loads from tiled [1,128] refs require an
            # unprovable 128-lane alignment. Select after an aligned load.
            amount = jnp.sum(jnp.where(
                peer_mask, count_value[0], jnp.uint32(0)).astype(jnp.int32),
                dtype=jnp.int32).astype(jnp.uint32)
            start = jnp.sum(jnp.where(
                peer_mask, offset_value[0], jnp.uint32(0)).astype(jnp.int32),
                dtype=jnp.int32).astype(jnp.uint32)
            # The send-plan check rejects malformed intervals before payload
            # DMA. Even their speculative local reads stay inside this buffer.
            # Mosaic cannot legalize vector unsigned min; both operands below
            # remain bounded by twice the <=4096-record buffer capacity.
            last = jnp.uint32(capacity - 1)
            bounded_start = jnp.where(start < jnp.uint32(capacity), start, last)
            requested = bounded_start + positions
            source_index = jnp.where(requested < jnp.uint32(capacity), requested, last)
            source_index = source_index.astype(jnp.int32)
            gather_index = jnp.broadcast_to(source_index[None, :],
                                            remote_value.shape)
            selected = jnp.take_along_axis(
                remote_value, gather_index, axis=1)
            slots_out[epoch, :, :] = jnp.where(
                positions[None, :] < amount, selected, neutral)
            counts_out[epoch, :] = jnp.where(
                positions == 0, amount, jnp.uint32(0))

    slot_shape = (epochs, 8, capacity)
    wire_count_shape = (epochs, capacity)
    return pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct(slot_shape, jnp.uint32),
                   jax.ShapeDtypeStruct(wire_count_shape, jnp.uint32)),
        in_specs=(pl.BlockSpec(remote.shape), pl.BlockSpec(control_shape),
                  pl.BlockSpec(control_shape)),
        out_specs=(pl.BlockSpec(slot_shape), pl.BlockSpec(wire_count_shape)),
        grid=(), interpret=interpret, name='beam_stream3_wire_slots',
    )(remote, send_count, send_offset)


def pallas_stream3_send_error(send_count, send_offset, *, local_rank, world_size,
                              capacity, interpret=False):
    """The remote groups must partition one contiguous prefix of the send buffer."""
    if (type(world_size) is not int or not 2 <= world_size <= 256
            or type(capacity) is not int or not 0 <= capacity <= 0xffffffff
            or (local_rank is not None and (type(local_rank) is not int or not 0 <= local_rank < world_size))):
        raise ValueError('invalid Stream3 send geometry')
    width = (world_size + 128) // 128 * 128
    if any(x.shape != (1, width) or x.dtype != jnp.uint32 for x in (send_count, send_offset)):
        raise ValueError('invalid Stream3 send plan')

    def check(counts, offsets, out):
        rank = lax.axis_index('core') if local_rank is None else jnp.int32(local_rank)
        lanes = jnp.arange(128, dtype=jnp.int32)
        failed = offsets[0, 0] != 0
        for bank in range(0, world_size, 128):
            amount = counts[0, pl.ds(bank, 128)]
            start = offsets[0, pl.ds(bank, 128)]
            if bank + 128 < width:
                next_first = offsets[0, bank + 128]
            else:
                next_first = jnp.uint32(0)

            def select(vector, index):
                # Select from an aligned register without a dynamic scalar
                # load or a 1-D vector gather unsupported by Mosaic TPU.
                return jnp.sum(jnp.where(lanes == index, vector,
                    jnp.uint32(0)).astype(jnp.int32)).astype(jnp.uint32)

            def check_peer(index, previous):
                peer_amount = select(amount, index)
                peer_start = select(start, index)
                end_in_bank = select(start, (index + 1) & 127)
                end = jnp.where(index == 127, next_first, end_in_bank)
                bad = ((peer_amount > jnp.uint32(capacity)) | (end > jnp.uint32(capacity))
                       | (end < peer_start) | (end - peer_start != peer_amount)
                       | ((bank + index == rank) & (peer_amount != 0)))
                return previous | bad

            failed = lax.fori_loop(0, min(128, world_size - bank), check_peer, failed)
        out[...] = jnp.where(lanes[None] == 0, failed.astype(jnp.uint32), jnp.uint32(0))

    return pl.pallas_call(check, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
        interpret=interpret, name='beam_stream3_validate_send_slot')(send_count, send_offset)
