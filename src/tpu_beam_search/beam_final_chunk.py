"""Bounded final peer-chunk packing from grouped HBM records; no transport."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


class IndexedFinalPayload(NamedTuple):
    """Ungrouped request words and the source ordinal of each grouped lane.

    The private owned carrier may retain six planes for the wider selection
    ABI; both forms expose only the first four wire words.
    """

    words: jax.Array
    ordinals: jax.Array

    @property
    def shape(self):
        if self.words.ndim == 2 and self.words.shape[0] == 6:
            return (4, self.words.shape[1])
        return self.words.shape


def _pack_indexed_final_chunk(payload, intervals, chunk, *, world_size,
                              chunk_width, prior_error, interpret):
    words, ordinals = payload
    if (words.ndim != 2 or words.shape[0] not in (4, 6) or words.dtype != jnp.uint32
            or ordinals.shape != (1, words.shape[1])):
        raise ValueError('invalid indexed final chunk ABI')
    indices, controls = pallas_pack_final_chunk(
        ordinals, intervals, chunk, world_size=world_size, chunk_width=chunk_width,
        prior_error=prior_error, interpret=interpret)
    indices = indices[:, 0, :]
    live = jnp.arange(chunk_width, dtype=jnp.uint32)[None, :] < controls[:, 0, :1]
    bad = jnp.any(live & (indices >= words.shape[1]))
    live = live & ~bad
    with jax.named_scope('final_request_chunk_gather'):
        indices = jnp.where(live, indices, jnp.uint32(0)).astype(jnp.int32)
        rows = jnp.take(words, indices, axis=1, mode='clip')[:4].transpose(1, 0, 2)
        rows = jnp.where(live[:, None, :], rows, jnp.uint32(0))
    controls = controls.at[:, 0, 0].set(jnp.where(bad, 0, controls[:, 0, 0]))
    controls = controls.at[:, 1, 0].set(controls[:, 1, 0] | bad.astype(jnp.uint32))
    return rows, controls


def _split_take(low_tile, high_tile, positions):
    """Gather two 128-lane halves separately; avoids a 32x256 gather."""
    local = positions % 128
    if low_tile.shape[0] == 1:
        # Keep the singleton row through the gather and the subsequent select.
        gather_dims = lax.GatherDimensionNumbers(
            offset_dims=(), collapsed_slice_dims=(1,), start_index_map=(1,),
            operand_batching_dims=(0,), start_indices_batching_dims=(0,))
        indices = local[None, :, None]
        low = lax.gather(low_tile, indices, gather_dims, (1, 1),
                         mode='promise_in_bounds')
        high = lax.gather(high_tile, indices, gather_dims, (1, 1),
                          mode='promise_in_bounds')
        return jnp.where(positions[None, :] < 128, low, high)
    indices = jnp.broadcast_to(local[None, :], (low_tile.shape[0], 128))
    low = jnp.take_along_axis(low_tile, indices, axis=1, mode='promise_in_bounds')
    high = jnp.take_along_axis(high_tile, indices, axis=1, mode='promise_in_bounds')
    return jnp.where(positions[None, :] < 128, low, high)


def pallas_pack_final_chunk(payload,intervals,chunk,*,world_size,chunk_width=128,
                            prior_error=None,interpret=False):
    """Emit one bounded transfer chunk as 128-record Pallas tiles.

    ``chunk_width`` controls records per exchange epoch. Programs still stage
    only one 128-record tile plus its adjacent source tile in VMEM. Invalid
    intervals block every payload tile. Caller still needs collective error
    agreement and coordinated chunk epochs before inter-device transport.
    """
    if isinstance(payload, IndexedFinalPayload):
        return _pack_indexed_final_chunk(
            payload, intervals, chunk, world_size=world_size, chunk_width=chunk_width,
            prior_error=prior_error, interpret=interpret)
    if (not isinstance(world_size,int) or not 1 <= world_size <= 128
            or payload.ndim != 2 or not payload.shape[0] or not payload.shape[1]
            or payload.shape[1] % 128 or payload.shape[1] >= 1 << 31
            or type(chunk_width) is not int or chunk_width < 128
            or chunk_width % 128 or chunk_width & (chunk_width - 1)
            or payload.shape[1] % chunk_width
            or intervals.shape != (3,128) or chunk.shape != (1,)
            or any(x.dtype != jnp.uint32 for x in (payload,intervals,chunk))):
        raise ValueError('invalid final chunk ABI')
    if prior_error is None:
        prior_error = jnp.zeros((1,128),jnp.uint32)
    if prior_error.shape != (1,128) or prior_error.dtype != jnp.uint32:
        raise ValueError('invalid final chunk prior error ABI')
    planes,n = payload.shape
    tile_count = chunk_width // 128

    def select_peer(values,peer,lanes):
        # Signed reduction preserves every uint32 bit through Mosaic lowering.
        return jnp.sum(jnp.where(lanes == peer,values,jnp.uint32(0))
            .astype(jnp.int32),dtype=jnp.int32).astype(jnp.uint32)

    def kernel(source,ranges,index,prior,out,staging,sem):
        peer = pl.program_id(0)
        tile = pl.program_id(1)
        lanes = jnp.arange(128,dtype=jnp.uint32)
        starts,counts = ranges[0,:],ranges[1,:]
        bad = (jnp.any((lanes < world_size) &
                       ((counts > n) | (starts > jnp.uint32(n) - counts))) |
               (ranges[2,0] != 0) | (prior[0,0] != 0))
        out[...] = jnp.zeros((1,planes,128),jnp.uint32)
        chunk_index = jnp.minimum(index[0],jnp.uint32(n // chunk_width))
        offset = chunk_index * jnp.uint32(chunk_width) + jnp.uint32(tile * 128)
        start = select_peer(starts,peer,lanes)
        count = select_peer(counts,peer,lanes)
        @pl.when((~bad) & (tile < tile_count) & (offset < count))
        def pack():
            length = jnp.minimum(jnp.uint32(128),count - offset)
            begin = start + offset
            aligned = (begin // jnp.uint32(128) * jnp.uint32(128)).astype(jnp.int32)
            shift = (begin % jnp.uint32(128)).astype(jnp.int32)
            staging[...] = jnp.zeros((planes,256),jnp.uint32)
            first = pltpu.make_async_copy(
                source.at[:,pl.ds(aligned,128)],
                staging.at[:,pl.ds(0,128)],sem)
            first.start()
            first.wait()
            @pl.when(shift + length.astype(jnp.int32) > 128)
            def second_tile():
                second = pltpu.make_async_copy(
                    source.at[:,pl.ds(aligned + 128,128)],
                    staging.at[:,pl.ds(128,128)],sem)
                second.start()
                second.wait()
            positions = jnp.arange(128,dtype=jnp.int32) + shift
            values = _split_take(
                staging[:,pl.ds(0,128)],staging[:,pl.ds(128,128)],positions)
            out[0,:,:] = jnp.where(lanes[None,:] < length,values,jnp.uint32(0))

    def count_kernel(ranges,index,prior,out):
        peer = pl.program_id(0)
        lanes = jnp.arange(128,dtype=jnp.uint32)
        starts,counts = ranges[0,:],ranges[1,:]
        bad = (jnp.any((lanes < world_size) &
                       ((counts > n) | (starts > jnp.uint32(n) - counts))) |
               (ranges[2,0] != 0) | (prior[0,0] != 0))
        count = select_peer(counts,peer,lanes)
        chunk_index = jnp.minimum(index[0],jnp.uint32(n // chunk_width))
        offset = chunk_index * jnp.uint32(chunk_width)
        remaining = jnp.where(offset < count,count - offset,jnp.uint32(0))
        length = jnp.where(
            bad, jnp.uint32(0), jnp.minimum(jnp.uint32(chunk_width),remaining))
        out[0,0,:] = jnp.where(lanes == 0,length,jnp.uint32(0))
        out[0,1,:] = jnp.where(lanes == 0,bad.astype(jnp.uint32),jnp.uint32(0))

    packed = pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((world_size,planes,chunk_width),jnp.uint32),
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),
                  pl.BlockSpec((3,128)),pl.BlockSpec((1,)),pl.BlockSpec((1,128))),
        out_specs=pl.BlockSpec((1,planes,128),lambda peer,tile:(peer,0,tile)),
        grid=(world_size,tile_count),
        scratch_shapes=(pltpu.VMEM((planes,256),jnp.uint32),pltpu.SemaphoreType.DMA),
        interpret=interpret,name='beam_final_peer_chunk')(
            payload,intervals,chunk,prior_error)
    controls = pl.pallas_call(count_kernel,
        out_shape=jax.ShapeDtypeStruct((world_size,2,128),jnp.uint32),
        in_specs=(pl.BlockSpec((3,128)),pl.BlockSpec((1,)),pl.BlockSpec((1,128))),
        out_specs=pl.BlockSpec((1,2,128),lambda peer:(peer,0,0)),
        grid=(world_size,),interpret=interpret,
        name='beam_final_peer_chunk_counts')(intervals,chunk,prior_error)
    return packed,controls
