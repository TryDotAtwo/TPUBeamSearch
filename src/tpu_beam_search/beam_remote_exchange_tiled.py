"""Experimental peer DMA that transmits only occupied 128-record tiles.

Counts must already be validated and matched by the peers. The opt-in search
path has run on four physical v5e chips; DMA and compute overlap is unproven.
"""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .beam_remote_exchange import _make_count_exchange


def _make_tiled_payload_exchange(mesh, capacity, interpret, *, pipeline_tiles=False):
    """Build payload-only exchange after a checked peer-count agreement."""
    ranks = mesh.size
    if (type(ranks) is not int or ranks < 2 or type(capacity) is not int
            or capacity < 128 or capacity > 4096 or capacity % 128):
        raise ValueError('invalid tiled exchange geometry')
    if interpret is not False and not isinstance(interpret, pltpu.InterpretParams):
        raise ValueError('multi-rank transport requires physical execution or explicit TPU InterpretParams')
    if type(pipeline_tiles) is not bool:
        raise ValueError('pipeline_tiles must be bool')
    epochs = ranks - 1
    def kernel(send_counts, recv_counts, payload_ref, neutral_ref, payload_out,
               local_sems, send_sems, recv_sems, ready_sems, ack_sems):
        epoch = pl.program_id(0)
        slot = lax.rem(epoch, jnp.int32(2))
        rank = lax.axis_index('core')
        right = lax.rem(rank + epoch + 1, jnp.int32(ranks))
        left = lax.rem(rank - epoch - 1 + ranks, jnp.int32(ranks))
        pl.semaphore_signal(ready_sems.at[slot], inc=1, device_id=(left,),
                            device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(ready_sems.at[slot], 1)

        def tile_transfer(index):
            offset = pl.multiple_of(index * 128, 128)
            tile = pl.ds(offset, 128)
            transfer = pltpu.make_async_remote_copy(
                payload_ref.at[epoch, :, tile], payload_out.at[slot, :, tile],
                send_sems.at[slot, index], recv_sems.at[slot, index], device_id=(right,),
                device_id_type=pl.DeviceIdType.MESH)
            return offset, tile, transfer

        def start_tile(index, unused):
            offset, _, transfer = tile_transfer(index)

            @pl.when(send_counts[epoch, 0] > offset)
            def send():
                transfer.start()
            return unused

        def complete_tile(index, unused):
            offset, tile, transfer = tile_transfer(index)

            @pl.when(send_counts[epoch, 0] > offset)
            def send():
                if not pipeline_tiles:
                    transfer.start()
                transfer.wait_send()

            @pl.when(recv_counts[epoch, 0] > offset)
            def receive():
                transfer.wait_recv()
                copy = pltpu.make_async_copy(payload_out.at[slot, :, tile],
                    payload_out.at[2 + epoch, :, tile], local_sems.at[slot])
                copy.start()
                copy.wait()

            @pl.when(recv_counts[epoch, 0] <= offset)
            def receive_zero():
                copy = pltpu.make_async_copy(neutral_ref.at[:, tile],
                    payload_out.at[2 + epoch, :, tile], local_sems.at[slot])
                copy.start()
                copy.wait()

            return unused

        # Each live tile has a dedicated send/receive DMA semaphore. A start
        # never permits slot reuse: every send and receive is waited, each
        # snapshot is complete, and the peer ACK is joined before the next
        # generation. This overlaps independent tile transfers, not S1/S3/S4.
        if pipeline_tiles:
            lax.fori_loop(0, capacity // 128, start_tile, jnp.int32(0))
        lax.fori_loop(0, capacity // 128, complete_tile, jnp.int32(0))
        pl.semaphore_signal(ack_sems.at[slot], inc=1, device_id=(left,),
                            device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(ack_sems.at[slot], 1)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # Different tile DMAs may complete out of order. A shared byte-count
    # semaphore could let a later tile satisfy an earlier tile's receive wait.
    tile_semaphores = (2, capacity // 128)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2, in_specs=(hbm, hbm), out_specs=hbm, grid=(epochs,),
        scratch_shapes=(pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA(tile_semaphores),
                        pltpu.SemaphoreType.DMA(tile_semaphores), pltpu.SemaphoreType.REGULAR((2,)),
                        pltpu.SemaphoreType.REGULAR((2,))))
    exchange_payload = pl.pallas_call(kernel,
        out_shape=pltpu.HBM((epochs + 2, 8, capacity), jnp.uint32), grid_spec=grid_spec,
        interpret=interpret, name='beam_stream3_tiled_variable_count_exchange')
    return exchange_payload


def make_tiled_variable_exchange_call(mesh, *, capacity, interpret=False,
                                      experimental_pipeline_tiles=False):
    """Exchange logical counts and aligned payload tiles, retaining snapshots.

    The final occupied tile includes up to 127 padding records. Zero-count
    tiles are not sent remotely; the corresponding snapshot tiles are filled
    from ``neutral``. All ranks still execute the same peer epochs and ready/
    acknowledgement protocol. Before calling, validate every count against
    capacity and agree failures as for ``make_variable_exchange_call``.
    """
    exchange_payload = _make_tiled_payload_exchange(
        mesh, capacity, interpret, pipeline_tiles=experimental_pipeline_tiles)
    counts_exchange = _make_count_exchange(mesh, interpret)

    def exchange(count_control, payload, counts, neutral):
        received = counts_exchange(counts)
        return exchange_payload(count_control, received, payload, neutral), received

    return exchange
