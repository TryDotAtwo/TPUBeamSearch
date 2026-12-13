"""Experimental local A/B append while peer payload DMAs are in flight.

This is a private transaction building block, not the search dispatcher. The
caller must preflight and collectively agree wire counts before entering it,
hold exclusive ownership of A/B/control, and perform rank-wide failure
agreement before publishing the returned banks. No performance or real
compute/DMA overlap is claimed until measured on physical TPU.
"""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .beam_collector import pallas_collector_preflight
from .beam_collector_resident import _resident_append_body
from .beam_remote_exchange import _make_count_exchange


def make_overlap_local_transport(mesh, *, capacity, interpret=False):
    """Overlap one preflighted local partition append with the first peer epoch.

    Sending counts are in peer-epoch order. The first two output slots are
    private staging; snapshots start at slot two. Each tile owns distinct remote
    send/receive semaphores. Local append DMA uses another semaphore and never
    touches the wire slots. Every transfer and snapshot completes, and the
    peer acknowledges the slot, before an epoch can reuse it.
    """
    ranks = mesh.size
    if (type(ranks) is not int or ranks < 2 or type(capacity) is not int
            or capacity < 128 or capacity > 4096 or capacity % 128):
        raise ValueError('invalid overlap transport geometry')
    if interpret is not False and not isinstance(interpret, pltpu.InterpretParams):
        raise ValueError('requires physical TPU or explicit TPU InterpretParams')
    epochs = ranks - 1
    exchange_counts = _make_count_exchange(mesh, interpret)

    def exchange(send_counts, payload, neutral, a, b, grouped, controls, counts, offsets,
                 received_counts=None):
        if (send_counts.shape != (epochs, 128) or payload.shape != (epochs, 8, capacity)
                or neutral.shape != (8, capacity)
                or a.ndim != 3 or a.shape[1] != 8 or b.shape != a.shape
                or a.shape[2] < 128 or a.shape[2] % 128 or a.shape[2] > 0x7fffffff
                or controls.shape != (a.shape[0], 8, 128)
                or grouped.ndim != 2 or grouped.shape[0] != 8
                or grouped.shape[1] < 128 or grouped.shape[1] > 16384
                or grouped.shape[1] & (grouped.shape[1] - 1)
                or offsets.shape != counts.shape
                or (received_counts is not None and received_counts.shape != send_counts.shape)):
            raise ValueError('invalid overlap inputs')
        if any(x.dtype != jnp.uint32 for x in
               (send_counts, payload, neutral, a, b, grouped, controls, counts, offsets)) or (
                received_counts is not None and received_counts.dtype != jnp.uint32):
            raise ValueError('overlap inputs require uint32')
        shards, _, bank_capacity = a.shape
        source_capacity = grouped.shape[1]
        plan, fatal = pallas_collector_preflight(
            controls, counts, capacity=bank_capacity, interpret=interpret)
        # The integrated caller already exchanged and collectively validated
        # counts. Standalone tests may instead ask this block to exchange them.
        received = exchange_counts(send_counts) if received_counts is None else received_counts

        def kernel(send, recv, wire, empty, ai, bi, source, ci, admission, source_offsets, failure,
                   wire_out, ao, bo, co, local_sems, send_sems, recv_sems, ready_sems, ack_sems,
                   tile, first, second, plan_v, offsets_v, control_v, fatal_v, append_sem):
            epoch = pl.program_id(0)
            slot = lax.rem(epoch, jnp.int32(2))
            rank = lax.axis_index('core')
            right = lax.rem(rank + epoch + 1, jnp.int32(ranks))
            left = lax.rem(rank - epoch - 1 + ranks, jnp.int32(ranks))
            pl.semaphore_signal(ready_sems.at[slot], inc=1, device_id=(left,),
                                device_id_type=pl.DeviceIdType.MESH)
            pl.semaphore_wait(ready_sems.at[slot], 1)

            def transfer(index):
                offset = pl.multiple_of(index * 128, 128)
                section = pl.ds(offset, 128)
                op = pltpu.make_async_remote_copy(
                    wire.at[epoch, :, section], wire_out.at[slot, :, section],
                    send_sems.at[slot, index], recv_sems.at[slot, index],
                    device_id=(right,), device_id_type=pl.DeviceIdType.MESH)
                return offset, section, op

            def start_tile(index, unused):
                offset, _, op = transfer(index)

                @pl.when(send[epoch, 0] > offset)
                def start():
                    op.start()
                return unused

            def complete_tile(index, unused):
                offset, section, op = transfer(index)

                @pl.when(send[epoch, 0] > offset)
                def sent():
                    op.wait_send()

                @pl.when(recv[epoch, 0] > offset)
                def received_tile():
                    op.wait_recv()
                    copy = pltpu.make_async_copy(wire_out.at[slot, :, section],
                        wire_out.at[2 + epoch, :, section], local_sems.at[slot])
                    copy.start()
                    copy.wait()

                @pl.when(recv[epoch, 0] <= offset)
                def empty_tile():
                    copy = pltpu.make_async_copy(empty.at[:, section],
                        wire_out.at[2 + epoch, :, section], local_sems.at[slot])
                    copy.start()
                    copy.wait()
                return unused

            lax.fori_loop(0, capacity // 128, start_tile, jnp.int32(0))

            @pl.when(epoch == 0)
            def append_local():
                _resident_append_body(ai, bi, source, ci, admission, source_offsets, failure, ao, bo, co,
                    tile, first, second, plan_v, offsets_v, control_v, fatal_v, append_sem,
                    shards=shards, source_capacity=source_capacity)

            lax.fori_loop(0, capacity // 128, complete_tile, jnp.int32(0))
            pl.semaphore_signal(ack_sems.at[slot], inc=1, device_id=(left,),
                                device_id_type=pl.DeviceIdType.MESH)
            pl.semaphore_wait(ack_sems.at[slot], 1)

        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        tile_semaphores = (2, capacity // 128)
        grid_spec = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, in_specs=(hbm,) * 9,
            out_specs=(hbm,) * 4, grid=(epochs,), scratch_shapes=(
                pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA(tile_semaphores),
                pltpu.SemaphoreType.DMA(tile_semaphores), pltpu.SemaphoreType.REGULAR((2,)),
                pltpu.SemaphoreType.REGULAR((2,)), pltpu.VMEM((1, 8, 128), jnp.uint32),
                pltpu.VMEM((8, 128), jnp.uint32), pltpu.VMEM((8, 128), jnp.uint32),
                pltpu.VMEM(plan.shape, jnp.uint32), pltpu.VMEM(offsets.shape, jnp.uint32),
                pltpu.VMEM(controls.shape, jnp.uint32), pltpu.VMEM((1, 128), jnp.uint32),
                pltpu.SemaphoreType.DMA))
        outputs = (pltpu.HBM((epochs + 2, 8, capacity), jnp.uint32),
                   *(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (a, b, controls)))
        snapshots, aa, bb, cc = pl.pallas_call(kernel, out_shape=outputs, grid_spec=grid_spec,
            input_output_aliases={4: 1, 5: 2, 7: 3}, interpret=interpret,
            name='beam_overlap_local_append_with_peer_dma')(
                send_counts, received, payload, neutral, a, b, grouped, controls, plan, offsets, fatal)
        return snapshots, received, aa, bb, cc, fatal

    return exchange
