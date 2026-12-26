"""Serialized bounded final all-to-all snapshots; physical acceptance pending."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from .beam_remote_exchange import _bounded_transfer_tiles, _chunk_prefix_tiles
from .beam_s5_request import make_s5_request_call


MAX_VARIABLE_CHUNK = 16384


def _make_final_chunk_exchange_128(mesh, *, planes, interpret=False):
    """Keep the accepted one-tile S5 transport ABI unchanged."""
    ranks = mesh.size
    def preflight(c, out):
        bad = jnp.any(c[:, 0, 0] > 128) | jnp.any(c[:, 1, :] != 0)
        out[...] = jnp.where(jnp.arange(128)[None, :] == 0,
                             bad.astype(jnp.uint32), jnp.uint32(0))
    check = pl.pallas_call(
        preflight, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
        interpret=interpret, name='beam_final_exchange_preflight')
    agree = make_s5_request_call(mesh, interpret=interpret)

    def kernel(payload, controls, error, out, counts, local_sem, cs, cr,
               ps, pr, ready, ack, stage, count_stage):
        rank = lax.axis_index('core') if ranks > 1 else jnp.int32(0)
        stage[...] = jnp.zeros((planes, 128), jnp.uint32)
        count_stage[...] = jnp.zeros((2, 128), jnp.uint32)
        for source in range(ranks):
            clear = pltpu.make_async_copy(stage, out.at[source], local_sem)
            clear.start()
            clear.wait()
            clear_count = pltpu.make_async_copy(
                count_stage.at[pl.ds(0, 1)], counts.at[source], local_sem)
            clear_count.start()
            clear_count.wait()
        @pl.when(error[0, 0] == 0)
        def exchange():
            own_count = controls[rank, 0, 0]
            count_stage[0, :] = jnp.where(
                jnp.arange(128) == 0, own_count, jnp.uint32(0))
            write_count = pltpu.make_async_copy(
                count_stage.at[pl.ds(0, 1)], counts.at[rank], local_sem)
            write_count.start()
            write_count.wait()
            @pl.when(own_count != 0)
            def own():
                load = pltpu.make_async_copy(payload.at[rank], stage, local_sem)
                load.start()
                load.wait()
                store = pltpu.make_async_copy(stage, out.at[rank], local_sem)
                store.start()
                store.wait()
            for offset in range(1, ranks):
                right = lax.rem(rank + offset, jnp.int32(ranks))
                left = lax.rem(rank - offset + ranks, jnp.int32(ranks))
                slot = (offset - 1) % 2
                pl.semaphore_signal(ready.at[slot], 1, device_id=(left,),
                                    device_id_type=pl.DeviceIdType.MESH)
                pl.semaphore_wait(ready.at[slot], 1)
                outgoing = controls[right, 0, 0]
                count_stage[0, :] = jnp.where(
                    jnp.arange(128) == 0, outgoing, jnp.uint32(0))
                transfer_count = pltpu.make_async_remote_copy(
                    count_stage.at[pl.ds(0, 1)], counts.at[rank],
                    send_sem=cs.at[slot], recv_sem=cr.at[slot],
                    device_id=(right,), device_id_type=pl.DeviceIdType.MESH)
                transfer_count.start()
                transfer_count.wait_send()
                transfer_count.wait_recv()
                read_count = pltpu.make_async_copy(
                    counts.at[left], count_stage.at[pl.ds(1, 1)], local_sem)
                read_count.start()
                read_count.wait()
                transfer = pltpu.make_async_remote_copy(
                    payload.at[right], out.at[rank],
                    send_sem=ps.at[slot], recv_sem=pr.at[slot],
                    device_id=(right,), device_id_type=pl.DeviceIdType.MESH)
                @pl.when(outgoing != 0)
                def send():
                    transfer.start()
                    transfer.wait_send()
                @pl.when(count_stage[1, 0] != 0)
                def receive():
                    transfer.wait_recv()
                pl.semaphore_signal(ack.at[slot], 1, device_id=(left,),
                                    device_id_type=pl.DeviceIdType.MESH)
                pl.semaphore_wait(ack.at[slot], 1)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    wire = pl.pallas_call(
        kernel,
        out_shape=(pltpu.HBM((ranks, planes, 128), jnp.uint32),
                   pltpu.HBM((ranks, 1, 128), jnp.uint32)),
        in_specs=(hbm, pl.BlockSpec((ranks, 2, 128)), pl.BlockSpec((1, 128))),
        out_specs=(hbm, hbm),
        scratch_shapes=(pltpu.SemaphoreType.DMA,
                        *[pltpu.SemaphoreType.DMA((2,)) for _ in range(4)],
                        pltpu.SemaphoreType.REGULAR((2,)),
                        pltpu.SemaphoreType.REGULAR((2,)),
                        pltpu.VMEM((planes, 128), jnp.uint32),
                        pltpu.VMEM((2, 128), jnp.uint32)),
        interpret=interpret, name='beam_final_chunk_exchange')

    def call(payload, controls):
        if (payload.shape != (ranks, planes, 128)
                or controls.shape != (ranks, 2, 128)
                or any(x.dtype != jnp.uint32 for x in (payload, controls))):
            raise ValueError('invalid final chunk exchange ABI')
        error = agree(check(controls))
        received, counts = wire(payload, controls, error)
        return received, counts, error
    return call


def _make_live_final_payload_exchange(mesh, *, planes, chunk_width, interpret):
    ranks = mesh.size
    widths = tuple(1 << bit for bit in range((chunk_width // 128).bit_length() - 1, -1, -1))

    def section(tiles, width):
        start = pl.multiple_of(_chunk_prefix_tiles(tiles, width) * 128, 128)
        return pl.ds(start, width * 128)

    def kernel(payload, controls, counts, error, out, local_sem, send_sems,
               recv_sems, ready, ack, count_stage):
        rank = lax.axis_index('core') if ranks > 1 else jnp.int32(0)

        @pl.when(error[0, 0] == 0)
        def exchange():
            own_tiles = _bounded_transfer_tiles(controls[rank, 0, 0], chunk_width)
            for width in widths:
                @pl.when((own_tiles & jnp.uint32(width)) != 0)
                def copy_own():
                    rows = section(own_tiles, width)
                    pltpu.async_copy(payload.at[rank, :, rows], out.at[rank, :, rows],
                                     local_sem).wait()

            def peer(peer_index, _):
                offset = peer_index + 1
                right = lax.rem(rank + offset, jnp.int32(ranks))
                left = lax.rem(rank - offset + ranks, jnp.int32(ranks))
                send_tiles = _bounded_transfer_tiles(controls[right, 0, 0], chunk_width)
                pltpu.async_copy(counts.at[left], count_stage, local_sem).wait()
                recv_tiles = _bounded_transfer_tiles(count_stage[0, 0], chunk_width)

                @pl.when(recv_tiles != 0)
                def signal_ready():
                    pl.semaphore_signal(ready.at[peer_index], 1, device_id=(left,),
                                        device_id_type=pl.DeviceIdType.MESH)

                @pl.when(send_tiles != 0)
                def wait_ready():
                    pl.semaphore_wait(ready.at[peer_index], 1)

                for slot, width in enumerate(widths):
                    send = pltpu.make_async_remote_copy(
                        payload.at[right, :, section(send_tiles, width)],
                        out.at[rank, :, section(send_tiles, width)],
                        send_sem=send_sems.at[slot], recv_sem=recv_sems.at[slot],
                        device_id=(right,), device_id_type=pl.DeviceIdType.MESH)
                    receive = pltpu.make_async_remote_copy(
                        payload.at[right, :, :width * 128],
                        out.at[left, :, section(recv_tiles, width)],
                        send_sem=send_sems.at[slot], recv_sem=recv_sems.at[slot],
                        device_id=(right,), device_id_type=pl.DeviceIdType.MESH)

                    @pl.when((send_tiles & jnp.uint32(width)) != 0)
                    def post_send():
                        send.start()
                        send.wait_send()

                    @pl.when((recv_tiles & jnp.uint32(width)) != 0)
                    def finish_receive():
                        receive.wait_recv()

                # The next peer may already be ready. Only a signal for this
                # offset closes the lease on its source and destination.
                @pl.when(recv_tiles != 0)
                def signal_ack():
                    pl.semaphore_signal(ack.at[peer_index], 1, device_id=(left,),
                                        device_id_type=pl.DeviceIdType.MESH)

                @pl.when(send_tiles != 0)
                def wait_ack():
                    pl.semaphore_wait(ack.at[peer_index], 1)
                return ()

            if ranks > 1:
                lax.fori_loop(0, ranks - 1, peer, ())

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        kernel,
        out_shape=pltpu.HBM((ranks, planes, chunk_width), jnp.uint32),
        in_specs=(hbm, pl.BlockSpec((ranks, 2, 128)), hbm, pl.BlockSpec((1, 128))),
        out_specs=hbm,
        scratch_shapes=(pltpu.SemaphoreType.DMA,
                        pltpu.SemaphoreType.DMA((len(widths),)),
                        pltpu.SemaphoreType.DMA((len(widths),)),
                        pltpu.SemaphoreType.REGULAR((max(ranks - 1, 1),)),
                        pltpu.SemaphoreType.REGULAR((max(ranks - 1, 1),)),
                        pltpu.VMEM((1, 128), jnp.uint32)),
        grid=(), interpret=interpret, name='beam_final_live_payload_exchange')


def make_final_chunk_exchange(mesh, *, planes, chunk_width=128, variable_tiles=False,
                              interpret=False):
    """Exchange one bounded chunk per peer using 128-record DMA tiles.

    ``chunk_width`` can span multiple tiles. A small count exchange runs once,
    followed by a uniform tile grid for payload DMA. Every rank enters the same
    count and payload sequence, including empty/error ranks. Snapshots remain
    private after this call; this is not a direct-to-consumer overlap path.

    With ``variable_tiles`` only the rounded live prefix of each snapshot is
    defined, and on common error no payload bytes are defined. Only pass those
    snapshots to a count-masked consumer such as the response compactor.
    """
    ranks = mesh.size
    if (not isinstance(ranks, int) or not 1 <= ranks <= 128
            or type(planes) is not int or planes <= 0
            or type(chunk_width) is not int or chunk_width < 128
            or chunk_width % 128 or chunk_width & (chunk_width - 1)
            or (variable_tiles and chunk_width > MAX_VARIABLE_CHUNK)):
        raise ValueError('invalid final exchange geometry')
    if chunk_width == 128 and not variable_tiles:
        return _make_final_chunk_exchange_128(
            mesh, planes=planes, interpret=interpret)
    tile_count = chunk_width // 128

    def preflight(c, out):
        bad = jnp.any(c[:, 0, 0] > chunk_width) | jnp.any(c[:, 1, :] != 0)
        out[...] = jnp.where(jnp.arange(128)[None, :] == 0,
                             bad.astype(jnp.uint32), jnp.uint32(0))

    check = pl.pallas_call(
        preflight, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
        interpret=interpret, name='beam_final_exchange_preflight')
    agree = make_s5_request_call(mesh, interpret=interpret)

    def count_kernel(controls, error, out, local_sem, cs, cr, ready, ack,
                     count_stage):
        rank = lax.axis_index('core') if ranks > 1 else jnp.int32(0)
        count_stage[...] = jnp.zeros((2, 128), jnp.uint32)
        for source in range(ranks):
            clear_count = pltpu.make_async_copy(
                count_stage.at[pl.ds(0, 1)], out.at[source], local_sem)
            clear_count.start()
            clear_count.wait()
        @pl.when(error[0, 0] == 0)
        def exchange_counts():
            own_count = controls[rank, 0, 0]
            count_stage[0, :] = jnp.where(
                jnp.arange(128) == 0, own_count, jnp.uint32(0))
            write_count = pltpu.make_async_copy(
                count_stage.at[pl.ds(0, 1)], out.at[rank], local_sem)
            write_count.start()
            write_count.wait()
            for offset in range(1, ranks):
                right = lax.rem(rank + offset, jnp.int32(ranks))
                left = lax.rem(rank - offset + ranks, jnp.int32(ranks))
                slot = (offset - 1) % 2
                pl.semaphore_signal(ready.at[slot], 1, device_id=(left,),
                                    device_id_type=pl.DeviceIdType.MESH)
                pl.semaphore_wait(ready.at[slot], 1)
                outgoing = controls[right, 0, 0]
                count_stage[0, :] = jnp.where(
                    jnp.arange(128) == 0, outgoing, jnp.uint32(0))
                transfer_count = pltpu.make_async_remote_copy(
                    count_stage.at[pl.ds(0, 1)], out.at[rank],
                    send_sem=cs.at[slot], recv_sem=cr.at[slot],
                    device_id=(right,), device_id_type=pl.DeviceIdType.MESH)
                transfer_count.start()
                transfer_count.wait_send()
                transfer_count.wait_recv()
                read_count = pltpu.make_async_copy(
                    out.at[left], count_stage.at[pl.ds(1, 1)], local_sem)
                read_count.start()
                read_count.wait()
                pl.semaphore_signal(ack.at[slot], 1, device_id=(left,),
                                    device_id_type=pl.DeviceIdType.MESH)
                pl.semaphore_wait(ack.at[slot], 1)

    count_exchange = pl.pallas_call(
        count_kernel,
        out_shape=pltpu.HBM((ranks, 1, 128), jnp.uint32),
        in_specs=(pl.BlockSpec((ranks, 2, 128)), pl.BlockSpec((1, 128))),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(pltpu.SemaphoreType.DMA,
                        *[pltpu.SemaphoreType.DMA((2,)) for _ in range(2)],
                        pltpu.SemaphoreType.REGULAR((2,)),
                        pltpu.SemaphoreType.REGULAR((2,)),
                        pltpu.VMEM((2, 128), jnp.uint32)),
        interpret=interpret, name='beam_final_exchange_count')

    def payload_kernel(payload, controls, counts, error, out, local_sem,
                       ps, pr, ready, ack, stage, count_stage):
        rank = lax.axis_index('core') if ranks > 1 else jnp.int32(0)
        tile = pl.program_id(0)
        tile_start = jnp.uint32(tile * 128)
        stage[...] = jnp.zeros((planes, 128), jnp.uint32)
        count_stage[...] = jnp.zeros((2, 128), jnp.uint32)
        for source in range(ranks):
            clear = pltpu.make_async_copy(stage, out.at[source], local_sem)
            clear.start()
            clear.wait()
        @pl.when(error[0, 0] == 0)
        def exchange_payload():
            own_count = controls[rank, 0, 0]
            @pl.when(own_count > tile_start)
            def own():
                load = pltpu.make_async_copy(payload.at[rank], stage, local_sem)
                load.start()
                load.wait()
                store = pltpu.make_async_copy(stage, out.at[rank], local_sem)
                store.start()
                store.wait()
            for offset in range(1, ranks):
                right = lax.rem(rank + offset, jnp.int32(ranks))
                left = lax.rem(rank - offset + ranks, jnp.int32(ranks))
                slot = (offset - 1) % 2
                pl.semaphore_signal(ready.at[slot], 1, device_id=(left,),
                                    device_id_type=pl.DeviceIdType.MESH)
                pl.semaphore_wait(ready.at[slot], 1)
                outgoing = controls[right, 0, 0]
                # ``counts`` is an HBM ref. TPU Mosaic cannot lower a scalar
                # load from it; stage the source count row into VMEM first.
                read_count = pltpu.make_async_copy(
                    counts.at[left], count_stage.at[pl.ds(0, 1)], local_sem)
                read_count.start()
                read_count.wait()
                incoming = count_stage[0, 0]
                transfer = pltpu.make_async_remote_copy(
                    payload.at[right], out.at[rank],
                    send_sem=ps.at[slot], recv_sem=pr.at[slot],
                    device_id=(right,), device_id_type=pl.DeviceIdType.MESH)
                @pl.when(outgoing > tile_start)
                def send():
                    transfer.start()
                    transfer.wait_send()
                @pl.when(incoming > tile_start)
                def receive():
                    transfer.wait_recv()
                pl.semaphore_signal(ack.at[slot], 1, device_id=(left,),
                                    device_id_type=pl.DeviceIdType.MESH)
                pl.semaphore_wait(ack.at[slot], 1)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    if variable_tiles:
        payload_exchange = _make_live_final_payload_exchange(
            mesh, planes=planes, chunk_width=chunk_width, interpret=interpret)
    else:
        payload_exchange = pl.pallas_call(
            payload_kernel,
            out_shape=pltpu.HBM((ranks, planes, chunk_width), jnp.uint32),
            in_specs=(pl.BlockSpec((ranks, planes, 128), lambda tile: (0, 0, tile)),
                      pl.BlockSpec((ranks, 2, 128)), hbm,
                      pl.BlockSpec((1, 128))),
            out_specs=pl.BlockSpec((ranks, planes, 128),
                                   lambda tile: (0, 0, tile)),
            grid=(tile_count,),
            scratch_shapes=(pltpu.SemaphoreType.DMA,
                            *[pltpu.SemaphoreType.DMA((2,)) for _ in range(2)],
                            pltpu.SemaphoreType.REGULAR((2,)),
                            pltpu.SemaphoreType.REGULAR((2,)),
                            pltpu.VMEM((planes, 128), jnp.uint32),
                            pltpu.VMEM((2, 128), jnp.uint32)),
            interpret=interpret, name='beam_final_chunk_payload_exchange')

    def call(payload, controls):
        if (payload.shape != (ranks, planes, chunk_width)
                or controls.shape != (ranks, 2, 128)
                or any(x.dtype != jnp.uint32 for x in (payload, controls))):
            raise ValueError('invalid final chunk exchange ABI')
        error = agree(check(controls))
        counts = count_exchange(controls, error)
        received = payload_exchange(payload, controls, counts, error)
        return received, counts, error

    return call
