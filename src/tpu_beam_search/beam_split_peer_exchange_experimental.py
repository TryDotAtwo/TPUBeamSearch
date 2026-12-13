"""Experimental split one-peer, count-bounded transport for device pipelines.

An opt-in S3 path uses sequential peer transactions, optionally scheduling
independent scoring between the first start and wait. The caller MUST
collectively validate the send and receive counts before start, keep all future fields live until done,
and neither inspect nor reuse the pending destination while DMA is in flight.
All ranks must call the same peer offset and collective in the same order.
Publication, common error handling, and bounded slot reuse are caller duties.

XLA may insert copies despite input/output aliases. This primitive does not
guarantee scheduling or simultaneous DMA/compute-engine activity: place
explicit dependencies around independent work and verify the compiled trace.
"""
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


class PeerFuture(NamedTuple):
    send_semaphores: object
    receive_semaphores: object
    retained_source: object
    pending_destination: object
    send_count: object


def make_split_peer_exchange(mesh, *, capacity, peer_offset, collective_id):
    """Return `(start, done)` for one matched, preflighted peer transaction.

    Each occupied tile carries 128 complete eight-word records. Last-tile
    padding is sent as in the existing tiled exchange. Unreceived tiles retain
    the caller-supplied neutral buffer. Counts are uint32 `[1, 128]`; lane 0
    is the logical record count. The returned send count is part of the future
    because it determines which independent send semaphores must be joined.
    """
    ranks = mesh.size
    if (type(ranks) is not int or ranks < 2 or type(capacity) is not int
            or capacity < 128 or capacity > 4096 or capacity % 128
            or type(peer_offset) is not int or not 1 <= peer_offset < ranks
            or type(collective_id) is not int or collective_id < 0):
        raise ValueError('invalid split peer exchange geometry')
    tiles = capacity // 128
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    sem = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)

    def check_count(count):
        if count.shape != (1, 128) or count.dtype != jnp.uint32:
            raise ValueError('count must be uint32[1,128]')

    def start_kernel(count, source, _neutral, send_sems, recv_sems, _retained, dest):
        rank = lax.axis_index('core')
        left = lax.rem(rank - peer_offset + ranks, ranks)
        right = lax.rem(rank + peer_offset, ranks)
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(barrier, device_id=(left,), device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, 1)

        def launch(index, unused):
            offset = pl.multiple_of(index * 128, 128)
            section = pl.ds(offset, 128)

            @pl.when(count[0, 0] > offset)
            def send():
                pltpu.make_async_remote_copy(source.at[:, section], dest.at[:, section],
                    send_sems.at[index], recv_sems.at[index], device_id=(right,),
                    device_id_type=pl.DeviceIdType.MESH).start()
            return unused

        lax.fori_loop(0, tiles, launch, jnp.int32(0))

    def done_kernel(sent, received, _retained, dest, send_sems, recv_sems, _out):
        def wait(index, unused):
            offset = pl.multiple_of(index * 128, 128)
            section = pl.ds(offset, 128)

            @pl.when(sent[0, 0] > offset)
            def wait_send():
                pltpu.make_async_copy(dest.at[:, section], dest.at[:, section],
                                      send_sems.at[index]).wait()

            @pl.when(received[0, 0] > offset)
            def wait_receive():
                pltpu.make_async_copy(dest.at[:, section], dest.at[:, section],
                                      recv_sems.at[index]).wait()
            return unused

        lax.fori_loop(0, tiles, wait, jnp.int32(0))

    def start(send_count, source, neutral):
        check_count(send_count)
        if (source.shape != (8, capacity) or neutral.shape != source.shape
                or source.dtype != jnp.uint32 or neutral.dtype != jnp.uint32):
            raise ValueError('source and neutral must be uint32[8,capacity]')
        shape = jax.ShapeDtypeStruct(source.shape, source.dtype)
        spec = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, in_specs=(hbm, hbm),
                                           out_specs=(sem, sem, hbm, hbm))
        send, recv, retained, pending = pl.pallas_call(start_kernel,
            out_shape=(pltpu.SemaphoreType.DMA((tiles,)), pltpu.SemaphoreType.DMA((tiles,)),
                       shape, shape), grid_spec=spec, input_output_aliases={1: 2, 2: 3},
            compiler_params=pltpu.CompilerParams(collective_id=collective_id),
            name='beam_split_peer_start')(send_count, source, neutral)
        return PeerFuture(send, recv, retained, pending, send_count)

    def done(future, receive_count):
        if not isinstance(future, PeerFuture):
            raise TypeError('expected PeerFuture')
        check_count(future.send_count)
        check_count(receive_count)
        spec = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2,
                                           in_specs=(hbm, hbm, sem, sem), out_specs=hbm)
        shape = jax.ShapeDtypeStruct(future.pending_destination.shape,
                                    future.pending_destination.dtype)
        return pl.pallas_call(done_kernel, out_shape=shape, grid_spec=spec,
            input_output_aliases={3: 0}, name='beam_split_peer_done')(
                future.send_count, receive_count, future.retained_source,
                future.pending_destination, future.send_semaphores, future.receive_semaphores)

    return start, done
