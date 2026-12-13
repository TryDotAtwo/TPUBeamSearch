"""Peer-count preflight, snapshot RDMA and bounded S3 collector admission."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _receive_limit(limit, ranks, capacity):
    if limit is None:
        return (ranks - 1) * capacity
    if type(limit) is not int or not 0 <= limit <= 0xffffffff:
        raise ValueError('recv_slot_capacity must be an unsigned 32-bit integer')
    return limit


def _make_count_exchange(mesh, interpret, *, broadcast=False):
    """Send row e (or the same flag) to (rank+e+1) % ranks, into its own HBM row."""
    ranks = mesh.size
    epochs = ranks - 1
    if epochs < 1:
        raise ValueError('count exchange requires at least two ranks')
    if interpret is not False and not isinstance(interpret, pltpu.InterpretParams):
        raise ValueError('multi-rank transport requires physical execution or explicit TPU InterpretParams')

    def kernel(source, received, send, recv, ready):
        epoch = pl.program_id(0)
        rank = lax.axis_index('core')
        right = lax.rem(rank + epoch + 1, jnp.int32(ranks))
        left = lax.rem(rank - epoch - 1 + ranks, jnp.int32(ranks))
        pl.semaphore_signal(ready.at[epoch], inc=1, device_id=(left,),
                            device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(ready.at[epoch], 1)
        source_row = pl.ds(0 if broadcast else epoch, 1)
        transfer = pltpu.make_async_remote_copy(
            source.at[source_row], received.at[pl.ds(epoch, 1)], send.at[epoch], recv.at[epoch],
            device_id=(right,), device_id_type=pl.DeviceIdType.MESH)
        transfer.start()
        transfer.wait_send()
        transfer.wait_recv()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(kernel, out_shape=pltpu.HBM((epochs, 128), jnp.uint32),
        in_specs=(hbm,), out_specs=hbm, grid=(epochs,),
        scratch_shapes=(pltpu.SemaphoreType.DMA((epochs,)),
                        pltpu.SemaphoreType.DMA((epochs,)),
                        pltpu.SemaphoreType.REGULAR((epochs,))),
        interpret=interpret, name='beam_stream3_peer_errors' if broadcast else 'beam_stream3_peer_counts')


def _make_payload_exchange(mesh, capacity, interpret):
    ranks = mesh.size
    epochs = ranks - 1

    def kernel(send_counts, recv_counts, payload_ref, neutral_ref, payload_out,
               local_sems, send_sems, recv_sems, ready_sems, ack_sems):
        epoch = pl.program_id(0)
        slot = lax.rem(epoch, jnp.int32(2))
        my_id = lax.axis_index('core')
        right = lax.rem(my_id + epoch + 1, jnp.int32(ranks))
        left = lax.rem(my_id - epoch - 1 + ranks, jnp.int32(ranks))
        pl.semaphore_signal(ready_sems.at[slot], inc=1, device_id=(left,),
                            device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(ready_sems.at[slot], 1)
        transfer = pltpu.make_async_remote_copy(
            payload_ref.at[epoch], payload_out.at[slot],
            send_sems.at[slot], recv_sems.at[slot], device_id=(right,),
            device_id_type=pl.DeviceIdType.MESH)
        send_nonzero = send_counts[epoch, 0] != 0
        recv_nonzero = recv_counts[epoch, 0] != 0

        @pl.when(send_nonzero)
        def send():
            transfer.start()
            transfer.wait_send()

        @pl.when(recv_nonzero)
        def receive():
            transfer.wait_recv()
            consume = pltpu.make_async_copy(
                payload_out.at[slot], payload_out.at[2 + epoch], local_sems.at[slot])
            consume.start()
            consume.wait()

        @pl.when(~recv_nonzero)
        def receive_zero():
            consume = pltpu.make_async_copy(
                neutral_ref, payload_out.at[2 + epoch], local_sems.at[slot])
            consume.start()
            consume.wait()

        pl.semaphore_signal(ack_sems.at[slot], inc=1, device_id=(left,),
                            device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(ack_sems.at[slot], 1)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2, in_specs=(hbm, hbm), out_specs=hbm, grid=(epochs,),
        scratch_shapes=(pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.REGULAR((2,)), pltpu.SemaphoreType.REGULAR((2,))))
    return pl.pallas_call(kernel, out_shape=pltpu.HBM((epochs + 2, 8, capacity), jnp.uint32),
        grid_spec=grid_spec, interpret=interpret, name='beam_stream3_variable_count_exchange')


def make_variable_exchange_call(mesh, *, capacity=128, interpret=False):
    """Raw exchange. Control counts must match wire counts, both in [0,capacity]."""
    exchange_counts = _make_count_exchange(mesh, interpret)
    exchange_payload = _make_payload_exchange(mesh, capacity, interpret)

    def exchange(count_control, payload, counts, neutral):
        received = exchange_counts(counts)
        return exchange_payload(count_control, received, payload, neutral), received

    return exchange


def _pallas_receive_error(received, source_count, *, capacity, recv_slot_capacity, interpret,
                          send_error=None):
    """Reject an oversized source, malformed peer count or excessive aggregate."""
    if send_error is None:
        send_error = jnp.zeros((1, 128), jnp.uint32)

    def check(counts, source, invalid_send, out):
        failed = (source[0] > jnp.uint32(capacity)) | (invalid_send[0, 0] != 0)
        room = jnp.uint32(recv_slot_capacity)
        for epoch in range(received.shape[0]):
            amount = counts[epoch, 0]
            fits = (amount <= jnp.uint32(capacity)) & (amount <= room)
            failed |= ~fits
            # Subtract only a valid count. Malformed uint32 input cannot wrap
            # around and make a later peer appear to fit.
            room -= jnp.where(fits, amount, jnp.uint32(0))
        out[...] = jnp.where(jnp.arange(128)[None] == 0, failed.astype(jnp.uint32), jnp.uint32(0))

    return pl.pallas_call(check, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
        interpret=interpret, name='beam_stream3_receive_capacity')(received, source_count, send_error)


def _pallas_mark_fatal(controls, error, interpret):
    def mark(c, e, out):
        flag = (jnp.arange(8)[None, :, None] == 7) & (jnp.arange(128)[None, None] == 0)
        out[...] = c[...] | jnp.where(flag, e[0, 0], jnp.uint32(0))

    spec = pl.BlockSpec((1, 8, 128), lambda shard: (shard, 0, 0))
    return pl.pallas_call(mark, out_shape=jax.ShapeDtypeStruct(controls.shape, jnp.uint32),
        in_specs=(spec, pl.BlockSpec(error.shape)), out_specs=spec, grid=(controls.shape[0],),
        interpret=interpret, name='beam_stream3_mark_fatal')(controls, error)


def _make_collector_transport(mesh, capacity, recv_slot_capacity, interpret, experimental_resident,
                              experimental_tiled_transport=False, experimental_pipeline_tiles=False):
    from .beam_receive_batch import pallas_collect_received

    exchange_counts = _make_count_exchange(mesh, interpret)
    exchange_errors = _make_count_exchange(mesh, interpret, broadcast=True)
    if experimental_tiled_transport:
        from .beam_remote_exchange_tiled import _make_tiled_payload_exchange
        exchange_payload = _make_tiled_payload_exchange(
            mesh, capacity, interpret, pipeline_tiles=experimental_pipeline_tiles)
    else:
        exchange_payload = _make_payload_exchange(mesh, capacity, interpret)
    epochs = mesh.size - 1
    shape = jax.ShapeDtypeStruct((epochs, 128), jnp.uint32)

    def guard_counts(send, recv, own_error, peer_errors, send_out, recv_out, error_out):
        # Every rank sees its own error and one immutable error from every peer.
        remote_error = jnp.max(peer_errors[...].astype(jnp.int32), axis=0)[None].astype(jnp.uint32)
        common = own_error[...] | remote_error
        send_out[...] = jnp.where(common[0, 0] == 0, send[...], jnp.uint32(0))
        recv_out[...] = jnp.where(common[0, 0] == 0, recv[...], jnp.uint32(0))
        error_out[...] = common

    agree = pl.pallas_call(guard_counts,
        out_shape=(shape, shape, jax.ShapeDtypeStruct((1, 128), jnp.uint32)),
        interpret=interpret, name='beam_stream3_agree_capacity')

    def prepare(controls, counts, source_count, send_error=None):
        received = exchange_counts(counts)
        local_error = _pallas_receive_error(received, source_count, capacity=capacity,
            recv_slot_capacity=recv_slot_capacity, interpret=interpret, send_error=send_error)
        peer_errors = exchange_errors(local_error)
        send, recv, failed = agree(counts, received, local_error, peer_errors)
        return _pallas_mark_fatal(controls, failed, interpret), send, recv

    def rank_kernel(out):
        rank = lax.axis_index('core').astype(jnp.uint32)
        out[...] = jnp.where(jnp.arange(128)[None] == 0, rank, jnp.uint32(0))

    rank_call = pl.pallas_call(rank_kernel, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
        interpret=interpret, name='beam_receive_rank_control')

    def collect(a, b, controls, wire, send, recv, neutral, *, snapshots=None):
        if snapshots is None:
            snapshots = exchange_payload(send, recv, wire, neutral)
        return pallas_collect_received(a, b, snapshots, controls, recv, rank_call(),
                                       interpret=interpret, experimental_resident=experimental_resident)

    return prepare, collect


def make_exchange_collect_call(mesh, *, capacity=128, interpret=False, recv_slot_capacity=None,
                               experimental_resident_collector=False):
    """Admit all remote peers once, after the round's common receive preflight."""
    if type(experimental_resident_collector) is not bool:
        raise ValueError('experimental_resident_collector must be bool')
    limit = _receive_limit(recv_slot_capacity, mesh.size, capacity)
    prepare, collect = _make_collector_transport(mesh, capacity, limit, interpret,
                                                 experimental_resident_collector)

    def local_program(a, b, controls, wire, counts, neutral):
        controls, send, recv = prepare(controls, counts, jnp.zeros((1,), jnp.uint32))
        return collect(a, b, controls, wire, send, recv, neutral)

    return local_program


def make_stream3_collect_call(mesh, *, interpret=False, recv_slot_capacity=None,
                              experimental_resident_collector=False):
    """Threshold/dedup/route and admit one 128-candidate S3 input per rank.

    A bad source count or receive plan rejects the entire round before payload
    and both admissions. Collector failures remain sticky on the affected rank.
    The caller owns the private A/B/control tuples until all ranks agree to publish.
    The optional resident scatter preserves this ownership contract and does
    not establish overlap with S4 or physical buffer reuse by JAX.
    """
    from .beam_external_sort import pallas_external_stream3
    from .beam_stream3 import pallas_stream3_send_error, pallas_stream3_wire_slots
    from .beam_collector import pallas_collect

    if type(experimental_resident_collector) is not bool:
        raise ValueError('experimental_resident_collector must be bool')
    ranks = mesh.size
    limit = _receive_limit(recv_slot_capacity, ranks, 128)
    if ranks > 1:
        prepare, collect = _make_collector_transport(mesh, 128, limit, interpret,
                                                     experimental_resident_collector)

    def local_program(a, b, controls, words, payload, count, threshold, neutral):
        if words.shape != (8, 128) or neutral.shape != (8, 128):
            raise ValueError('integrated wire gate currently requires128 candidates')
        local, remote, local_count, send_count, send_offset = pallas_external_stream3(
            words, payload, count, threshold, local_rank=0 if ranks == 1 else None,
            world_size=ranks, interpret=interpret)
        if ranks == 1:
            error = _pallas_receive_error(jnp.zeros((1, 128), jnp.uint32), count,
                capacity=128, recv_slot_capacity=limit, interpret=interpret)
            controls = _pallas_mark_fatal(controls, error, interpret)
            return pallas_collect(a, b, local, controls, local_count, interpret=interpret,
                                  experimental_resident=experimental_resident_collector)
        wire, counts = pallas_stream3_wire_slots(remote, send_count, send_offset,
            local_rank=None, world_size=ranks, interpret=interpret)
        send_error = pallas_stream3_send_error(send_count, send_offset, local_rank=None,
            world_size=ranks, capacity=128, interpret=interpret)
        controls, send, recv = prepare(controls, counts, count, send_error)
        a, b, controls, _ = pallas_collect(a, b, local, controls, local_count, interpret=interpret,
                                           experimental_resident=experimental_resident_collector)
        return collect(a, b, controls, wire, send, recv, neutral)

    return local_program
