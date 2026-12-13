"""Experimental whole-ring S3 dedup, routing and peer admission.

This is a correctness building block, not the search dispatcher. Its caller
must reserve room for the complete local and incoming transaction before the
call, retain exclusive ownership of A/B, agree any resulting error across
ranks, and discard all provisional writes on failure. The default
implementation is serialized. An opt-in pre-collect callback can service
resident state after the first split-peer start and before local S3 admission;
its presence does not establish physical engine overlap.
"""
from .beam_collector import pallas_collect, pallas_collector_hash_partition
from .beam_external_sort import pallas_external_stream3_split
from .beam_hash import pallas_route_hashes
from .beam_remote_exchange import (_make_collector_transport, _pallas_mark_fatal,
                                   _receive_limit)
from .beam_ring_accumulator import pallas_ring_stream3_dedup
from .beam_stream3 import pallas_stream3_send_error
from .beam_stream3_wire_tiled import pallas_stream3_wire_slots_tiled


def make_ring_stream3_collect_call(mesh, *, parent_batch, move_count, slot_count,
                                   padded_slot_capacity, interpret=False,
                                   recv_slot_capacity=None,
                                   experimental_resident_collector=False,
                                   experimental_tiled_transport=False,
                                   experimental_pipeline_tiles=False,
                                   experimental_overlap_local_transport=False,
                                   experimental_split_peer_transport=False,
                                   pre_collect_fn=None):
    """Construct a bounded complete-ring S3 transaction.

    Payload IDs and dedup scope match the logical S2 ring, while physical TPU
    slot padding is excluded from IDs. All peer send/receive plans are checked
    collectively before either local or remote admission. A later collector
    failure still requires the outer rank-wide agreement and rollback stated
    in the module contract. A pre-collect callback is restricted to split-peer
    plus local-overlap mode and runs before local S3 admission. Geometry is
    deliberately bounded until the
    tiled transport and receive compaction have been validated on hardware.
    """
    ranks = mesh.size
    if type(ranks) is not int or not 1 <= ranks <= 64:
        raise ValueError('invalid ring rank count')
    if (type(parent_batch) is not int or parent_batch <= 0
            or type(move_count) is not int or not 1 <= move_count <= 256
            or type(slot_count) is not int or not 1 <= slot_count <= 128
            or type(padded_slot_capacity) is not int or padded_slot_capacity < 128
            or padded_slot_capacity % 128
            or parent_batch * move_count > padded_slot_capacity):
        raise ValueError('invalid ring slot geometry')
    if (type(experimental_resident_collector) is not bool
            or type(experimental_tiled_transport) is not bool
            or type(experimental_pipeline_tiles) is not bool
            or type(experimental_overlap_local_transport) is not bool
            or type(experimental_split_peer_transport) is not bool
            or (experimental_pipeline_tiles and not experimental_tiled_transport)
            or (experimental_overlap_local_transport and
                (ranks == 1 or not experimental_tiled_transport))
            or (experimental_split_peer_transport and
                (ranks == 1 or not experimental_tiled_transport or interpret))):
        raise ValueError('experimental collector and transport options must be bool')
    if (pre_collect_fn is not None and
            (not callable(pre_collect_fn) or not experimental_split_peer_transport
             or not experimental_overlap_local_transport)):
        raise ValueError('pre-collect work requires split-peer and local-overlap transport')
    capacity = 1 << (slot_count * padded_slot_capacity - 1).bit_length()
    if capacity > 4096:
        raise ValueError('ring capacity exceeds bounded tiled wire capacity')
    if ranks > 1 and (ranks - 1) * capacity > 16384:
        raise ValueError('receive snapshot capacity exceeds external-sort bound')
    limit = _receive_limit(recv_slot_capacity, ranks, capacity)
    if ranks > 1:
        prepare, collect = _make_collector_transport(
            mesh, capacity, limit, interpret, experimental_resident_collector,
            experimental_tiled_transport, experimental_pipeline_tiles)
        if experimental_overlap_local_transport and not experimental_split_peer_transport:
            from .beam_overlap_local_transport import make_overlap_local_transport
            overlap = make_overlap_local_transport(mesh, capacity=capacity, interpret=interpret)
        if experimental_split_peer_transport:
            from .beam_split_peer_exchange_experimental import make_split_peer_exchange
            # This graph owns these collective IDs. Do not concurrently invoke
            # another collective using the same ID on this mesh.
            peers = tuple(make_split_peer_exchange(mesh, capacity=capacity,
                peer_offset=epoch + 1, collective_id=1001 + epoch)
                for epoch in range(ranks - 1))

    def call(a, b, controls, words, parent_counts, slot_errors, threshold, neutral,
             *, work_fn=None, work_value=None, pre_collect_value=None):
        import jax
        import jax.numpy as jnp

        if work_fn is not None and (not experimental_split_peer_transport or not callable(work_fn)):
            raise ValueError('interleaved work requires split peer transport')
        if ((pre_collect_fn is None) != (pre_collect_value is None)):
            raise ValueError('pre-collect callback and value must be supplied together')
        if words.shape != (slot_count, 8, padded_slot_capacity):
            raise ValueError('ring words do not match the configured slots')
        if neutral.shape != (8, capacity) or neutral.dtype != jnp.uint32:
            raise ValueError('neutral wire slot must match the ring capacity')
        unique, _, count, ring_error = pallas_ring_stream3_dedup(
            words, parent_counts, slot_errors, threshold, parent_batch=parent_batch,
            move_count=move_count, interpret=interpret)
        owners = pallas_route_hashes(unique[:4], world_size=ranks, shard_count=1,
                                     interpret=interpret)
        local, remote, local_count, send_count, send_offset = pallas_external_stream3_split(
            unique, owners[:1], count, local_rank=0 if ranks == 1 else None,
            world_size=ranks, interpret=interpret)
        if ranks == 1:
            controls = _pallas_mark_fatal(controls, ring_error, interpret)
            return pallas_collect(a, b, local, controls, local_count, interpret=interpret,
                                  experimental_resident=experimental_resident_collector)
        wire, counts = pallas_stream3_wire_slots_tiled(
            remote, send_count, send_offset, local_rank=None, world_size=ranks,
            interpret=interpret)
        send_error = pallas_stream3_send_error(send_count, send_offset, local_rank=None,
            world_size=ranks, capacity=capacity, interpret=interpret) | ring_error
        controls, send, recv = prepare(controls, counts, count[0, :1], send_error)
        if experimental_overlap_local_transport and not experimental_split_peer_transport:
            grouped, shard_counts, offsets = pallas_collector_hash_partition(
                local, local_count, shard_count=a.shape[0], interpret=interpret)
            snapshots, received, a, b, controls, _ = overlap(
                send, wire, neutral, a, b, grouped, controls, shard_counts, offsets,
                received_counts=recv)
            return collect(a, b, controls, wire, send, received, neutral, snapshots=snapshots)
        if not (experimental_split_peer_transport and experimental_overlap_local_transport):
            a, b, controls, _ = pallas_collect(a, b, local, controls, local_count,
                interpret=interpret, experimental_resident=experimental_resident_collector)
        if experimental_split_peer_transport:
            # The collective prepare above makes even failure/empty epochs
            # rank-consistent. Until done, each future exclusively owns its
            # source and destination; no S1 overlap is claimed in this path.
            received = []
            for epoch, (start, done) in enumerate(peers):
                future = start(send[epoch][None], wire[epoch], neutral)
                if epoch == 0 and experimental_overlap_local_transport:
                    # The peer future owns only the wire source, receive buffer
                    # and its semaphores. If supplied, the resident S4 callback
                    # runs while A/B and controls are otherwise idle; local
                    # admission follows it and may run with the next-ring work
                    # before wait. All results remain private until agreement.
                    local_inputs, work_value, future = jax.lax.optimization_barrier(
                        ((a, b, local, controls, local_count), work_value, future))
                    if pre_collect_fn is not None:
                        a, b, controls, pre_collect_value = pre_collect_fn(
                            a, b, controls, pre_collect_value)
                        local_inputs = (a, b, local, controls, local_count)
                        local_inputs, pre_collect_value, future = jax.lax.optimization_barrier(
                            (local_inputs, pre_collect_value, future))
                    a, b, controls, _ = pallas_collect(*local_inputs,
                        interpret=interpret, experimental_resident=experimental_resident_collector)
                    if work_fn is not None:
                        work_value = work_fn(work_value)
                    if pre_collect_fn is not None:
                        (a, b, controls), work_value, pre_collect_value, future = jax.lax.optimization_barrier(
                            ((a, b, controls), work_value, pre_collect_value, future))
                    else:
                        (a, b, controls), work_value, future = jax.lax.optimization_barrier(
                            ((a, b, controls), work_value, future))
                elif epoch == 0 and work_fn is not None:
                    # Both barriers are required: the score producer must not
                    # be scheduled before start or after the corresponding
                    # wait, and the future/source must remain live throughout.
                    work_value, future = jax.lax.optimization_barrier((work_value, future))
                    work_value = work_fn(work_value)
                    work_value, future = jax.lax.optimization_barrier((work_value, future))
                received.append(done(future, recv[epoch][None]))
            snapshots = jnp.concatenate((neutral[None], neutral[None],
                                         jnp.stack(received)), axis=0)
            result = collect(a, b, controls, wire, send, recv, neutral, snapshots=snapshots)
            extras = (() if work_fn is None else (work_value,))
            if pre_collect_fn is not None:
                extras += (pre_collect_value,)
            return (*result, *extras)
        return collect(a, b, controls, wire, send, recv, neutral)

    return call
