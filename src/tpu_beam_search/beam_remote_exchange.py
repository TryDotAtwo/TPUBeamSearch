"""Snapshot-based peer exchange with count-bounded, 128-record alignment.

The donor exchanges exactly ``count * sizeof(CandidateMeta)``. TPU remote DMA
uses a static tile shape here, so each peer transfers only tiles intersecting
its live prefix; the last tile can include at most 127 neutral padding records.
Snapshots retain the existing collector ABI and source ordering.
"""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .beam_stream3_capacity import plan_collector_cache, uses_shard_directory


def _bounded_transfer_tiles(count, capacity):
    """Round a uint32 live count to 128-record DMA tiles, bounded by storage."""
    if (type(capacity) is not int or capacity < 128 or capacity > 16384
            or capacity & (capacity - 1) or capacity % 128):
        raise ValueError('capacity must be a power of two in [128,16384]')
    count = jnp.asarray(count)
    if count.shape != () or count.dtype != jnp.uint32:
        raise ValueError('transfer count must be a scalar uint32')
    # Avoid count + 127: it wraps for malformed UINT32_MAX counts.
    full_tiles = lax.shift_right_logical(count, jnp.uint32(7))
    has_tail = ((count & jnp.uint32(127)) != 0).astype(jnp.uint32)
    return jnp.minimum(full_tiles + has_tail, jnp.uint32(capacity // 128))


def _chunk_prefix_tiles(tiles, width):
    """Skip the larger set bits before a power-of-two chunk of ``width``."""
    return (tiles & jnp.uint32(0xffffffff ^ (2 * width - 1))).astype(jnp.int32)


def packed_peer_wave(mesh):
    """Nominate a peer wave from the populated physical coordinate axes.

    On a rectangular mesh each varying axis offers at most two directions.
    This is a concurrency bound for the first plan, not a bandwidth claim.
    Without a coordinate map, use the serial transport. A peer count does
    not identify the topology. Keep explicit measurements overridable.
    """
    from .beam_hardware import chip_grid

    points = chip_grid(mesh.devices.flat) if hasattr(mesh, "devices") else None
    if points is None:
        return 1
    # Count only occupied physical directions. Co-resident logical ranks
    # share the chip's external links. A die axis is not another ICI axis.
    axes = sum(len(set(values)) > 1 for values in zip(*points))
    return max(1, min(mesh.size - 1, 2 * axes))


def _per_peer_handshake(batch, epochs, *, explicit):
    return (explicit or batch > 1) and batch < epochs


def canonical_peer_override(mesh, requested):
    """Group physically identical schedules only. None denotes the mesh default.

    An explicitly serial call with several peers has separate ready/ack
    slots. The implicit serial fallback instead reuses two slots.
    """
    if requested is None:
        return None
    epochs = mesh.size - 1
    if type(requested) is not int or not 1 <= requested <= epochs:
        raise ValueError("s3_peer_batch_size must fit the remote peer count")
    if (requested == packed_peer_wave(mesh) and
            _per_peer_handshake(requested, epochs, explicit=False) ==
            _per_peer_handshake(requested, epochs, explicit=True)):
        return None
    return requested


def make_variable_exchange_call(mesh, *, capacity=128, direct_snapshots=False, packed_source=False,
                                clear_snapshot_tail=True, peer_batch_size=None, interpret=False):
    """Exchange counts and one snapshot per peer-offset epoch.

    The scalar and DMA count arrays must agree. With ``direct_snapshots``,
    remote writes land in the final snapshot and the output omits the two
    staging rows of the legacy layout. The packed source puts each send
    segment at a 128-aligned column from lane one of the local count control
    and stores each incoming snapshot in source-rank order.
    The packed path can post several peers' DMA sends before draining them.
    The initial wave uses the mesh coordinates when available.
    An explicit size can leave a short final wave.
    With ``clear_snapshot_tail=False``, only the received rounded prefix of
    each direct snapshot is defined.
    """
    ranks = mesh.size
    if (type(ranks) is not int or not 2 <= ranks <= 256
            or type(capacity) is not int or capacity < 128
            or capacity > 16384 or capacity & (capacity-1)):
        raise ValueError('exchange requires 2..256 ranks and power-of-two capacity in [128,16384]')
    if packed_source and not direct_snapshots:
        raise ValueError('packed source requires direct snapshots')
    epochs = ranks - 1
    peer_batch = packed_peer_wave(mesh) if packed_source else 1
    if peer_batch_size is not None:
        if not packed_source or type(peer_batch_size) is not int or not 1 <= peer_batch_size <= epochs:
            raise ValueError('peer_batch_size requires packed exchange and must fit the peer count')
        peer_batch = peer_batch_size
    slots = max(2, peer_batch)
    # Ready/ack signals from different waves can arrive out of order. DMA
    # slots are reused only after all waits, and the next sender cannot issue
    # into them until the receiver signals ready for that exact peer offset.
    per_peer_handshake = _per_peer_handshake(peer_batch, epochs, explicit=peer_batch_size is not None)
    handshake_slots = epochs if per_peer_handshake else slots
    waves = (epochs + peer_batch - 1) // peer_batch
    capacity_tiles = capacity // 128
    chunk_widths = tuple(1 << exponent for exponent in
                         range(capacity_tiles.bit_length() - 1, -1, -1))
    payload_semaphore_shape = (slots, len(chunk_widths)) if packed_source else (slots,)

    def exchange_snapshot(epoch, slot, right, send_index, recv_index,
                          send_tiles, recv_tiles, send_start, payload_ref,
                          neutral_ref, payload_out, send_sems, recv_sems, local_sems,
                          *, issue, finish):
        # Every sender and receiver decompose the same peer count. The static
        # chunk sizes descend identically, even when local send/recv differ.
        def send_copy(chunk, width):
            columns = width * 128
            start = _chunk_prefix_tiles(send_tiles, width) * 128
            section = pl.ds(start, columns)
            if packed_source:
                # Peer starts are rounded by the split. Mosaic cannot infer
                # this from the scalar-prefetched offset.
                aligned_start = pl.multiple_of(send_start + start, 128)
                source = payload_ref.at[:, pl.ds(aligned_start, columns)]
                sem_index = (slot, chunk)
            else:
                source = payload_ref.at[epoch, :, section]
                sem_index = slot
            return pltpu.make_async_remote_copy(
                src_ref=source, dst_ref=payload_out.at[send_index, :, section],
                send_sem=send_sems.at[sem_index], recv_sem=recv_sems.at[sem_index],
                device_id=(right,), device_id_type=pl.DeviceIdType.MESH)

        if packed_source and issue:
            # Each live width owns a disjoint interval and semaphore pair.
            # Post every send before waiting for data from the left peer.
            for chunk, width in enumerate(chunk_widths):
                @pl.when((send_tiles & jnp.uint32(width)) != 0)
                def enqueue():
                    send_copy(chunk, width).start()

        if not finish:
            return

        for chunk, width in enumerate(chunk_widths):
            columns = width * 128
            @pl.when((send_tiles & jnp.uint32(width)) != 0)
            def send():
                copy = send_copy(chunk, width)
                if not packed_source:
                    copy.start()
                copy.wait_send()

            @pl.when((recv_tiles & jnp.uint32(width)) != 0)
            def receive():
                section = pl.ds(_chunk_prefix_tiles(recv_tiles, width) * 128, columns)
                # A receive wait only consumes the local destination and its
                # receive semaphore. The matching sender may be another rank
                # from the rank to which this core sends its own chunks.
                source = (payload_ref.at[:, :columns] if packed_source
                          else payload_ref.at[epoch, :, section])
                sem_index = (slot, chunk) if packed_source else slot
                copy = pltpu.make_async_remote_copy(
                    src_ref=source,
                    dst_ref=payload_out.at[recv_index, :, section],
                    send_sem=send_sems.at[sem_index], recv_sem=recv_sems.at[sem_index],
                    device_id=(right,), device_id_type=pl.DeviceIdType.MESH)
                copy.wait_recv()

        if clear_snapshot_tail:
            # These aligned chunks never intersect a remote write.
            tail_tiles = jnp.uint32(capacity_tiles) - recv_tiles
            for width in chunk_widths:
                @pl.when((tail_tiles & jnp.uint32(width)) != 0)
                def clear():
                    first = capacity_tiles - _chunk_prefix_tiles(tail_tiles, width) - width
                    section = pl.ds(first * 128, width * 128)
                    copy = pltpu.make_async_copy(
                        src_ref=neutral_ref.at[:, section],
                        dst_ref=payload_out.at[recv_index, :, section], sem=local_sems.at[slot])
                    copy.start()
                    copy.wait()

    def kernel(count_control_ref, payload_ref, count_ref, neutral_ref,
               payload_out, count_out, local_sems, count_local_sems,
               count_send_sems, count_recv_sems,
               payload_send_sems, payload_recv_sems, ready_sems, ack_sems,
               count_vmem):
        first_epoch = pl.program_id(0) * peer_batch
        my_id = lax.axis_index('core')

        def for_each_peer(phase):
            def visit(i, _):
                epoch = first_epoch + i
                slot = i if peer_batch > 1 else lax.rem(epoch, jnp.int32(slots))
                offset = epoch + 1
                right = lax.rem(my_id + offset, jnp.int32(ranks))
                left = lax.rem(my_id - offset + ranks, jnp.int32(ranks))
                if packed_source:
                    # Each snapshot is indexed by source rank, skipping self.
                    send_index = my_id - (my_id > right).astype(jnp.int32)
                    recv_index = left - (left > my_id).astype(jnp.int32)
                else:
                    send_index = recv_index = epoch
                phase(epoch, slot, right, left, send_index, recv_index)

            if peer_batch == 1:
                visit(jnp.int32(0), None)
            else:
                live_peers = peer_batch
                if epochs % peer_batch:
                    live_peers = jnp.minimum(peer_batch, epochs - first_epoch)
                lax.fori_loop(0, live_peers, visit, None)

        def signal_ready(epoch, slot, right, left, send_index, recv_index):
            control_slot = epoch if per_peer_handshake else slot
            pl.semaphore_signal(ready_sems.at[control_slot], inc=1, device_id=(left,),
                                device_id_type=pl.DeviceIdType.MESH)

        def count_copy(epoch, slot, right, index):
            return pltpu.make_async_remote_copy(
                src_ref=count_ref.at[epoch], dst_ref=count_out.at[index],
                send_sem=count_send_sems.at[slot], recv_sem=count_recv_sems.at[slot],
                device_id=(right,), device_id_type=pl.DeviceIdType.MESH)

        def send_count(epoch, slot, right, left, send_index, recv_index):
            control_slot = epoch if per_peer_handshake else slot
            pl.semaphore_wait(ready_sems.at[control_slot], 1)
            count_copy(epoch, slot, right, send_index).start()

        def receive_count(epoch, slot, right, left, send_index, recv_index):
            count_copy(epoch, slot, right, send_index).wait_send()
            count_copy(epoch, slot, right, recv_index).wait_recv()
            pltpu.async_copy(count_out.at[recv_index], count_vmem.at[slot],
                             count_local_sems.at[slot]).wait()

        def payload(epoch, slot, right, left, send_index, recv_index, *, issue, finish):
            send_tiles = _bounded_transfer_tiles(count_control_ref[epoch, 0], capacity)
            # Outbound spans depend only on the local directory. An issue-only
            # pass runs before the count DMAs have filled count_vmem.
            recv_tiles = (_bounded_transfer_tiles(count_vmem[slot, 0], capacity)
                          if finish else jnp.uint32(0))
            if direct_snapshots:
                send_start = count_control_ref[epoch, 1].astype(jnp.int32) if packed_source else 0
                exchange_snapshot(epoch, slot, right, send_index, recv_index,
                                  send_tiles, recv_tiles, send_start, payload_ref,
                                  neutral_ref, payload_out, payload_send_sems,
                                  payload_recv_sems, local_sems, issue=issue, finish=finish)
            else:
                stage_snapshot(epoch, slot, right, send_tiles, recv_tiles, payload_ref,
                               neutral_ref, payload_out, payload_send_sems,
                               payload_recv_sems, local_sems)

        def signal_ack(epoch, slot, right, left, send_index, recv_index):
            control_slot = epoch if per_peer_handshake else slot
            pl.semaphore_signal(ack_sems.at[control_slot], inc=1, device_id=(left,),
                                device_id_type=pl.DeviceIdType.MESH)

        def wait_ack(epoch, slot, right, left, send_index, recv_index):
            control_slot = epoch if per_peer_handshake else slot
            pl.semaphore_wait(ack_sems.at[control_slot], 1)

        for_each_peer(signal_ready)
        for_each_peer(send_count)
        if peer_batch > 1:
            # Ready covers both buffers. Each offset owns a disjoint snapshot,
            # and counts and payloads have separate semaphore banks. Let the
            # data travel while the incoming count tiles are read locally.
            for_each_peer(lambda *peer: payload(*peer, issue=True, finish=False))
        for_each_peer(receive_count)
        if peer_batch > 1:
            for_each_peer(lambda *peer: payload(*peer, issue=False, finish=True))
        else:
            for_each_peer(lambda *peer: payload(*peer, issue=True, finish=True))
        for_each_peer(signal_ack)
        for_each_peer(wait_ack)

    def stage_snapshot(epoch, slot, right, send_tiles, recv_tiles, payload_ref,
                       neutral_ref, payload_out, send_sems, recv_sems, local_sems):
        initialize = pltpu.make_async_copy(
            src_ref=neutral_ref, dst_ref=payload_out.at[2 + epoch], sem=local_sems.at[slot])
        initialize.start()
        initialize.wait()

        def transfer_tile(tile, _):
            columns = pl.ds(tile * jnp.int32(128), 128)
            payload_copy = pltpu.make_async_remote_copy(
                src_ref=payload_ref.at[epoch, :, columns],
                dst_ref=payload_out.at[slot, :, columns],
                send_sem=send_sems.at[slot],
                recv_sem=recv_sems.at[slot], device_id=(right,),
                device_id_type=pl.DeviceIdType.MESH)

            @pl.when(tile < send_tiles.astype(jnp.int32))
            def _send_tile():
                payload_copy.start()
                payload_copy.wait_send()

            @pl.when(tile < recv_tiles.astype(jnp.int32))
            def _receive_tile():
                payload_copy.wait_recv()
                consume = pltpu.make_async_copy(
                    src_ref=payload_out.at[slot, :, columns],
                    dst_ref=payload_out.at[2 + epoch, :, columns],
                    sem=local_sems.at[slot])
                consume.start()
                consume.wait()
            return ()

        lax.fori_loop(jnp.int32(0), jnp.maximum(send_tiles, recv_tiles).astype(jnp.int32),
                      transfer_tile, ())

    count_shape = (epochs, 128)
    output_payload_shape = (epochs if direct_snapshots else epochs + 2, 8, capacity)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 3,
        out_specs=(pl.BlockSpec(memory_space=pl.ANY),
                   pl.BlockSpec(memory_space=pl.ANY)),
        scratch_shapes=(
            pltpu.SemaphoreType.DMA((slots,)),
            pltpu.SemaphoreType.DMA((slots,)),
            pltpu.SemaphoreType.DMA((slots,)),
            pltpu.SemaphoreType.DMA((slots,)),
            pltpu.SemaphoreType.DMA(payload_semaphore_shape),
            pltpu.SemaphoreType.DMA(payload_semaphore_shape),
            pltpu.SemaphoreType.REGULAR((handshake_slots,)),
            pltpu.SemaphoreType.REGULAR((handshake_slots,)),
            pltpu.VMEM((slots, 128), jnp.uint32),
        ),
        grid=(waves,),
    )
    call = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct(output_payload_shape, jnp.uint32),
                   jax.ShapeDtypeStruct(count_shape, jnp.uint32)),
        grid_spec=grid_spec,
        interpret=interpret,
        name='beam_stream3_variable_count_exchange',
    )
    return call


def make_exchange_collect_call(mesh,*,capacity=128):
    """Connect real snapshot RDMA to one aggregate remote collector admission.

    Local-owner collection remains a separate invocation. Every rank still
    executes all exchange epochs even if its collector already has fatal set.
    This functional composition needs physical validation and coordinated-stop
    integration; it does not promise aliases or concurrent S4 publication.
    """
    from .beam_receive_batch import pallas_collect_received
    exchange = make_variable_exchange_call(mesh,capacity=capacity)
    def rank_kernel(out):
        rank = lax.axis_index('core').astype(jnp.uint32)
        out[...] = (jnp.arange(128,dtype=jnp.int32)[None] == 0).astype(jnp.uint32)*rank
    rank_call = pl.pallas_call(rank_kernel,
        out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
        out_specs=pl.BlockSpec((1,128)),grid=(),name='beam_receive_rank_control')
    def local_program(a,b,controls,wire,counts,neutral):
        snapshots,received_counts = exchange(counts,wire,counts,neutral)
        return pallas_collect_received(a,b,snapshots,controls,received_counts,rank_call())
    return local_program


def _make_received_segments_call(mesh,*,capacity,packed_source=False,s3_peer_batch_size=None):
    """Receive peer snapshots in ascending source-rank order."""
    ranks = mesh.size
    exchange = make_variable_exchange_call(mesh,capacity=capacity,direct_snapshots=True,
                                           packed_source=packed_source,
                                           clear_snapshot_tail=not packed_source,
                                           peer_batch_size=s3_peer_batch_size)
    payload_shape = ((8,capacity + 128 * (ranks - 1)) if packed_source
                     else (ranks-1,8,capacity))

    def rank_kernel(out):
        rank = lax.axis_index('core').astype(jnp.uint32)
        out[...] = (jnp.arange(128,dtype=jnp.int32)[None] == 0).astype(jnp.uint32)*rank
    rank_call = pl.pallas_call(rank_kernel,
        out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
        out_specs=pl.BlockSpec((1,128)),grid=(),name='beam_receive_rank_control')

    def received_segments(wire,counts,neutral,send_controls=None):
        if (wire.shape != payload_shape
                or counts.shape != (ranks-1,128)
                or neutral.shape != (8,capacity)
                or (packed_source and (send_controls is None or send_controls.shape != counts.shape))):
            raise ValueError('peer wire and neutral must match candidate capacity')
        snapshots,received_counts = exchange(send_controls if packed_source else counts,
                                             wire,counts,neutral)
        if packed_source:
            return snapshots,received_counts
        receiver = rank_call()[0,0].astype(jnp.int32)
        epoch = jnp.arange(ranks-1,dtype=jnp.int32)
        remote_senders = jnp.mod(receiver-epoch-1,jnp.int32(ranks))
        source_order = jnp.argsort(remote_senders,stable=True)
        segments = jnp.take(snapshots,source_order,axis=0)
        segment_counts = jnp.take(received_counts,source_order,axis=0)
        return segments,segment_counts
    return received_segments


def make_exchange_collect_segments_call(mesh,*,capacity=128,receive_capacity=None):
    """Collect every received peer segment in one remote-group admission."""
    from .beam_collector import pallas_collect_segments
    receive = _make_received_segments_call(mesh,capacity=capacity)
    if receive_capacity is None:
        receive_capacity = 2 * capacity
    if (type(receive_capacity) is not int
            or not 0 <= receive_capacity <= 0xffffffff):
        raise ValueError('receive_capacity must fit uint32')

    def local_program(a,b,controls,wire,counts,neutral):
        segments,segment_counts = receive(wire,counts,neutral)
        return pallas_collect_segments(
            a,b,segments,segment_counts,controls,
            max_total_count=receive_capacity,interpret=False)
    return local_program


def _collector_admission_lanes(controls, amounts, capacity):
    """The collector preflight formula across shards, one lane per field."""
    clean_a, clean_b, dirty_a, dirty_b, busy_a, busy_b, write, fatal = controls.T
    used_a, used_b = clean_a + dirty_a, clean_b + dirty_b
    fits_a = (busy_a == 0) & (used_a <= capacity) & (amounts <= capacity - used_a)
    fits_b = (busy_b == 0) & (used_b <= capacity) & (amounts <= capacity - used_b)
    active = amounts != 0
    choose_a = fits_a & ((write == 0) | ~fits_b)
    failed = jnp.any((fatal != 0) | (active & ~fits_a & ~fits_b))
    plan = jnp.stack((~choose_a, jnp.where(choose_a, used_a, used_b), amounts, active), axis=1)
    return jnp.where((active & ~failed)[:, None], plan, jnp.uint32(0)), failed


def _advance_collector_lanes(controls, plan, failed):
    sibling, _, amount, enabled = plan.T
    live = (enabled != 0) & ~failed
    dirty_a = controls[:, 2] + jnp.where(live & (sibling == 0), amount, jnp.uint32(0))
    dirty_b = controls[:, 3] + jnp.where(live & (sibling != 0), amount, jnp.uint32(0))
    write = jnp.where(live, sibling, controls[:, 6])
    fatal = jnp.broadcast_to(failed.astype(jnp.uint32), write.shape)
    return jnp.stack((controls[:, 0], controls[:, 1], dirty_a, dirty_b,
                      controls[:, 4], controls[:, 5], write, fatal), axis=1)


def _collect_packed_stream3_groups_lanes(
        a, b, controls, local, local_count, segments, peer_counts, agree_failure, *,
        receive_capacity, s4_claim, source_active, interpret, cache_plan=None):
    """Plan the ordinary packed-directory path without copying intermediate control tiles."""
    from .beam_collector import _ReceivePlan, _apply_collector_round, _stream3_shard_spans

    shards, _, capacity = a.shape
    amounts, offsets, directory_error = _stream3_shard_spans(
        local, local_count, segments, peer_counts, shard_count=shards,
        receive_capacity=receive_capacity, interpret=interpret)
    original = controls[:, :, 0]
    local_plan, local_failed = _collector_admission_lanes(original, amounts[0], capacity)
    after_local = _advance_collector_lanes(original, local_plan, local_failed)
    if s4_claim is not None:
        # The ordinary readiness callback reads and writes only lane 0.
        claimed, claims = s4_claim(after_local[:, :, None], source_active, capacity=capacity)
        after_local = claimed[:, :, 0]

    peer_amounts = amounts[1:]
    peer_plan, peer_failed = _collector_admission_lanes(
        after_local, jnp.sum(peer_amounts, axis=0, dtype=jnp.uint32), capacity)
    receive_failed = peer_failed | (directory_error[0, 0] != 0)
    failed = local_failed | receive_failed
    common_error = agree_failure(directory_error.at[0, 0].set(failed.astype(jnp.uint32)))
    admitted = common_error[0, 0] == 0
    # Commit the same lane-zero plans after one vote. Only the per-source
    # scatter needs full Pallas control tiles at its kernel boundary.
    received = _ReceivePlan(segments, peer_amounts, offsets[1:], peer_plan[:, :, None], directory_error)
    a, b = _apply_collector_round(a, b, local, local_plan[:, :, None], offsets[0],
                                  received, admitted=admitted, interpret=interpret, cache_plan=cache_plan)
    after_peer = _advance_collector_lanes(after_local, peer_plan, receive_failed)
    rejected = original.at[:, 7].set(jnp.uint32(1))
    next_controls = controls.at[:, :, 0].set(jnp.where(admitted, after_peer, rejected))
    result = a, b, next_controls, common_error
    if s4_claim is not None:
        return (*result, jnp.where(admitted, claims, jnp.uint32(0)))
    return result


def _collect_stream3_groups(a,b,controls,local,local_count,segments,peer_counts,
                            agree_failure,*,receive_capacity,shard_directory=False,
                            s4_claim=None,source_active=None,interpret=False,
                            compact_control_plan=False, cache_plan=None):
    """Plan local and incoming writes, agree on errors, then commit both."""
    if compact_control_plan and shard_directory:
        return _collect_packed_stream3_groups_lanes(
            a, b, controls, local, local_count, segments, peer_counts, agree_failure,
            receive_capacity=receive_capacity, s4_claim=s4_claim, source_active=source_active,
            interpret=interpret, cache_plan=cache_plan)
    from .beam_collector import (
        _ReceivePlan,
        _apply_collector_round,
        _plan_received_segments,
        _stream3_shard_spans,
        pallas_advance_collector_controls,
        pallas_collector_hash_partition,
        pallas_collector_preflight,
    )
    if shard_directory:
        amounts, source_offsets, directory_error = _stream3_shard_spans(
            local,local_count,segments,peer_counts,shard_count=a.shape[0],
            receive_capacity=receive_capacity,interpret=interpret)
        grouped, offsets = local, source_offsets[0]
        counts = jnp.pad(amounts[:1], ((0, 0), (0, 128 - a.shape[0])))
    else:
        grouped,counts,offsets = pallas_collector_hash_partition(
            local,local_count,shard_count=a.shape[0],interpret=interpret)
    local_plan,local_error = pallas_collector_preflight(
        controls,counts,capacity=a.shape[2],interpret=interpret)
    local_controls = pallas_advance_collector_controls(
        controls,local_plan,local_error,interpret=interpret)
    if s4_claim is not None:
        local_controls,claims = s4_claim(local_controls,source_active,capacity=a.shape[2])
    if shard_directory:
        peer_amounts = amounts[1:]
        total_peer = jnp.sum(peer_amounts, axis=0, dtype=jnp.uint32)[None]
        total_peer = jnp.pad(total_peer, ((0, 0), (0, 128 - a.shape[0])))
        peer_plan, peer_error = pallas_collector_preflight(
            local_controls,total_peer,capacity=a.shape[2],interpret=interpret)
        received = _ReceivePlan(segments, peer_amounts, source_offsets[1:],
                                peer_plan, jnp.maximum(peer_error, directory_error))
    else:
        received = _plan_received_segments(
            segments,peer_counts,local_controls,capacity=a.shape[2],
            max_total_count=receive_capacity,interpret=interpret)
    common_error = agree_failure(jnp.maximum(local_error,received.error))
    admitted = common_error[0, 0] == 0
    a, b = _apply_collector_round(
        a,b,grouped,local_plan,offsets,received,admitted=admitted,interpret=interpret,
        cache_plan=cache_plan)
    next_controls = pallas_advance_collector_controls(
        local_controls,received.group,received.error,interpret=interpret)
    failed_controls = controls.at[:, 7, 0].set(jnp.uint32(1))
    result = a, b, jnp.where(admitted, next_controls, failed_controls), common_error
    if s4_claim is not None:
        return (*result, jnp.where(admitted,claims,jnp.uint32(0)))
    return result


def make_stream3_collect_call(mesh, *, capacity=128, receive_capacity=None,
                              ordinal_key_bounds=None, s4_claim=None, interpret=False,
                              compact_control_plan=False,s3_peer_batch_size=None):
    """S3 split and exchange, then plan and agree before any bank writes.

    Metadata must already carry the correct parent/source/move for its payload.
    Capacity is one power-of-two S2/S3 source segment. Local-owner candidates
    are planned first, optionally followed by the prospective S4 ownership
    change. All incoming peers are planned together against those controls.
    Commits write the two plans in order. A common error retains A/B and
    dirty controls, sets sticky fatal everywhere, and skips new S4 work.
    A claim callback adds the accepted claim vector to the return values.
    A single-rank path has no remote peers and supports local interpretation;
    multi-rank interpretation is rejected rather than simulating the network.
    """
    from .beam_external_sort import pack_stream3_shard_directory, pallas_external_stream3
    from .beam_collector import pallas_collect
    ranks = mesh.size
    if (type(capacity) is not int or capacity < 128 or capacity > 16384
            or capacity & (capacity - 1)):
        raise ValueError('candidate capacity must be a power of two in [128,16384]')
    if (receive_capacity is not None
            and (type(receive_capacity) is not int
                 or not 0 <= receive_capacity <= 0xffffffff)):
        raise ValueError('receive_capacity must fit uint32')
    if type(ranks) is not int or ranks < 1:
        raise ValueError('mesh size must be a positive integer')
    if s3_peer_batch_size is not None and ranks == 1:
        raise ValueError('s3_peer_batch_size requires at least two ranks')

    def explicit_ordinals(payload, valid_mask):
        if payload is not None:
            return payload
        if valid_mask is None:
            raise ValueError('implicit candidate ordinals require a live mask')
        return jnp.arange(capacity, dtype=jnp.uint32)[None]

    def has_source_ring(count, valid_mask):
        if valid_mask is None:
            return count[0] != 0
        lanes = jnp.arange(capacity,dtype=jnp.uint32)
        return jnp.any((lanes < count[0]) & (valid_mask[0] != 0))

    if mesh.size == 1:
        def local_only(a,b,controls,words,payload,count,threshold,neutral,
                       valid_mask=None):
            if words.shape != (8,capacity) or neutral.shape != (8,capacity):
                raise ValueError('S3 words and neutral must match candidate capacity')
            local,_,local_count,_,_ = pallas_external_stream3(
                words,explicit_ordinals(payload,valid_mask),count,threshold,local_rank=0,world_size=1,
                valid_mask=valid_mask,interpret=interpret)
            a,b,controls,error = pallas_collect(a,b,local,controls,local_count,interpret=interpret)
            if s4_claim is None:
                return a,b,controls,error
            controls,claims = s4_claim(controls,has_source_ring(count,valid_mask),capacity=a.shape[2])
            return a,b,controls,error,claims
        return local_only
    if interpret:
        raise ValueError('multi-rank transport requires physical execution; no implicit network simulation')
    receive = _make_received_segments_call(mesh,capacity=capacity,packed_source=True,
                                           s3_peer_batch_size=s3_peer_batch_size)
    if receive_capacity is None:
        receive_capacity = 2 * capacity
    from .beam_hardware import tensorcore_info
    from .beam_s5_request import make_s5_request_call
    # Query the concrete mesh once at construction. A shape-only caller
    # may supply only a rank count and use the minimum storage schedule.
    hardware = tensorcore_info(mesh) if isinstance(mesh, jax.sharding.Mesh) else None
    agree_failure = make_s5_request_call(mesh, interpret=False)

    def local_program(a,b,controls,words,payload,count,threshold,neutral,
                      valid_mask=None):
        if words.shape != (8,capacity) or neutral.shape != (8,capacity):
            raise ValueError('S3 words and neutral must match candidate capacity')
        shards = a.shape[0]
        cache_plan = plan_collector_cache(shards, ranks, hardware)
        if not cache_plan.fits(hardware):
            raise ValueError(
                f"S3 scatter requires at least {cache_plan.vmem_bytes} VMEM bytes "
                f"and {cache_plan.smem_bytes} SMEM bytes per TensorCore")
        shard_directory = uses_shard_directory(shards, ranks)
        if shard_directory:
            wire,local_count,wire_counts,send_controls = pack_stream3_shard_directory(
                words,payload,count,threshold,local_rank=None,world_size=ranks,
                valid_mask=valid_mask,shard_count=shards,ordinal_key_bounds=ordinal_key_bounds)
            local = wire
        else:
            local,wire,local_count,wire_counts,send_controls = pallas_external_stream3(
                words,explicit_ordinals(payload,valid_mask),count,threshold,local_rank=None,world_size=ranks,
                valid_mask=valid_mask,packed_peer_payload=True,pack_local_with_peers=True)
        segments,peer_counts = receive(wire,wire_counts,neutral,send_controls)
        return _collect_stream3_groups(
            a,b,controls,local,local_count,segments,peer_counts,agree_failure,
            receive_capacity=receive_capacity,shard_directory=shard_directory,s4_claim=s4_claim,
            source_active=has_source_ring(count,valid_mask) if s4_claim is not None else None,
            compact_control_plan=compact_control_plan, cache_plan=cache_plan)
    return local_program
