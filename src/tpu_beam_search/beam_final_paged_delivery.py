"""Exact birth-first final delivery into a single owned Cube555 frontier."""
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

from .beam_final_chunk import IndexedFinalPayload
from .beam_final_delivery_exchange import make_delivery_chunk_call
from .beam_final_epoch_schedule import make_final_epoch_schedule
from .beam_final_exchange import MAX_VARIABLE_CHUNK, make_final_chunk_exchange
from .beam_final_group import _group_final_positions, scatter_final_payload
from .beam_final_paged_arena import (
    PACKED_BYTES,
    PagedFrontier,
    _bytes_to_words,
    _materialize_slot_blocks,
    _words_to_bytes,
    append_paged_balance,
    materialize_paged_locals,
    materialize_paged_rows,
    prepare_paged_local_schedule,
)
from .beam_final_receive import partition_final_requests, pallas_compact_final_received
from .beam_final_response_chunk import make_final_response_chunk_call
from .beam_final_response_routing import pallas_prepare_final_response_exchange
from .beam_final_transport import pallas_wire_to_planes
from .beam_history import (
    COMPACT_HISTORY_VALID, compact_paged_history_enabled, pack_final_history_word,
    unpack_final_history_word,
)


_UNWRITTEN = jnp.uint32(0xffffffff)

# Deferred balance retains the packed state and its logical destination.
# Provenance has already passed the live checks and goes straight to history.
PENDING_ROW_BYTES = PACKED_BYTES + 4
RESPONSE_WIRE_BYTES = 128


def deferred_response_rows(capacity, ranks, chunk, *, spare_bytes=None):
    """Cover at most one aggregate incoming wave, within the plan's spare bytes.

    A rank cannot send itself a balance row. A deficit larger than this
    optional span uses early retirement and the same ICI epochs. One extra
    span keeps a full update at any valid cursor from shifting backwards.
    """
    limit = min(capacity, (ranks - 1) * chunk)
    if spare_bytes is not None:
        limit = min(limit, max(0, spare_bytes) // (2 * PENDING_ROW_BYTES))
    return limit // 128 * 128



class PagedFinalPlan(NamedTuple):
    schedule: object
    history: jax.Array
    local_count: jax.Array
    outgoing: jax.Array
    error: jax.Array


def _flag(bad):
    return jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(bad)


def _prefix_indices(start, count, width, limit):
    lanes = jnp.arange(width, dtype=jnp.int32)
    return jnp.where(lanes < count, start + lanes, limit), lanes < count


def _history_words(requests, rank):
    move = requests[3] >> jnp.uint32(16)
    route = (rank.astype(jnp.uint32) << jnp.uint32(16)) | (requests[4] << jnp.uint32(8)) | move
    return jnp.stack((requests[0], requests[1], route))


def _use_direct_response(ranks, capacity, chunk, include_balance_intervals, move_plan):
    """Match the packed response wire and variable-tile exchange contracts."""
    return (1 < ranks <= 128 and PACKED_BYTES == 96 and capacity > 0
            and 128 <= chunk <= MAX_VARIABLE_CHUNK and not (chunk & (chunk - 1))
            and include_balance_intervals and move_plan is not None)


def _retirement_block_rows(arena, capacity, move_count, move_plan, chunk):
    """Choose a bounded batch of full 128-row pages, independent of peer routing."""
    if (move_plan is None or arena.shape[1:] != (24, 128)
            or move_count != move_plan.operations.shape[0] or move_plan.operations.shape[1] > 128
            or capacity != arena.shape[0] * 128 or capacity * move_count > 1 << 31
            or chunk < 128 or chunk % 128):
        return 0
    return min(capacity, chunk)


def _response_slots(outgoing, remote, bad, ranks):
    """Convert stable grouped positions into source ordinals within each peer."""
    n = outgoing.shape[1]
    lane = jnp.arange(n, dtype=jnp.int32)
    route = outgoing[3]
    peer = route & jnp.uint32(65535)
    live = lane < remote
    bad |= ((remote < 0) | (remote > n)
            | jnp.any(live & ((peer >= ranks) | (route >> jnp.uint32(24) != 0))))
    valid = (live & ~bad)[None, :].astype(jnp.uint32)
    positions, bases, counts, invalid = _group_final_positions(
        outgoing, peer[None, :], valid, ranks)
    peer = jnp.where(valid[0] != 0, peer, 0).astype(jnp.int32)
    ordinal = jnp.where(valid[0] != 0, positions - bases[peer], 0).astype(jnp.int32)
    return peer, ordinal, live, counts.astype(jnp.int32), bad | (invalid != 0)


def _response_chunk(words, peer, ordinal, live, counts, subepoch, bad, chunk):
    """Scatter directly into the current [peer,32,chunk] transfer slots."""
    ranks = counts.shape[0]
    first = subepoch * chunk
    lengths = jnp.where(bad, 0, jnp.clip(counts - first, 0, chunk))
    keep = live & ~bad & (ordinal >= first) & (ordinal < first + chunk)
    slot = peer * chunk + ordinal - first
    packed = scatter_final_payload(words, slot, keep[None, :])
    payload = packed[:, :ranks * chunk].reshape(32, ranks, chunk).transpose(1, 0, 2)
    controls = jnp.zeros((ranks, 2, 128), jnp.uint32)
    controls = controls.at[:, 0, 0].set(lengths.astype(jnp.uint32))
    controls = controls.at[:, 1, 0].set(bad.astype(jnp.uint32))
    return payload, controls


def make_paged_final_delivery(mesh, *, capacity, final_chunk_width, move_count,
                               include_balance_intervals=False, interpret=False, packed_move_plan=None,
                               deferred_rows=None):
    """Return immutable preflight and donated materialization mesh calls.

    The first pass validates all requests and records metadata for local births.
    With balance intervals, the second pass reads only surplus tails from
    still-immutable parent arenas. Small deficits stage their received rows
    until all DMA acknowledgements arrive and retire their pages in parallel
    with surplus ranks. Larger deficits retire early and append on receipt.
    """
    if deferred_rows is not None and (type(deferred_rows) is not int
            or deferred_rows < 0 or deferred_rows % 128):
        raise ValueError('deferred_rows must contain whole response tiles')
    if packed_move_plan is not None and any(leaf.shape[0] != move_count for leaf in packed_move_plan):
        raise ValueError('packed move plan must have one row per generator')
    ranks = mesh.size
    compact = compact_paged_history_enabled(ranks, move_count, capacity)
    # Freeze the switch at session creation. Both executables derive the
    # descriptor format from the very same storage and static move table.
    retire = os.environ.get('TPUBS_EXPERIMENTAL_R8_RETIRE')
    # Both readers require a validated block layout. Only the TPU path and
    # its interpreter can apply moves directly to the original vector lines.
    line_moves = (os.environ.get('TPUBS_EXPERIMENTAL_LINE_MOVES', '1') == '1'
                  and (bool(interpret) or mesh.devices.flat[0].platform == 'tpu'))

    def block_rows(arena):
        if retire is not None and retire != '1':
            return 0
        rows = _retirement_block_rows(arena, capacity, move_count, packed_move_plan,
                                      final_chunk_width)
        # The block path amortizes per-page staging only when a block can
        # cover more than one page. Unsupported slot encodings always return
        # zero, even under a manual request. Keep one decision for both JITs.
        if rows and retire is None and rows <= capacity // arena.shape[0]:
            return 0
        return rows
    ranked = P('core')
    frontier_specs = PagedFrontier(ranked, ranked, ranked)
    prepared_specs = (IndexedFinalPayload(ranked, ranked), ranked, None, ranked, ranked)
    if include_balance_intervals:
        prepared_specs += (ranked,)

    def rank_id():
        return jnp.int32(0) if ranks == 1 else lax.axis_index('core')

    def agree(value):
        return value if ranks == 1 else lax.pmax(value.astype(jnp.int32), 'core').astype(value.dtype)

    def history_written(last_plane):
        if compact:
            return (last_plane & jnp.uint32(COMPACT_HISTORY_VALID)) != 0
        return last_plane != _UNWRITTEN

    def write_history(history, indices, low, high, route):
        # Local links are packed at their final target. Balance responses
        # carry a source-packed word checked against wide provenance.
        if compact:
            words = pack_final_history_word(low, route, world_size=ranks)
            return history.at[0, indices].set(words, mode='drop')
        return history.at[:, indices].set(jnp.stack((low, high, route)), mode='drop')

    def delivery_calls(prepared):
        request_capacity = prepared[0].shape[1]
        chunk = min(request_capacity, final_chunk_width)
        schedule = make_final_epoch_schedule(mesh, request_capacity=request_capacity,
            history_capacity=128, chunk_width=chunk, interpret=interpret)
        request_call = make_delivery_chunk_call(mesh, chunk_width=chunk,
            history_from_requests=True, interpret=interpret,
            # receive() immediately count-masks these private snapshots. Keep
            # the one-tile ABI and unsupported live-span widths unchanged.
            _variable_request_tiles=128 < chunk <= MAX_VARIABLE_CHUNK)
        return chunk, schedule, request_call

    def receive(request_call, prepared, request_intervals, epoch, bad,
                target_counts, old_counts, rank):
        requests, _, _, history_intervals, _ = prepared[:5]
        snapshots, counts, _, _, error = request_call(
            requests, request_intervals, None, history_intervals, _flag(bad),
            jnp.asarray([epoch], jnp.uint32))
        rows, local, remote, invalid = partition_final_requests(
            snapshots, counts, error, target_counts, rank=rank, parent_capacity=capacity,
            move_count=move_count, include_source=True, interpret=interpret)
        live = jnp.arange(rows.shape[1]) < local + remote
        # partition_final_requests validated high bits, capacity, move and
        # destination. rows[4] is the owner appended from the peer axis.
        invalid |= jnp.any(live & ((rows[1] != 0) | (rows[0] >= old_counts[rank])))
        return rows, local, remote, invalid

    def stage(frontier, prepared, tile, old_counts):
        frontier = jax.tree.map(lambda value: value[0], frontier)
        prepared = jax.tree.map(lambda value: value[0], prepared)
        rank = rank_id()
        counts = tile[0, :ranks]
        quota = counts[rank].astype(jnp.int32)
        _, epoch_schedule, request_call = delivery_calls(prepared)
        request_intervals = prepared[1]
        n, error = epoch_schedule(request_intervals, prepared[3], prepared[4])

        def collect(epoch, carry):
            records, count, outgoing, bad = carry
            rows, local, remote, invalid = receive(
                request_call, prepared, request_intervals, epoch, bad, counts, old_counts, rank)
            invalid |= local > quota - count
            bad |= invalid
            local = jnp.where(bad, 0, local)
            remote = jnp.where(bad, 0, remote)
            indices, _ = _prefix_indices(count, local, rows.shape[1], capacity)
            values = jnp.stack((rows[0], rows[2], _history_words(rows, rank)[2]))
            records = records.at[:, indices].set(values, mode='drop')
            return records, count + local, outgoing + remote, bad

        records, count, outgoing, bad = lax.fori_loop(
            0, n[0].astype(jnp.int32), collect,
            (jnp.zeros((3, capacity), jnp.uint32), jnp.int32(0), jnp.int32(0),
             (error[0, 0] != 0) | (quota > capacity)))
        moves = records[2] & jnp.uint32(255)
        parents, targets = records[:2]
        plan = prepare_paged_local_schedule(frontier, old_counts[rank], parents, moves, targets,
            count, quota, move_count=move_count, absolute_slots=bool(block_rows(frontier.arena)))
        indices = jnp.where(jnp.arange(capacity) < count, targets, jnp.uint32(capacity))
        history = (jnp.zeros((1, capacity), jnp.uint32) if compact
                   else jnp.full((3, capacity), _UNWRITTEN, jnp.uint32))
        history = write_history(history, indices, parents, jnp.zeros_like(parents), records[2])
        bad |= (plan.error | ((outgoing != 0) & (count < quota))
                | (jnp.sum(history_written(history[-1]), dtype=jnp.int32) != count))
        totals = jnp.stack((quota - count, outgoing))
        if include_balance_intervals:
            balance = prepared[5]
            starts, full_counts = request_intervals[:2, :ranks]
            tail_starts, tail_counts = balance[:2, :ranks]
            bad |= ((balance[2, 0] != 0) | jnp.any(tail_counts > full_counts)
                    | jnp.any((tail_starts < starts)
                              | (tail_starts - starts != full_counts - tail_counts)))
            totals = jnp.concatenate((totals, tail_counts.astype(jnp.int32)))
        if ranks > 1:
            totals = lax.psum(totals, 'core')
        bad |= totals[0] != totals[1]
        if include_balance_intervals:
            # Compare the advertised tail count at this birth with the actual
            # outgoing rows found while validating the complete request stream.
            bad |= totals[2 + rank] != outgoing
        value = PagedFinalPlan(plan, history, count, outgoing, agree(bad))
        return jax.tree.map(lambda leaf: leaf[None, ...], value)

    stage_call = jax.jit(jax.shard_map(stage, mesh=mesh,
        in_specs=(frontier_specs, prepared_specs, P(), P()), out_specs=ranked, check_vma=False))

    def materialize(frontier, plan, prepared, tile, old_counts, generators, move_plan=None):
        frontier = jax.tree.map(lambda value: value[0], frontier)
        plan = jax.tree.map(lambda value: value[0], plan)
        prepared = jax.tree.map(lambda value: value[0], prepared)
        rank = rank_id()
        counts = tile[0, :ranks]
        quota = counts[rank].astype(jnp.int32)
        deficit = plan.local_count < quota
        chunk, epoch_schedule, request_call = delivery_calls(prepared)
        direct = _use_direct_response(ranks, capacity, chunk, include_balance_intervals, move_plan)
        if direct:
            exchange = make_final_chunk_exchange(mesh, planes=32, chunk_width=chunk,
                                                 variable_tiles=True, interpret=interpret)
        else:
            respond = make_final_response_chunk_call(mesh, wire_width=RESPONSE_WIRE_BYTES,
                chunk_width=chunk, variable_tiles=chunk <= MAX_VARIABLE_CHUNK, interpret=interpret)
        common_outgoing = agree(plan.outgoing != 0)
        request_intervals = prepared[5] if include_balance_intervals else prepared[1]
        n, error = epoch_schedule(request_intervals, prepared[3], prepared[4])
        bad = plan.error | (error[0, 0] != 0)

        def write_local(value, enabled):
            schedule = plan.schedule._replace(error=plan.schedule.error | ~enabled)
            rows = block_rows(value.arena)
            if rows:
                return _materialize_slot_blocks(value, schedule, move_plan, block_rows=rows,
                                                 line_moves=line_moves, interpret=interpret)
            return materialize_paged_locals(value, schedule, generators, packed_move_plan=move_plan)

        # No collective is conditional on the rank-local deficit. The
        # generic wire path always retires deficit pages before appending.
        span = deferred_response_rows(capacity, ranks, chunk) if direct else 0
        if deferred_rows is not None:
            span = min(span, deferred_rows)
        defer = (deficit & (quota - plan.local_count <= span)) if span else None
        pending = jnp.zeros((PENDING_ROW_BYTES // 4, 2 * span), jnp.uint32) if span else None
        early = (deficit & ~defer) if span else deficit
        with jax.named_scope('paged_final_deficit_locals'):
            frontier = write_local(frontier, early & ~bad)

        def deliver(epoch, carry):
            arena, history, cursor, bad, pending = carry
            requests, local, remote, invalid = receive(
                request_call, prepared, request_intervals, epoch, bad, counts, old_counts, rank)
            bad |= invalid
            nrows = requests.shape[1]
            lanes = jnp.arange(nrows, dtype=jnp.int32)
            if include_balance_intervals:
                bad |= local != 0
                outgoing = requests
            else:
                outgoing = jnp.take(requests, lanes + local, axis=1, mode='clip')
            if direct:
                peer, ordinal, sending, lengths, bad = _response_slots(outgoing, remote, bad, ranks)

            def prepare():
                parents = jnp.where(lanes < remote, outgoing[0], jnp.uint32(0))
                moves = jnp.where(lanes < remote, outgoing[3] >> jnp.uint32(16), jnp.uint32(0))
                # The birth rank reads surplus parents from the old generation
                # before retirement. Reuse the same bounded block as local moves.
                rows = block_rows(arena.arena) if line_moves and direct else 0
                packed = materialize_paged_rows(
                    arena, parents, moves, generators, packed_move_plan=move_plan,
                    count=remote, register_block=rows, interpret=interpret)
                if direct:
                    return _bytes_to_words(packed).T
                return jnp.pad(packed, ((0, 0), (0, 32)))

            # Form the compact word where the parent, move and both ranks
            # are still ordinary request fields. Use word 28 of the private
            # 128-byte balance packet. Keep target and the three independent
            # provenance words intact for receiver validation.
            links = _history_words(outgoing, rank)
            if compact:
                packed_link = pack_final_history_word(links[0], links[2], world_size=ranks)
            if direct:
                states = lax.cond((remote != 0) & ~bad, prepare,
                                  lambda: jnp.zeros((24, nrows), jnp.uint32))
                # Preserve target and provenance at words 24..27 in the 128-byte row.
                tail = jnp.zeros((4, nrows), jnp.uint32)
                if compact:
                    tail = tail.at[0].set(packed_link)
                words = jnp.concatenate((states, outgoing[2:3], links, tail), axis=0)
                rounds = agree((jnp.max(lengths) + chunk - 1) // chunk)
                bad = agree(bad)
            else:
                flag = _flag(bad)
                wire_count = jnp.where(bad, 0, remote).astype(jnp.uint32)
                control = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(wire_count)
                wire = lax.cond((remote != 0) & ~bad, prepare,
                                lambda: jnp.zeros((nrows, 128), jnp.uint8))
                target = lax.bitcast_convert_type(outgoing[2], jnp.uint8)
                wire = wire.at[:, 96:100].set(target)
                if compact:
                    wire = wire.at[:, 112:116].set(lax.bitcast_convert_type(packed_link, jnp.uint8))
                grouped, intervals, response_error = pallas_prepare_final_response_exchange(
                    wire, outgoing[:4], control, jnp.pad(flag, ((0, 1), (0, 0))),
                    world_size=ranks, history=links, state_len=96,
                    interpret=interpret)
                rounds = (jnp.max(intervals[1, :ranks]).astype(jnp.int32) + chunk - 1) // chunk
                rounds = agree(rounds)
                bad = agree(bad | (response_error[0, 0] != 0))

            def receive_balance(subepoch, state):
                arena, history, cursor, bad, pending = state
                if direct:
                    payload, controls = _response_chunk(
                        words, peer, ordinal, sending, lengths, subepoch, bad, chunk)
                    snapshots, received, error = exchange(payload, controls)
                    planes, status = pallas_compact_final_received(
                        snapshots, received, error, interpret=interpret)
                    rows = _words_to_bytes(planes[:24].T)
                else:
                    wire, status = respond(grouped, intervals, _flag(bad),
                                           jnp.asarray([subepoch], jnp.uint32))
                    planes = pallas_wire_to_planes(wire, interpret=interpret)
                    rows = wire[:, :96]
                delivered = status[0, 0].astype(jnp.int32)
                targets, provenance = planes[24], planes[25:28]
                route = provenance[2]
                source = route >> jnp.uint32(16)
                source_count = old_counts[jnp.minimum(source, ranks - 1)]
                live = lanes < delivered
                invalid = ((targets >= quota) | (source >= ranks) | (source == rank)
                           | (provenance[1] != 0) | (provenance[0] >= source_count)
                           | (((route >> jnp.uint32(8)) & jnp.uint32(255)) >= ranks)
                           | ((route & jnp.uint32(255)) >= move_count)
                           | history_written(history[-1, jnp.minimum(targets, capacity - 1)]))
                if compact:
                    parent, decoded = unpack_final_history_word(planes[28], world_size=ranks)
                    invalid |= ((provenance[0] >= capacity) | ~history_written(planes[28])
                                | (parent != provenance[0]) | (decoded != route))
                bad |= ((status[1, 0] != 0) | (delivered > quota - cursor)
                        | jnp.any(live & invalid))
                bad = agree(bad)
                delivered = jnp.where(bad, 0, delivered)
                arena, append_error = append_paged_balance(
                    arena, rows, targets, delivered, cursor, target_count=quota,
                    defer_write=defer)
                bad = agree(bad | append_error)
                if span:
                    # The receive prefix is contiguous. The ignored part
                    # can extend into scratch but never over earlier rows.
                    staged = planes[:PENDING_ROW_BYTES // 4, :span]
                    pending = lax.cond(
                        defer & ~bad & (delivered > 0),
                        lambda buf: lax.dynamic_update_slice_in_dim(
                            buf, staged, cursor - plan.local_count, axis=1),
                        lambda buf: buf, pending)
                indices = jnp.where(lanes < delivered, targets, jnp.uint32(capacity))
                if compact:
                    history = history.at[0, indices].set(planes[28], mode='drop')
                else:
                    history = write_history(history, indices, *provenance)
                return arena, history, cursor + delivered, bad, pending

            return lax.fori_loop(0, rounds, receive_balance, (arena, history, cursor, bad, pending))

        remote_epochs = jnp.where(common_outgoing & ~bad, n[0].astype(jnp.int32), 0)
        with jax.named_scope('paged_final_balance_exchange'):
            frontier, history, cursor, bad, pending = lax.fori_loop(
                0, remote_epochs, deliver, (frontier, plan.history, plan.local_count, bad, pending))
        written = history_written(history[-1])
        bad |= ((cursor != quota) | jnp.any(written != (jnp.arange(capacity) < quota)))
        bad = agree(bad)
        with jax.named_scope('paged_final_surplus_locals'):
            frontier = write_local(frontier, ~early & ~bad)
        if span:
            with jax.named_scope('paged_final_deferred_append'):
                rows = _words_to_bytes(pending[:-1, :span].T)
                targets = pending[-1, :span]
                count = jnp.where(defer & ~bad, cursor - plan.local_count, 0)
                frontier, invalid = append_paged_balance(
                    frontier, rows, targets, count, plan.local_count, target_count=quota)
                bad = agree(bad | invalid)
        return (jax.tree.map(lambda value: value[None, ...], frontier), history[None], bad[None])

    materialize_specs = (frontier_specs, ranked, prepared_specs, P(), P(), P())
    if packed_move_plan is not None:
        materialize_specs += (P(),)
    materialize_call = jax.jit(jax.shard_map(materialize, mesh=mesh, in_specs=materialize_specs,
        out_specs=(frontier_specs, ranked, ranked), check_vma=False), donate_argnums=(0, 1))
    if packed_move_plan is None:
        return stage_call, materialize_call

    def apply_with_packed_moves(frontier, plan, prepared, tile, old_counts, generators):
        return materialize_call(frontier, plan, prepared, tile, old_counts, generators, packed_move_plan)

    # Expose the same static decision used by stage and apply. This accepts
    # the rank-local abstract arena so observers never need to read HBM.
    apply_with_packed_moves.retirement_block_rows = block_rows
    apply_with_packed_moves.line_moves = line_moves
    return stage_call, apply_with_packed_moves
