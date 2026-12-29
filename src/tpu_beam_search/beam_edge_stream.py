"""Stream ordered graph edges into the normal sharded candidate rings.

Wide edge ordinals use a rank-wide edge stream. Narrow CSR can compact
each logical ring separately, preserving parent boundaries even when
the original rows contain sinks. All vertices, scores, edges and
provenance stay on the owning device.
"""
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from .beam_adjacency import EDGE_GROUP_BITS, _device_codes, _MAX_INDEX, _MAX_MOVES
from .beam_frontier_ring import FrontierRingInputs, gather_frontier_ring


class EdgeDirectory(NamedTuple):
    starts: jax.Array
    ends: jax.Array


def _csr_directory(codes, count, table, edge_limit):
    """Exclusive CSR row addresses and inclusive prefix of actual lengths."""
    active = jnp.arange(codes.size, dtype=jnp.uint32) < count
    valid = (codes > 0) & (codes <= table.vertex_count)
    row = jnp.where(active & valid, codes - 1, 0).astype(jnp.int32)
    starts = table.offsets[row]
    lengths = jnp.where(active, table.offsets[row + 1] - starts, 0)
    # The distinct-parent certificate limits a rank to the signed-32
    # edge array and a narrow logical ring to its physical S2 lanes.
    # Reject a violated bound before selecting any subset of the edges.
    ends = jnp.cumsum(lengths, dtype=jnp.int32)
    bad = (jnp.any(active & ~valid) | jnp.any(ends < 0)
           | (ends[-1] > edge_limit))
    # Emit one invalid live lane to the common checked S2 error vote.
    starts = jnp.where(bad, -1, starts)
    ends = jnp.where(bad, 1, ends)
    return EdgeDirectory(starts[None], ends[None])


def _directory(frontier, counts, table):
    count = counts[lax.axis_index('core')]
    directory = _csr_directory(_device_codes(frontier[0]), count, table, table.targets.size)
    return directory, lax.pmax(directory.ends[0, -1], 'core')


def _edges(view, counts, table, rank, first, width, *, parent_base=0):
    """Find logical parent and original row offset for each physical lane."""
    positions = first + jnp.arange(width, dtype=jnp.uint32)
    if table.offsets is None:
        # The scheduler supplies the row and the remainder separately.
        # Only the bounded in-window displacement is added on device.
        # Compare row numbers directly, even for streams over 2**32 edges.
        row, moves = jnp.divmod(positions, jnp.uint32(table.row_stride))
        parents = row + jnp.uint32(parent_base)
        live = parents < counts[rank]
        parents = jnp.where(live, parents, jnp.uint32(0))
        moves = jnp.where(live, moves, jnp.uint32(0))
        codes = _device_codes(view[0, parents.astype(jnp.int32)])
        child, valid = table._lookup(codes, moves)
    else:
        ends = view.ends[0]
        live = positions < ends[-1].astype(jnp.uint32)
        edges = jnp.where(live, positions, 0).astype(jnp.int32)
        # Repeated prefix values are sinks. Right insertion skips all of
        # them, including leading and trailing runs on an empty rank.
        p = jnp.searchsorted(ends, edges, side="right", method="scan")
        p = jnp.where(live, p, 0)
        base = jnp.where(p == 0, 0, ends[jnp.maximum(0, p - 1)])
        starts = view.starts[0, p]
        parents = p.astype(jnp.uint32)
        moves = jnp.where(live, edges - base, 0).astype(jnp.uint32)
        valid = starts >= 0
        index = jnp.where(live & valid, starts + moves.astype(jnp.int32), 0)
        # An entirely edgeless CSR has no safe row zero to gather.
        child = (table.targets[index].astype(jnp.uint32) if table.targets.size
                 else jnp.zeros_like(positions))
    codes = jnp.where(live, jnp.where(valid, child, jnp.uint32(0xffffffff)), jnp.uint32(0))
    return codes, parents, moves, live


def make_edge_stream(mesh, example, ring_specs, assemble_ring, *, parents_per_slot,
                     rings_per_consume, implicit_ordinals, compact_immediate,
                     ring_relative_payload, logical_parents_per_slot=None):
    """Produce wide edge streams or independently compact narrow CSR rings.

    For narrow graphs the scheduler advances by logical_parents_per_slot.
    The planner bounds the sum of those degrees by parents_per_slot times
    move_count. Validate the parents even when every valid row is a sink.
    """
    narrow = logical_parents_per_slot is not None
    if narrow and (example.ordinals is None or example.offsets is None
                   or type(logical_parents_per_slot) is not int
                   or not 1 <= parents_per_slot <= logical_parents_per_slot):
        raise ValueError("narrow edge streaming requires ordered CSR and a covering logical ring")
    moves = example.move_count if narrow else _MAX_MOVES
    lanes = parents_per_slot * moves
    if mesh.size > (1 << 8) or lanes > _MAX_INDEX:
        raise ValueError("edge stream exceeds route or local lane addressing")
    raw = P("core", None, None)
    regular = not narrow and example.offsets is None
    if narrow:
        view_specs = raw
        prepare = None
    elif regular:
        view_specs = raw
        # Even the final padded lane of a full window must fit. A regular
        # row can have more entries than fit in the original edge tables.
        if example.row_stride - 1 + rings_per_consume * lanes > 1 << 32:
            raise ValueError("regular edge window displacement exceeds uint32")

        def prepare(frontier, counts, table):
            slots = max(counts) * table.row_stride
            if not ring_relative_payload and ((slots + lanes - 1) // lanes) * lanes > 1 << 32:
                raise ValueError("absolute edge payload does not fit uint32, use ring-relative payloads")
            return frontier, slots
    else:
        view_specs = EdgeDirectory(P("core", None), P("core", None))
        directory = jax.jit(jax.shard_map(
            _directory, mesh=mesh, in_specs=(raw, P(), P()),
            out_specs=(view_specs, P()), check_vma=False))
        replicated = NamedSharding(mesh, P())

        def prepare(frontier, counts, table):
            bound = jax.device_put(np.asarray(counts, np.uint32), replicated)
            view, maximum = directory(frontier, bound, table)
            # One scalar for the common loop bound, never a frontier, an
            # adjacency vector or a controller round-trip per source row.
            return view, int(jax.device_get(maximum))

    def local(view, counts, first, take, table, central, zobrist, *, window):
        rank = lax.axis_index("core")
        implicit = window and implicit_ordinals

        def emit(index):
            if narrow:
                # Reuse the rectangular reader's tail, absolute parent base
                # and checked payload range for this exact logical epoch.
                logical = gather_frontier_ring(
                    view[0], counts[rank].reshape(1), index.reshape(1),
                    parents_per_slot=logical_parents_per_slot, slot_count=1,
                    move_count=moves, ring_relative_payload=ring_relative_payload)
                directory = _csr_directory(
                    _device_codes(logical.parent_slots[0]), logical.parent_counts[0, 0],
                    table, lanes)
                codes, parent, move, live = _edges(
                    directory, counts, table, rank, jnp.uint32(0), lanes)
                payload = logical.payload_ring_base[0]
                error = logical.error
            else:
                start = index * jnp.uint32(lanes)
                base = first[0] if regular else jnp.uint32(0)
                if regular:
                    start = start + first[1]
                codes, parent, move, live = _edges(
                    view, counts, table, rank, start, lanes, parent_base=base)
                payload = jnp.uint32(0) if ring_relative_payload else start
                if regular and not ring_relative_payload:
                    payload += base * jnp.uint32(table.row_stride)
                error = jnp.zeros((2, 128), jnp.uint32).at[1, 0].set(jnp.uint32(0xffffffff))
            n = live.sum(dtype=jnp.uint32)
            occupied = (n + jnp.uint32(moves - 1)) // jnp.uint32(moves)
            # Only the shape of the parent placeholder is consumed by
            # graph S2. Hashing, goal detection and rejection of invalid
            # vertex keys use the same path as a rectangular graph.
            inputs = FrontierRingInputs(
                jnp.zeros((1, parents_per_slot, table.shape[1]), jnp.uint8),
                jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(occupied),
                jnp.zeros((1, 2), jnp.uint32), payload.reshape(1), error)
            ring = assemble_ring(
                inputs, codes.reshape(1, parents_per_slot, moves),
                table, central, zobrist, None, None, implicit_ordinals=implicit)
            words = ring.batch.words
            live = ring.valid_mask[0, :lanes] != 0
            ids = ring.batch.payload
            if narrow:
                low = logical.parent_bases[0, 0] + parent
                high = jnp.uint32(0)
                # CSR lanes are already monotone in (parent, move). Explicit
                # IDs must also preserve holes at the ends of shorter rows.
                if ids is not None:
                    original = payload + parent * jnp.uint32(moves) + move
                    ids = ids.at[0, :lanes].set(jnp.where(live, original, 0))
            else:
                # S4 compares unsigned parent64 and then route. The source
                # must precede the high bits of the move for inter-rank ties.
                low = (rank.astype(jnp.uint32) << EDGE_GROUP_BITS) | (move >> 8)
                high = parent
            words = words.at[4, :lanes].set(jnp.where(live, low, 0))
            words = words.at[5, :lanes].set(jnp.where(live, high, 0))
            words = words.at[7, :lanes].set(jnp.where(live, move & 255, 0))
            batch = ring.batch._replace(words=words, payload=ids)
            if window and compact_immediate:
                batch = batch._replace(solution_hashes=None, suffix_ids=None)
            return ring._replace(batch=batch)

        # A regular window is relative to the host-supplied (row, move)
        # origin. CSR still uses its rank-wide or logical ring ordinal.
        initial = jnp.uint32(0) if regular else first[0]
        if not window:
            return jax.tree.map(lambda x: x[None], emit(initial))
        offsets = jnp.minimum(jnp.arange(rings_per_consume, dtype=jnp.uint32), take - 1)
        rings = lax.map(emit, initial + offsets)
        return jax.tree.map(lambda x: x[:, None], rings)

    def bind(window):
        from functools import partial
        out_specs = (jax.tree.map(lambda p: P(None, *p), ring_specs)
                     if window else ring_specs)
        return jax.jit(jax.shard_map(
            partial(local, window=window), mesh=mesh,
            in_specs=(view_specs, P(), P(), P(), P(), P(), P()),
            out_specs=out_specs, check_vma=False))

    single = bind(False)

    def produce(view, counts, index, weights, table, central, zobrist, k1, suffix):
        return single(view, counts, index, jnp.uint32(1), table, central, zobrist)

    if rings_per_consume == 1:
        return prepare, produce, None
    blocked = bind(True)

    def produce_window(view, counts, first, take, weights, table, central, zobrist, k1, suffix):
        return blocked(view, counts, first, take, table, central, zobrist)

    return prepare, produce, produce_window
