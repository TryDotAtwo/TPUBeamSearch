"""Stream ordered CSR edges into the normal sharded candidate rings.

The transition domain is a *sequence* of edges, not a Cartesian product
of the frontier and its maximum degree. A rank keeps two int32 vectors
per irregular frontier and reconstructs just the current S2 window. All
vertices, scores, edges and provenance stay on the owning device.
"""
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from .beam_adjacency import EDGE_GROUP_BITS, _device_codes, _MAX_INDEX, _MAX_MOVES
from .beam_frontier_ring import FrontierRingInputs


class EdgeDirectory(NamedTuple):
    starts: jax.Array
    ends: jax.Array


def _directory(frontier, counts, table):
    """Exclusive CSR row addresses and inclusive prefix of actual lengths."""
    count = counts[lax.axis_index('core')]
    codes = _device_codes(frontier[0])
    active = jnp.arange(codes.size, dtype=jnp.uint32) < count
    valid = (codes > 0) & (codes <= table.vertex_count)
    row = jnp.where(active & valid, codes - 1, 0).astype(jnp.int32)
    starts = table.offsets[row]
    lengths = jnp.where(active, table.offsets[row + 1] - starts, 0)
    # Live parents are distinct accepted vertices. Their disjoint intervals
    # cover at most the signed-32 input edge array. Detect malformed data
    # before it can eliminate the only ring that would report the failure.
    ends = jnp.cumsum(lengths, dtype=jnp.int32)
    bad = (jnp.any(active & ~valid) | jnp.any(ends < 0)
           | (ends[-1] > table.targets.size))
    # Emit one invalid live lane to the common checked S2 error vote.
    starts = jnp.where(bad, -1, starts)
    ends = jnp.where(bad, 1, ends)
    return EdgeDirectory(starts[None], ends[None]), lax.pmax(ends[-1], 'core')


def _edges(view, counts, table, rank, first, width):
    """Find logical parent and original row offset for each physical lane."""
    positions = first + jnp.arange(width, dtype=jnp.uint32)
    if table.offsets is None:
        # A regular graph needs neither a prefix nor a host count read.
        degree = jnp.uint32(table.targets.size // table.vertex_count)
        live = positions < counts[rank] * degree
        parents, moves = jnp.divmod(jnp.where(live, positions, 0), degree)
        codes = _device_codes(view[0, parents.astype(jnp.int32)])
        valid = (codes > 0) & (codes <= table.vertex_count)
        starts = jnp.where(valid, (codes - 1) * degree, 0).astype(jnp.int32)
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
    child = table.targets[index].astype(jnp.uint32)
    codes = jnp.where(live, jnp.where(valid, child, jnp.uint32(0xffffffff)), jnp.uint32(0))
    return codes, parents, moves, live

def make_edge_stream(mesh, example, ring_specs, assemble_ring, *, parents_per_slot,
                     rings_per_consume, implicit_ordinals, compact_immediate,
                     ring_relative_payload):
    """Use one compiled producer per requested window width and one S3-S5 consumer."""
    lanes = parents_per_slot * _MAX_MOVES
    if mesh.size > (1 << 8) or lanes > _MAX_INDEX:
        raise ValueError("edge stream exceeds route or local lane addressing")
    raw = P("core", None, None)
    if example.offsets is None:
        view_specs = raw

        def prepare(frontier, counts, table):
            stride = table.targets.size // table.vertex_count
            return frontier, max(counts) * stride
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
            start = index * jnp.uint32(lanes)
            codes, parent, move, live = _edges(view, counts, table, rank, start, lanes)
            n = live.sum(dtype=jnp.uint32)
            occupied = (n + jnp.uint32(_MAX_MOVES - 1)) // jnp.uint32(_MAX_MOVES)
            payload = jnp.uint32(0) if ring_relative_payload else start
            # Only the shape of the parent placeholder is consumed by
            # graph S2. Hashing, goal detection and rejection of invalid
            # vertex keys use the same path as a rectangular graph.
            inputs = FrontierRingInputs(
                jnp.zeros((1, parents_per_slot, table.shape[1]), jnp.uint8),
                jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(occupied),
                jnp.zeros((1, 2), jnp.uint32), payload.reshape(1),
                jnp.zeros((2, 128), jnp.uint32).at[1, 0].set(jnp.uint32(0xffffffff)))
            ring = assemble_ring(
                inputs, codes.reshape(1, parents_per_slot, _MAX_MOVES),
                table, central, zobrist, None, None, implicit_ordinals=implicit)
            # For equal scores and a common hash, S4 compares unsigned
            # parent64 and then route. The source must precede the high
            # bits of the move: p*groups+g would reverse inter-rank ties.
            low = (rank.astype(jnp.uint32) << EDGE_GROUP_BITS) | (move >> 8)
            words = ring.batch.words
            live = ring.valid_mask[0, :lanes] != 0
            words = words.at[4, :lanes].set(jnp.where(live, low, 0))
            words = words.at[5, :lanes].set(jnp.where(live, parent, 0))
            words = words.at[7, :lanes].set(jnp.where(live, move & 255, 0))
            batch = ring.batch._replace(words=words)
            if window and compact_immediate:
                batch = batch._replace(solution_hashes=None, suffix_ids=None)
            return ring._replace(batch=batch)

        if not window:
            return jax.tree.map(lambda x: x[None], emit(first[0]))
        offsets = jnp.minimum(jnp.arange(rings_per_consume, dtype=jnp.uint32), take - 1)
        rings = lax.map(emit, first[0] + offsets)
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
