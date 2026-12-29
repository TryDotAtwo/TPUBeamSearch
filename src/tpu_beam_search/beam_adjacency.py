"""Finite directed graphs with ordered, possibly missing, transitions.

Vertices in the public API are zero based. Device code zero is reserved
for an absent edge. The bytes of vertex i encode i+1, little endian.
A route keeps the original row-local edge ordinal, including parallel
edges. This adapter does not alter selection, balancing or publication.
"""
from bisect import bisect_right
from dataclasses import InitVar, dataclass
from hashlib import sha256
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


_ID_BYTES = np.dtype(np.uint32).itemsize
_ROW_BYTES = 16  # ordinary frontier row alignment, including response metadata
_MAX_MOVES = 1 << 8  # low byte of route_packed
_MAX_INDEX = np.iinfo(np.int32).max
# The history decoder admits a signed int32 degree. Split the ordinal
# across the route byte and 23 low parent bits. The next 8 bits repeat
# the source, leaving bit 31 clear even on rank 255 (no sentinel alias).
# Unsigned comparison of (parent_hi, parent_lo, route) thus orders by
# real parent, then source, then full ordinal for a fixed hash owner.
EDGE_GROUP_BITS = int(_MAX_INDEX).bit_length() - (_MAX_MOVES - 1).bit_length()


def _device_codes(rows):
    v = rows[..., :_ID_BYTES].astype(jnp.uint32)
    return v[..., 0] | (v[..., 1] << 8) | (v[..., 2] << 16) | (v[..., 3] << 24)


def _codes_to_rows(code):
    shifts = jnp.arange(_ID_BYTES, dtype=jnp.uint32) * 8
    raw = (code[:, None] >> shifts).astype(jnp.uint8)
    return jnp.pad(raw, ((0, 0), (0, _ROW_BYTES - _ID_BYTES)))


class GraphTransitions(NamedTuple):
    """Replicated transition data. An implicit graph supplies a program instead of rows."""
    targets: object
    offsets: jax.Array | None
    ordinals: jax.Array | None
    keys: jax.Array | None

    @property
    def extended_edges(self):
        # The edge-stream producer obtains ordinals from the live row
        # prefix instead of broadcasting a rectangular move vector.
        return self.ordinals is None

    @property
    def row_stride(self):
        """Columns in each regular row, or None for variable CSR intervals."""
        return self.targets.shape[0] // self.vertex_count if self.offsets is None else None

    @property
    def move_count(self):
        """Physical lanes per S2 producer row, bounded by the route byte."""
        return _MAX_MOVES if self.extended_edges else self.ordinals.shape[0]

    @property
    def shape(self):
        # Physical S2 row dimensions seen by the driver.
        return (self.move_count, _ROW_BYTES)

    @property
    def vertex_count(self):
        return self.keys.shape[0] - 1

    def _lookup(self, codes, moves):
        """One checked table access per edge, or a CSR row interval first."""
        row = jnp.clip(codes, 1, self.vertex_count).astype(jnp.int32) - 1
        moves = moves.astype(jnp.int32)
        if self.offsets is None:
            length = self.row_stride
            start = row * length
        else:
            start = self.offsets[row]
            length = self.offsets[row + 1] - start
        inside = (moves >= 0) & (moves < length)
        # Keep the actual gather in range even for a terminal CSR row.
        index = jnp.where(inside, start + moves, jnp.int32(0))
        child = jnp.where(inside, self.targets[index].astype(jnp.uint32), jnp.uint32(0))
        valid = (codes > 0) & (codes <= self.vertex_count)
        return child, valid & (child <= self.vertex_count)

    def _priority(self, codes):
        return self.keys[codes.astype(jnp.int32)].astype(jnp.uint32)

    def materialize(self, parents, parent_indices, moves):
        index = jnp.minimum(parent_indices, parents.shape[0] - 1).astype(jnp.int32)
        child, ok = self._lookup(_device_codes(parents[index]), moves)
        return _codes_to_rows(child), ok & (parent_indices < parents.shape[0]) & (child != 0)


@jax.jit
def successor_codes(parents, table):
    """Expand a complete rank-local Q window without a host adjacency walk."""
    if table.extended_edges:
        raise ValueError("use the live edge directory for rows wider than a route byte")
    child, ok = table._lookup(_device_codes(parents)[:, None], table.ordinals[None, :])
    # Invalid parents in the live part of the window are fatal. Inactive
    # parent rows are masked with exactly the usual S2 count.
    return jnp.where(ok, child, jnp.uint32(0xffffffff))


def transition_metadata(children, table, central, zobrist, safe_count):
    """Build the same checked S2 input planes as permutation expansion.

    The physical S2 count covers the rectangle. Only actual edges may
    reach S3 or the solved queue. Out-of-range live codes use the common
    invalid-key path, including the first bad ordinal.
    """
    codes = children.reshape(1, -1)
    codes = jnp.pad(codes, ((0, 0), (0, -codes.size % 128)))
    active = jnp.arange(codes.size, dtype=jnp.uint32)[None, :] < safe_count[0] * table.move_count
    legal = codes <= jnp.uint32(table.vertex_count)
    key = table._priority(jnp.where(legal, codes, jnp.uint32(0)))
    scores = jnp.where(legal, key, jnp.uint32(0xffffffff))
    edge = active & legal & (codes != 0)
    found = (edge & (codes == _device_codes(central))).astype(jnp.uint32)
    # The first word is the injective ID. The remaining words are the
    # seeded per-byte Zobrist contributions used for distribution.
    hashes = jnp.zeros((4, codes.size), jnp.uint32)
    for i in range(_ID_BYTES):
        index = (i << 8) + ((codes[0] >> (8 * i)) & 255)
        hashes ^= zobrist[:, index.astype(jnp.int32)]
    return jnp.where(edge, hashes, 0), found, active.astype(jnp.uint32), scores


def _integer_array(values, name):
    array = np.asarray(values)
    if array.ndim != 1 or (array.size and not np.issubdtype(array.dtype, np.integer)):
        raise ValueError(f"{name} must be a one-dimensional sequence of integers")
    # Reject mixed bool/integer rows before a common dtype can silently
    # turn True into vertex 1.
    if not isinstance(values, np.ndarray) and any(isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError(f"{name} cannot contain booleans")
    return array


def _field_dtype(max_value):
    return next(t for t in (np.uint8, np.uint16, np.uint32) if max_value <= np.iinfo(t).max)


class _DegreeRuns(NamedTuple):
    """Breakpoints of the prefix sum of descending row lengths."""
    parents: tuple[int, ...]
    edges: tuple[int, ...]
    degrees: tuple[int, ...]


def _degree_runs(lengths):
    # Reuse the temporary row lengths. Neither a histogram indexed by the
    # maximum degree nor a prefix entry per vertex survives construction.
    lengths.sort()
    ordered = lengths[::-1]
    changes = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    starts = np.concatenate((np.zeros(1, dtype=np.int64), changes))
    slopes = ordered[starts]
    edges = np.zeros_like(starts)
    np.cumsum(np.diff(starts) * slopes[:-1], out=edges[1:])
    return _DegreeRuns(tuple(starts.tolist()), tuple(edges.tolist()), tuple(slopes.tolist()))


def _count(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < 0):
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


@dataclass(frozen=True)
class AdjacencyStructure:
    vertex_count: int
    edge_count: int | None
    action_images: int
    max_layer_states: int
    layout: str
    dense_bytes: int
    csr_bytes: int
    logical_width: int = _ID_BYTES
    commuting: bool = False
    _runs: InitVar[_DegreeRuns | None] = None

    def __post_init__(self, _runs):
        # Host query index. Keep it across dataclasses.replace without
        # exporting potentially thousands of breakpoints in asdict/JSON.
        object.__setattr__(self, "_runs", _runs)

    @property
    def effective_actions(self):
        return self.action_images

    @property
    def extended_edges(self):
        return self.action_images > _MAX_MOVES

    @property
    def edge_directory_bytes_per_parent(self):
        # One CSR row address and one inclusive end. A regular dense
        # graph recovers the originating row by division with its stride.
        return (2 * _ID_BYTES if self.extended_edges and self.layout == "csr" else 0)

    def max_edges(self, parents):
        """Bound edges from this many distinct vertices, counting parallel edges."""
        parents = _count(parents, "parents")
        if self.edge_count is None:
            return min(parents, self.vertex_count) * self.action_images
        runs = self._runs
        if runs is None:
            # Exact for regular rows. Legacy summary-only callers without
            # the degrees retain their conservative rectangular envelope.
            return min(self.edge_count, parents * self.action_images)
        if parents >= self.vertex_count:
            return self.edge_count
        i = bisect_right(runs.parents, parents) - 1
        return runs.edges[i] + (parents - runs.parents[i]) * runs.degrees[i]

    def parents_fitting(self, edges):
        """Largest number of distinct parents guaranteed to fit the edge budget."""
        edges = _count(edges, "edges")
        # Includes any trailing zero-degree vertices. Below this point
        # the selected run always has strictly positive slope.
        if self.edge_count is not None and edges >= self.edge_count:
            return self.vertex_count
        runs = self._runs
        if runs is None:
            return min(self.vertex_count, edges // self.action_images)
        i = bisect_right(runs.edges, edges) - 1
        return runs.parents[i] + (edges - runs.edges[i]) // runs.degrees[i]

    def producer_rows(self, parents):
        """Bound rank work independently from the storage of the frontier."""
        if not self.extended_edges:
            return parents
        # Deduplicated parents own disjoint CSR intervals or regular rows.
        # For implicit rows the bound includes every potentially masked slot.
        edges = self.max_edges(parents)
        return (edges + _MAX_MOVES - 1) // _MAX_MOVES


class AdjacencyGraph:
    """Immutable ordered CSR for replay. Vertex scores are minimized per step.

    Supply rows of zero-based vertex IDs or CSR arrays. Duplicate edges
    retain their ordinals. Scores are node priorities, never path costs.
    Omitting them gives a single tie class. Device storage is selected
    separately, so the verifier does not call the device transition code.
    """

    def __init__(self, rows=None, *, indptr=None, targets=None, scores=None):
        if rows is not None:
            if indptr is not None or targets is not None:
                raise ValueError("use adjacency rows or CSR, not both")
            if not isinstance(rows, (tuple, list, np.ndarray)) or not len(rows):
                raise ValueError("provide a nonempty vertex list")
            pieces = []
            for i, row in enumerate(rows):
                arr = _integer_array(row, f"outgoing edges at vertex {i}")
                if arr.size and (arr.min() < 0 or arr.max() >= len(rows)):
                    raise ValueError(f"unknown destination at vertex {i}")
                pieces.append(arr.astype(np.int32))
            targets = np.concatenate(pieces)
            indptr = np.cumsum([0] + [len(piece) for piece in pieces], dtype=np.int64)
        else:
            indptr = _integer_array(indptr, "CSR offsets")
            targets = _integer_array(targets, "CSR targets")
        n, edges = len(indptr) - 1, len(targets)
        if (n <= 0 or indptr[0] != 0 or indptr[-1] != edges or
                np.any(indptr[1:] < indptr[:-1])):
            raise ValueError("CSR requires increasing offsets from 0 through the edge count")
        if n >= _MAX_INDEX or edges > _MAX_INDEX:
            raise ValueError("replicated graph exceeds signed 32-bit device addressing")
        if edges and (targets.min() < 0 or targets.max() >= n):
            raise ValueError("unknown destination in CSR targets")
        self.indptr = np.array(indptr, dtype=np.int32, copy=True)
        self.targets = np.array(targets, dtype=np.int32, copy=True)
        degrees = np.diff(self.indptr)
        degree = int(degrees.max())
        runs = None if edges == n * degree else _degree_runs(degrees)
        del degrees
        # A graph with no edges has an entirely masked column.
        self.shape = (max(1, degree), _ID_BYTES)
        if scores is None:
            priorities = np.zeros(n, dtype=np.uint8)
        else:
            priorities = _integer_array(scores, "vertex scores")
            if len(priorities) != n:
                raise ValueError("provide one score per vertex")
        # A monotone relabelling keeps all comparisons and ties, without
        # reserving an enormous histogram for a sparse input scale.
        values, ranks = np.unique(priorities, return_inverse=True)
        self.score_values = values
        self.keys = np.zeros(n + 1, dtype=_field_dtype(len(values) - 1))
        self.keys[1:] = ranks.reshape(-1)
        for array in (self.indptr, self.targets, self.keys, self.score_values):
            array.flags.writeable = False
        code_bytes = np.dtype(_field_dtype(n)).itemsize
        dense_bytes = n * self.shape[0] * code_bytes
        csr_bytes = self.indptr.nbytes + edges * code_bytes
        # A dense row requires no offset gathers, but its padding can
        # exceed the entire CSR directory. Compare bytes before allocating.
        # A wide graph streams *edges*, not a padded rectangle. Dense
        # indexing can omit the prefix only if every row has equal degree.
        dense = (n * self.shape[0] <= _MAX_INDEX and dense_bytes <= csr_bytes
                 and (degree <= _MAX_MOVES or edges == n * degree))
        reachable = np.zeros(n, dtype=bool)
        reachable[self.targets] = True
        self._targets_bitmap = np.packbits(reachable, bitorder="little")
        self._targets_bitmap.flags.writeable = False
        self.structure = AdjacencyStructure(
            n, edges, max(1, degree), max(1, int(np.count_nonzero(reachable))),
            "dense" if dense else "csr", dense_bytes, csr_bytes, _runs=runs)

    def __len__(self):
        return self.shape[0]

    @property
    def priority_limit(self):
        """Largest device key after monotone relabelling of explicit scores."""
        return len(self.score_values) - 1

    def routed_target_bounds(self, zobrist, ranks, shard_options):
        """Maximum distinct reachable IDs routed to a single physical bucket.

        A cleaned A or B cannot contain more than this many records:
        equal IDs have equal hashes, S4 keeps one per hash in each bank.
        Count a target once even if it has high in-degree. This certificate
        needs no assumption about priority ties or the balance of a vertex set.
        """
        from .beam_hash import host_distributions

        counts = tuple(shard_options)
        # A residue modulo m fixes the residue modulo every divisor.
        # Count only maximal moduli. Reconstruct the others by exact folding.
        maximal = [m for m in counts if not any(n > m and n % m == 0 for n in counts)]
        hist = {m: np.zeros(ranks * m, np.int64) for m in maximal}
        table = np.asarray(zobrist, np.uint32).reshape(4, -1, 256)
        # Stream the bitmap in numpy's configured buffer units. Neither
        # a vector of every hash nor a copy of every edge is needed.
        block = np.getbufsize()
        for start in range(0, self._targets_bitmap.size, block):
            packed = self._targets_bitmap[start:start + block]
            rel = np.flatnonzero(np.unpackbits(packed, bitorder="little"))
            if not len(rel):
                continue
            codes = (8 * start + rel + 1).astype(np.uint32)
            hashes = np.zeros((4, len(codes)), np.uint32)
            for column in range(_ID_BYTES):
                digit = (codes >> (8 * column)) & 255
                hashes ^= table[:, column, :][:, digit]
            owner, bucket = host_distributions(hashes)
            owner %= np.uint64(ranks)
            for m, bins in hist.items():
                index = owner * np.uint64(m) + bucket % np.uint64(m)
                bins += np.bincount(index.astype(np.intp), minlength=len(bins))

        bounds = {}
        for s in counts:
            m = next(m for m in maximal if m % s == 0)
            bounds[s] = int(hist[m].reshape(ranks, m // s, s).sum(axis=1).max())
        return bounds

    def transition_table(self):
        n = self.structure.vertex_count
        codes = (self.targets + 1).astype(_field_dtype(n))
        offsets = self.indptr
        if self.structure.layout == "dense":
            rows = np.zeros(n * len(self), dtype=codes.dtype)
            if codes.size == rows.size:
                rows = codes
            else:
                start = np.arange(n, dtype=np.int64) * len(self) - self.indptr[:-1]
                index = np.repeat(start, np.diff(self.indptr)) + np.arange(codes.size)
                rows[index] = codes
            codes, offsets = rows, None
        ordinals = None if self.structure.extended_edges else np.arange(len(self), dtype=np.int32)
        return GraphTransitions(codes, offsets, ordinals, self.keys)

    def identity(self):
        """Device program identity for private matching, independent of start."""
        h = sha256(b"adjacency-vertex-priority-v1")
        for a in (self.indptr, self.targets, self.keys):
            h.update(a.nbytes.to_bytes(8, "little"))
            h.update(a)
        return h.hexdigest()

    def encode(self, vertex):
        if (isinstance(vertex, (bool, np.bool_)) or not isinstance(vertex, (int, np.integer))
                or not 0 <= vertex < self.structure.vertex_count):
            raise ValueError(f"unknown vertex {vertex!r}")
        return np.frombuffer((int(vertex) + 1).to_bytes(_ID_BYTES, "little"), np.uint8)

    def walk(self, root, moves):
        """Check each edge independently against the original ordered rows."""
        count = moves.shape[1]
        first = int.from_bytes(bytes(root), "little") - 1
        if not 0 <= first < self.structure.vertex_count:
            raise ValueError("invalid graph replay root")
        vertices = np.full(count, first, dtype=np.int32)
        for move in moves:
            start = self.indptr[vertices]
            if np.any((move < 0) | (move >= self.indptr[vertices + 1] - start)):
                raise ValueError("accepted history uses an absent edge")
            vertices = self.targets[start + move]
        return (vertices + 1).astype("<u4").view(np.uint8).reshape((count, _ID_BYTES))

    def vertex_path(self, start, moves):
        self.encode(start)
        vertex = int(start)
        path = [vertex]
        for move in moves:
            lo, hi = self.indptr[vertex:vertex + 2]
            if (isinstance(move, (bool, np.bool_)) or not isinstance(move, (int, np.integer))
                    or not 0 <= move < hi - lo):
                raise ValueError("solution uses an absent edge")
            vertex = int(self.targets[lo + int(move)])
            path.append(vertex)
        return path
