"""Directed graphs generated from the current beam, without per-vertex storage."""
from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from .beam_adjacency import (
    AdjacencyGraph, AdjacencyStructure, GraphTransitions, _count, _ID_BYTES, _MAX_INDEX,
)


_INVALID = (1 << 32) - 1


def _parameter(value):
    """Snapshot the same values for NumPy replay and replicated JAX arguments."""
    if type(value) is int:
        if 0 <= value <= _INVALID:
            value = np.uint32(value)
        elif -(1 << 31) <= value < 0:
            value = np.int32(value)
    array = np.array(value, copy=True)
    if (array.dtype.kind not in "biuf" or
            jax.dtypes.canonicalize_dtype(array.dtype) != array.dtype):
        raise ValueError("use numeric graph parameters with explicit JAX-supported dtypes")
    array.flags.writeable = False
    return array


def _integer_result(xp, value, shape, limit, name):
    """Check before narrowing. The sentinel becomes a rejected S2 key on live edges."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        value = np.uint32(value if 0 <= value <= limit else _INVALID)
    dtype = getattr(value, "dtype", None)
    if dtype is None or np.dtype(dtype).kind not in "iu":
        raise ValueError(f"{name} must return integer IDs or keys")
    if xp is jnp and jax.dtypes.canonicalize_dtype(dtype) != dtype:
        raise ValueError(f"{name} would silently narrow the result dtype")
    value = xp.asarray(value)
    word = value.astype(xp.uint32)
    valid = (value >= 0) & (word <= xp.uint32(limit))
    if value.dtype.itemsize > word.dtype.itemsize:
        valid &= value <= xp.asarray(limit, value.dtype)
    return xp.broadcast_to(xp.where(valid, word, xp.uint32(_INVALID)), shape)


@dataclass(frozen=True, eq=False)
class _Rules:
    # Object identity keeps unrelated callable instances out of the same trace.
    vertex_count: int
    row_stride: int
    transition: Callable
    priority: Callable | None
    priority_limit: int


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _Program:
    rules: _Rules = field(metadata={"static": True})
    parameters: tuple

    def children(self, xp, vertices, moves):
        vertices, moves = xp.broadcast_arrays(vertices, moves)
        result = self.rules.transition(xp, vertices, moves, *self.parameters)
        if isinstance(result, tuple):
            result, active = result
            active = xp.asarray(active)
            if active.dtype != xp.bool_:
                raise ValueError("transition activity must be boolean")
            active = xp.broadcast_to(active, vertices.shape)
        else:
            active = xp.bool_(True)
        child = _integer_result(xp, result, vertices.shape,
                                self.rules.vertex_count - 1, "transition")
        return child, active


class _ImplicitTransitions(GraphTransitions):
    """The target provider is a pytree of replicated parameters and static rules."""
    __slots__ = ()

    @property
    def vertex_count(self):
        return self.targets.rules.vertex_count

    @property
    def row_stride(self):
        return self.targets.rules.row_stride

    def _lookup(self, codes, moves):
        valid = (codes > 0) & (codes <= jnp.uint32(self.vertex_count))
        inside = (moves >= 0) & (moves < self.row_stride)
        # Both masked operands must be safe for indexing user parameters.
        vertices = jnp.where(valid, codes - jnp.uint32(1), jnp.uint32(0))
        moves = jnp.where(inside, moves, 0).astype(jnp.uint32)
        child, active = self.targets.children(jnp, vertices, moves)
        valid = valid & inside & (~active | (child != jnp.uint32(_INVALID)))
        return jnp.where(active & valid, child + jnp.uint32(1), jnp.uint32(0)), valid

    def _priority(self, codes):
        rules = self.targets.rules
        if rules.priority is None:
            return jnp.zeros_like(codes)
        vertices = jnp.where(codes != 0, codes - jnp.uint32(1), jnp.uint32(0))
        raw = rules.priority(jnp, vertices, *self.targets.parameters)
        keys = _integer_result(jnp, raw, codes.shape, rules.priority_limit, "priority")
        # Missing arcs occupy physical lanes. Their key must pass S2's
        # rectangular validation before the ordinary ring mask removes them.
        return jnp.where(codes != 0, keys, jnp.uint32(0))


class ImplicitGraph(AdjacencyGraph):
    """Finite directed graph with zero-based vertex IDs and ordered move slots.

    Pass a pure elementwise transition(xp, vertex, move, *parameters) returning
    integer destinations or (destinations, boolean activity). Inputs are
    equally shaped uint32 arrays. Results may broadcast to the input shape.
    Use xp operations that agree for NumPy replay and JAX tracing. Masked
    slots can be evaluated on safe inputs, so callbacks must be total.
    Parameters are a sequence of numeric arrays or scalars, copied for replay
    and passed as dynamic replicated device arguments. Keep constants small.

    Optional priority(xp, vertex, *parameters) returns exact integer keys in
    [0, priority_limit]. Smaller wins. Omitting it gives one tie class.
    The ordinary search allocates a histogram over this range. No transition
    or priority table indexed by vertex is built. Rows wider than 256 stream
    through successive tiles. The callback receives full ordinals, including
    the original positions of parallel edges. The history ABI supports a
    degree through 2**31 - 1. Missing moves consume slots in the stream.
    """

    def __init__(self, vertex_count, move_count, transition, *, priority=None,
                 priority_limit=0, parameters=()):
        n = _count(vertex_count, "vertex_count")
        moves = _count(move_count, "move_count")
        limit = _count(priority_limit, "priority_limit")
        # Code zero denotes no edge. The all-ones code diagnoses invalid output.
        if not 1 <= n < _INVALID:
            raise ValueError(f"vertex_count must be in [1, {_INVALID - 1}]")
        if not 1 <= moves <= _MAX_INDEX:
            raise ValueError(f"implicit move_count must fit signed history indexing (1..{_MAX_INDEX})")
        if limit >= _INVALID:
            raise ValueError("priority_limit must leave the invalid uint32 key free")
        if not callable(transition) or (priority is not None and not callable(priority)):
            raise TypeError("provide callable transition and optional callable priority")
        self._program = _Program(_Rules(n, moves, transition, priority, limit),
                                 tuple(_parameter(p) for p in parameters))
        self.shape = (moves, _ID_BYTES)
        self.structure = AdjacencyStructure(n, None, moves, n, "implicit", 0, 0)

    @property
    def priority_limit(self):
        return self._program.rules.priority_limit

    def identity(self):
        # Arbitrary closures do not have a transferable execution identity.
        return None

    def routed_target_bounds(self, zobrist, ranks, shard_options):
        # No proof of bucket occupancy without enumerating possible targets.
        return {}

    def transition_table(self):
        # The rectangular producer needs at most one route tile. Wide
        # producers derive ordinals from each streamed interval instead.
        ordinals = None if self.structure.extended_edges else np.arange(len(self), dtype=np.uint32)
        return _ImplicitTransitions(self._program, None, ordinals, None)

    def _step(self, vertices, moves):
        if (moves.dtype.kind not in "iu" or np.any(moves < 0)
                or np.any(moves >= len(self))):
            raise ValueError("accepted history uses an invalid move")
        child, active = self._program.children(np, vertices, moves.astype(np.uint32))
        if not np.all(active):
            raise ValueError("accepted history uses an absent edge")
        if np.any(child == _INVALID):
            raise ValueError("accepted history uses an invalid destination")
        return child

    def walk(self, root, moves):
        """Replay a chunk of accepted paths on the host."""
        first = int.from_bytes(bytes(root), "little") - 1
        self.encode(first)
        vertices = np.full(moves.shape[1], first, dtype=np.uint32)
        for move in moves:
            vertices = self._step(vertices, move)
        return (vertices + np.uint32(1)).astype("<u4").view(np.uint8).reshape((-1, _ID_BYTES))

    def vertex_path(self, start, moves):
        self.encode(start)
        vertices = np.array([start], dtype=np.uint32)
        path = [int(start)]
        for move in moves:
            vertices = self._step(vertices, np.asarray([move]))
            path.append(int(vertices[0]))
        return path
