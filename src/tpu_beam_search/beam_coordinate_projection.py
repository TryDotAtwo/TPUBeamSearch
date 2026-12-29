"""Exact coordinate projection for the permutation search.

Every retained factor carries the original named actions. Each eliminated
coordinate is either constant or a fixed bijective relabelling of one
retained coordinate. This representation is valid on the checked start
domain and commutes with every move, including inverse words.
"""
from dataclasses import dataclass

import numpy as np

from .beam_graph_structure import _position_quotient


@dataclass(frozen=True, eq=False)
class CoordinateProjection:
    generators: np.ndarray
    goal: np.ndarray
    multiplicities: np.ndarray
    _original_goal: np.ndarray
    _kept: np.ndarray
    _ends: tuple[int, ...]
    _column: np.ndarray
    _map_ids: np.ndarray | None
    _maps: np.ndarray | None

    def __post_init__(self):
        # Only arrays owned by this projection. The caller keeps ownership
        # of the original moves and goal, including their write permissions.
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False

    def encode(self, start):
        """Validate all omitted bytes before admitting a projected root."""
        row = np.asarray(start)
        if (row.shape != self._original_goal.shape or row.dtype.kind not in "iu"
                or np.any(row < 0) or np.any(row > 255)):
            raise ValueError("start must match the original logical byte row")
        reduced = row[self._kept].astype(np.uint8, copy=False)
        # Each original orbit covers its quotient orbit with constant
        # multiplicity. Check its multiset once on the independent factor.
        first = 0
        for end in self._ends:
            if not np.array_equal(np.sort(reduced[first:end]), np.sort(self.goal[first:end])):
                raise ValueError("start label multiset differs in a projected orbit")
            first = end
        if not np.array_equal(self.decode(reduced), row):
            raise ValueError("start violates constant, equal or aligned coordinates")
        return reduced

    def decode(self, rows):
        """Restore the original last dimension of NumPy or JAX uint8 rows."""
        if rows.ndim < 1 or rows.shape[-1] != self.goal.size or rows.dtype != np.uint8:
            raise ValueError("expected projected uint8 rows with the reduced logical width")
        if isinstance(rows, np.ndarray):
            xp = np
        else:
            import jax.numpy as xp

        # -1 is a safe gather of the last retained byte. Constant columns
        # are then replaced unconditionally, including on padded rows.
        values = rows[..., self._column]
        if self._maps is not None:
            values = xp.asarray(self._maps)[self._map_ids, values]
        return xp.where(self._column < 0, self._original_goal, values)

    def hash_rows(self, seed, storage_width):
        """Fold the original seeded Zobrist words, including all fixed labels."""
        if storage_width < self.goal.size:
            raise ValueError("hash storage must cover every projected coordinate")
        n = self._original_goal.size
        original_classes = int(self._original_goal.max()) + 1
        classes = int(self.goal.max()) + 1
        result = np.zeros((4, storage_width, classes), np.uint32)
        rng = np.random.default_rng(seed)
        # The original (word, position, label) stream draws full-range
        # uint32 values. Consume contiguous runs in the same order, keeping
        # temporary tables within NumPy's element buffer or one full row.
        block = max(1, np.getbufsize() // original_classes)
        original_width = ((n + 4 + 15) // 16) * 16
        for plane in result:
            fixed = np.uint32(0)
            for first in range(0, n, block):
                part = slice(first, first + block)
                column = self._column[part]
                words = rng.integers(0, 1 << 32, size=(column.size, original_classes),
                                     dtype=np.uint32)
                active = np.flatnonzero(column >= 0)
                if active.size:
                    if self._maps is None:
                        selected = words[active, :classes]
                    else:
                        labels = self._maps[self._map_ids[part][active], :classes]
                        selected = words[active[:, None], labels]
                    # Repeated destinations must each contribute to the XOR.
                    np.bitwise_xor.at(plane, column[active], selected)
                if active.size < column.size:
                    constant = np.flatnonzero(column < 0)
                    fixed ^= np.bitwise_xor.reduce(words[constant, self._original_goal[part][constant]])
            # Exactly one retained position contributes the fixed term
            # regardless of its label. It cancels in every hash delta.
            plane[0] ^= fixed
            # The source pads each word independently, then zeros that tail.
            rng.integers(0, 1 << 32, size=(original_width - n, original_classes), dtype=np.uint32)
        return result


def build_projection(generators, goal):
    """Project validated int32 permutations and a uint8 goal, or return None.

    Use the same proofs as the S2 planner before any assignment matrix,
    growth bound or correction layout is computed. All action slots survive.
    """
    quotient = _position_quotient(generators, goal)
    n = len(goal)
    d = max(1, sum(len(positions) for positions, _, _ in quotient.factors))
    if d == n:
        return None

    kept = np.empty(d, np.int32)
    moves = np.empty((len(generators), d), np.int32)
    ends = []
    first = 0
    for positions, induced, _ in quotient.factors:
        end = first + len(positions)
        kept[first:end] = positions
        moves[:, first:end] = induced + first
        ends.append(end)
        first = end
    if not ends:
        # A one-state graph still needs a nonempty device row.
        kept[0] = 0
        moves[:, 0] = 0
        ends.append(1)

    column = np.full(n, -1, np.int32)
    column[kept] = np.arange(d, dtype=np.int32)
    map_ids = maps = None
    if quotient.aligned:
        # One dictionary per distinct byte relabelling. Repeated labels
        # have already been checked for consistency and injectivity.
        identity = np.arange(256, dtype=np.uint8)
        dictionaries = {identity.tobytes(): 0}
        map_ids = np.zeros(n, np.int32)
        for source, target in quotient.aligned:
            src, dst = list(source), list(target)
            column[dst] = column[src]
            labels = identity.copy()
            labels[goal[src]] = goal[dst]
            map_ids[dst] = dictionaries.setdefault(labels.tobytes(), len(dictionaries))
        maps = np.frombuffer(b"".join(dictionaries), np.uint8).reshape(-1, identity.size)
        map_ids = map_ids[quotient.representatives]

    # Equal classes can occur on either side of a relabelling. Propagate
    # both the source coordinate and its decoder to every physical copy.
    column = column[quotient.representatives]
    multiplicities = np.bincount(column[column >= 0], minlength=d).astype(np.uint32)
    return CoordinateProjection(moves, goal[kept], multiplicities, goal.copy(),
                                kept, tuple(ends), column, map_ids, maps)
