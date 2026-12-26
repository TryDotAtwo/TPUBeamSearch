"""Permutation invariants for admission and exact S2 work accounting."""
from collections import Counter
from dataclasses import dataclass
from math import factorial

import numpy as np


def _position_classes(generators, goal):
    """Coarsest refinement of equal goal labels stable under every move.

    Successors must agree for each *named* move. A move maps each final
    class to one class. Surjectivity on a finite set makes this induced
    map a permutation, so inverse words preserve the same equalities.
    """
    if np.unique(goal).size == len(goal):
        return ()
    _, classes = np.unique(goal, return_inverse=True)
    classes = classes.reshape(-1)
    while True:
        signatures = np.column_stack((classes, classes[generators].T))
        # Class ID is the leading sort field. No splits means the same IDs.
        _, refined = np.unique(signatures, axis=0, return_inverse=True)
        refined = refined.reshape(-1)
        if np.array_equal(classes, refined):
            break
        classes = refined
    groups = []
    for group in range(int(classes.max()) + 1):
        members = np.flatnonzero(classes == group)
        # An invariant class is already covered by the fixed orbit check.
        if len(members) > 1 and np.any(classes[generators[:, members[0]]] != group):
            groups.append(tuple(map(int, members)))
    return tuple(groups)


def _representatives(size, equal_positions):
    representatives = np.arange(size, dtype=np.int32)
    for group in equal_positions:
        representatives[list(group)] = group[0]
    return representatives


def _corrections(generators, fixed_positions, equal_positions):
    """Factor the S2 corrections. Always restore the original action slots.

    A root checked on every position orbit keeps each monochromatic orbit
    constant at every depth. Only those sessions may erase its moves.
    Equal permutations can share a correction even on arbitrary frontiers.
    """
    rows = np.asarray(generators, dtype=np.int32)
    if len(fixed_positions):
        rows = rows.copy()
        fixed = np.asarray(fixed_positions, dtype=np.intp)
        rows[:, fixed] = fixed
    if equal_positions:
        reps = _representatives(rows.shape[1], equal_positions)
        rows = reps[rows]
        # Keep the physical ABI. Only representative slots change.
        secondary = np.flatnonzero(reps != np.arange(len(reps)))
        rows[:, secondary] = secondary
    # First-occurrence order avoids introducing a gather for an identity map.
    names, first, labels = {}, [], []
    for i, row in enumerate(rows):
        label = names.setdefault(row.tobytes(), len(names))
        if label == len(first):
            first.append(i)
        labels.append(label)
    return rows[first], first, labels


def correction_groups(generators, fixed_positions=(), equal_positions=()):
    """Group distinct deltas and map the device results back to named actions."""
    distinct, first, labels = _corrections(generators, fixed_positions, equal_positions)
    counts = np.count_nonzero(distinct != np.arange(distinct.shape[1]), axis=1)
    groups = move_groups(counts)
    restore = None
    if len(first) != len(labels) or len(groups) > 1:
        inverse = np.argsort(np.concatenate([ids for ids, _ in groups]))
        restore = inverse[labels].astype(np.int32)
    return distinct, groups, restore


_REDUCTION_SUBLANES = 8  # _fold_position_rows contracts one TPU sublane group.


def move_groups(supports):
    """Partition the move list into at most two shapes for the delta kernel.

    The position reduction folds groups of eight sublanes. An identity
    action still needs a masked group, since its score/route can win.
    """
    tile = _REDUCTION_SUBLANES
    widths = ((np.maximum(np.asarray(supports, dtype=np.int64), 1) + tile - 1) // tile) * tile
    order = np.argsort(widths, kind='stable')
    ordered = widths[order]
    split_points = np.arange(len(widths))
    cost = (split_points * np.r_[0, ordered[:-1]]
            + (len(widths) - split_points) * ordered[-1])
    split = int(cost.argmin())
    ids = (order[:split], order[split:]) if split else (split_points,)
    return tuple((group, int(widths[group].max())) for group in ids)


def _reference_layout(generators, fixed, equal=()):
    """Minimize physical correction lanes over identity and generator bases.

    For a reference p and action g, g[p^-1] differs from the identity
    precisely where the rows g and p differ, up to permutation. The same
    holds on the invariant quotient. Compare the *padded* buckets, retaining
    identity on ties. Each occupied action needs at least one 8-lane group.
    """
    rows, first, labels = _corrections(generators, fixed, equal)
    reference = None
    groups = move_groups(np.count_nonzero(rows != np.arange(rows.shape[1]), axis=1))
    best = sum(len(ids) * width for ids, width in groups)
    for action, row in zip(first, rows, strict=True):
        if best == len(rows) * _REDUCTION_SUBLANES:
            break
        relative = move_groups(np.count_nonzero(rows != row, axis=1))
        work = sum(len(ids) * width for ids, width in relative)
        if work < best:
            reference, best, groups = action, work, relative
    reorder = len(first) != len(labels) or len(groups) > 1
    return len(rows), best, reorder, reference


_CLASS_LANES = 128  # last dimension of the uint32 S2 gather


def _orbit_column_map(orbits, goal):
    """Compress a byte label to one TPU lane without changing any hash word.

    Map low labels to themselves, high labels to their low bits XOR m.
    Each half is injective. A cross-half pair can collide only at m = lo
    XOR (hi - 128). Exclude these differences *within each position orbit*.
    The checked root and permutations preserve those alphabets at all depths.
    """
    if int(goal.max()) < _CLASS_LANES:
        return None  # already one bank, keep the ordinary input contract
    forbidden = np.zeros(_CLASS_LANES, dtype=bool)
    for orbit in orbits:
        alphabet = np.unique(goal[list(orbit)])
        if alphabet.size > _CLASS_LANES:
            return None
        low = alphabet[alphabet < _CLASS_LANES]
        high = alphabet[alphabet >= _CLASS_LANES] - _CLASS_LANES
        forbidden[np.bitwise_xor.outer(low, high)] = True
    allowed = np.flatnonzero(~forbidden)
    # Zero eliminates the XOR and select. Other admissible masks use the
    # same instructions, so take the first in the natural byte order.
    return int(allowed[0]) if allowed.size else None


@dataclass(frozen=True)
class GraphStructure:
    orbits: tuple[tuple[int, ...], ...]
    supports: tuple[int, ...]
    effective_actions: int
    state_upper_bound: int
    delta_positions: int
    delta_bytes: int
    reorder: bool
    fixed_positions: tuple[int, ...] = ()
    equal_positions: tuple[tuple[int, ...], ...] = ()
    fold_equal: bool = False
    reference_move: int | None = None
    s2_high_xor: int | None = None

    def check_start(self, start, goal):
        for orbit in self.orbits:
            index = list(orbit)
            if not np.array_equal(np.sort(start[index]), np.sort(goal[index])):
                raise ValueError(f'start cannot reach the goal: label multiset differs in orbit {orbit}')

        for group in self.equal_positions:
            if not np.all(start[list(group)] == start[group[0]]):
                raise ValueError(f'start cannot reach the goal: positions must agree in {group}')

    def s2_positions(self, state_width, parents, window, *, window_scorer=True, rings=None):
        """Return dense and sparse position counts for the real producer calls.

        A Q window computes every physical slot, including a padded tail.
        Scalar-child scoring runs S2 once for each actual ring and fills
        spare consumer slots by reusing the last result. Only the Q path
        can share a partial parent tile across rings.
        """
        logical = window if rings is None else rings
        per_call = window if window_scorer else 1
        launches = (logical + per_call - 1) // per_call
        rows = parents * per_call
        padded = (rows + 127) // 128 * 128
        return (launches * rows * len(self.supports) * state_width,
                launches * padded * (state_width + self.delta_positions))


def analyse_permutations(generators, goal, *, state_width):
    """Accept validated logical permutations, before extending them with identity padding."""
    n = len(goal)
    unvisited = set(range(n))
    orbits, fixed = [], []
    upper = 1
    equal = _position_classes(generators, goal)
    reps = _representatives(n, equal)
    counted = set()
    while unvisited:
        seed = min(unvisited)
        unvisited.remove(seed)
        orbit = [seed]
        for position in orbit:
            for i in generators[:, position].tolist():
                if i in unvisited:
                    unvisited.remove(i)
                    orbit.append(i)
        orbit.sort()
        orbits.append(tuple(orbit))
        # Each image is a whole orbit of the quotient action. Coincident
        # image orbits contribute only once, even across disjoint copies.
        projected = tuple(sorted(set(reps[orbit].tolist())))
        counts = Counter(goal[list(projected)].tolist())
        if projected not in counted:
            counted.add(projected)
            ways = factorial(len(projected))
            for count in counts.values():
                ways //= factorial(count)
            upper *= ways
        if len(counts) == 1 and len(orbit) > 1:
            # A singleton already maps to itself in all permutations.
            fixed.extend(orbit)
    # Products of orbit multinomials are upper bounds. A generator may
    # couple different orbits, so this does not decide reachability.
    supports = tuple(map(int, np.count_nonzero(generators != np.arange(n), axis=1)))
    effective, deltas, reorder, reference = _reference_layout(generators, fixed)
    fold_equal = False
    if equal:
        projected, work, order, base = _reference_layout(generators, fixed, equal)
        # Only pay for the representative comparison mask when an actual
        # group of padded correction lanes disappears.
        if work < deltas:
            effective, deltas, reorder, reference = projected, work, order, base
            fold_equal = True
    high_xor = _orbit_column_map(orbits, goal)
    classes = (_CLASS_LANES if high_xor is not None else
               (int(goal.max()) // _CLASS_LANES + 1) * _CLASS_LANES)
    # uint32 Hash128 keys plus source and goal-change words, optional
    # restoration of the original move order, and the uint8 padded goal.
    size = (state_width + deltas) * classes * 4 * 4 + deltas * 8 + state_width
    if reorder:
        size += len(generators) * np.dtype(np.int32).itemsize
    if fold_equal:
        size += state_width  # One byte of comparison mask per physical position.
    return GraphStructure(tuple(orbits), supports, effective, upper, deltas, size,
                          reorder, tuple(fixed), equal, fold_equal, reference, high_xor)
