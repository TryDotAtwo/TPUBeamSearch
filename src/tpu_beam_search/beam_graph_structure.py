"""Permutation invariants for admission and exact S2 work accounting."""
from collections import Counter
from dataclasses import dataclass
from math import factorial

import numpy as np


def correction_groups(generators, fixed_positions=()):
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
    # First-occurrence order avoids introducing a gather for an identity map.
    names, first, labels = {}, [], []
    for i, row in enumerate(rows):
        label = names.setdefault(row.tobytes(), len(names))
        if label == len(first):
            first.append(i)
        labels.append(label)
    distinct = rows[first]
    counts = np.count_nonzero(distinct != np.arange(rows.shape[1]), axis=1)
    groups = move_groups(counts)
    restore = None
    if len(first) != len(rows) or len(groups) > 1:
        inverse = np.argsort(np.concatenate([ids for ids, _ in groups]))
        restore = inverse[labels].astype(np.int32)
    return distinct, groups, restore


def move_groups(supports):
    """Partition the move list into at most two shapes for the delta kernel.

    The position reduction folds groups of eight sublanes. An identity
    action still needs a masked group, since its score/route can win.
    """
    widths = ((np.maximum(np.asarray(supports, dtype=np.int64), 1) + 7) // 8) * 8
    order = np.argsort(widths, kind='stable')
    ordered = widths[order]
    split_points = np.arange(len(widths))
    cost = (split_points * np.r_[0, ordered[:-1]]
            + (len(widths) - split_points) * ordered[-1])
    split = int(cost.argmin())
    ids = (order[:split], order[split:]) if split else (split_points,)
    return tuple((group, int(widths[group].max())) for group in ids)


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

    def check_start(self, start, goal):
        for orbit in self.orbits:
            index = list(orbit)
            if not np.array_equal(np.sort(start[index]), np.sort(goal[index])):
                raise ValueError(f'start cannot reach the goal: label multiset differs in orbit {orbit}')

    def s2_positions(self, state_width, parents, window):
        # The scheduler can combine partial 128-parent groups across a window.
        # Dense S2 processes one position per physical child. Sparse S2 reads
        # the full parent once and a padded correction for every action.
        padded = (parents * window + 127) // 128 * 128
        return (parents * window * len(self.supports) * state_width,
                padded * (state_width + self.delta_positions))


def analyse_permutations(generators, goal, *, state_width):
    """Accept validated logical permutations, before extending them with identity padding."""
    n = len(goal)
    unvisited = set(range(n))
    orbits, fixed = [], []
    upper = 1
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
        counts = Counter(goal[orbit].tolist())
        ways = factorial(len(orbit))
        for count in counts.values():
            ways //= factorial(count)
        upper *= ways
        if ways == 1 and len(orbit) > 1:
            # A singleton already maps to itself in all permutations.
            fixed.extend(orbit)
    # Products of orbit multinomials are upper bounds. A generator may
    # couple different orbits, so this does not decide reachability.
    supports = tuple(map(int, np.count_nonzero(generators != np.arange(n), axis=1)))
    distinct, groups, restore = correction_groups(generators, fixed)
    deltas = sum(len(ids) * width for ids, width in groups)
    classes = ((int(goal.max()) + 1 + 127) // 128) * 128
    # uint32 Hash128 keys plus source and goal-change words, optional
    # restoration of the original move order, and the uint8 padded goal.
    size = (state_width + deltas) * classes * 4 * 4 + deltas * 8 + state_width
    if restore is not None:
        size += restore.nbytes
    return GraphStructure(tuple(orbits), supports, len(distinct), upper, deltas, size,
                          restore is not None, tuple(fixed))
