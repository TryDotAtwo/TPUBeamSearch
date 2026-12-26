"""Permutation invariants for admission and exact S2 work accounting."""
from collections import Counter
from dataclasses import dataclass
from math import factorial

import numpy as np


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
    orbits, active = [], []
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
        if ways > 1:
            active.extend(orbit)
    # Products of orbit multinomials are upper bounds. A generator may
    # couple different orbits, so this does not decide reachability.
    actions = len({tuple(row[active]) for row in generators})
    supports = tuple(map(int, np.count_nonzero(generators != np.arange(n), axis=1)))
    groups = move_groups(supports)
    deltas = sum(len(ids) * width for ids, width in groups)
    classes = ((int(goal.max()) + 1 + 127) // 128) * 128
    # uint32 Hash128 keys plus source and goal-change words, optional
    # restoration of the original move order, and the uint8 padded goal.
    size = (state_width + deltas) * classes * 4 * 4 + deltas * 8 + state_width
    if len(groups) > 1:
        size += len(supports) * 4
    return GraphStructure(tuple(orbits), supports, actions, upper, deltas, size, len(groups) > 1)
