"""Exact host-side replay for a reconstructed solved move sequence."""
from typing import NamedTuple

import numpy as np

from .beam_types import _integer


class SolutionReplay(NamedTuple):
    final_state: tuple[int, ...]
    reached_goal: bool


def replay_move_sequence(initial_state, generators, moves, goal_state):
    """Apply moves with the same source-index permutation used by Stream2.

    For move ``m``, Stream2 forms ``child[p] = parent[generators[m, p]]``.
    This host-only check validates every generator as a permutation and compares
    the complete final byte state with ``goal_state``; hash equality is not used
    as a substitute for puzzle-state equality.
    """
    initial = np.asarray(initial_state)
    goal = np.asarray(goal_state)
    permutation = np.asarray(generators)
    if (initial.ndim != 1 or initial.size == 0 or initial.dtype != np.uint8
            or goal.shape != initial.shape or goal.dtype != np.uint8):
        raise ValueError('initial and goal states must be equal-width uint8 vectors')
    if (permutation.ndim != 2 or permutation.shape[1] != initial.size
            or not 1 <= permutation.shape[0] <= 256
            or permutation.dtype != np.int32):
        raise ValueError('generators must be int32 [move_count,state_width]')
    expected = np.broadcast_to(
        np.arange(initial.size, dtype=np.int32), permutation.shape)
    if not np.array_equal(np.sort(permutation, axis=1), expected):
        raise ValueError('each generator row must be a source-index permutation')
    try:
        move_sequence = tuple(moves)
    except TypeError as exc:
        raise ValueError('moves must be an iterable of integer move IDs') from exc

    state = initial.copy()
    for raw_move in move_sequence:
        move = _integer(raw_move, 0, permutation.shape[0] - 1)
        state = state[permutation[move]]
    return SolutionReplay(
        tuple(int(value) for value in state),
        bool(np.array_equal(state, goal)))
