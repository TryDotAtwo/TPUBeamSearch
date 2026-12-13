"""Decode a K1/K2 hit and verify the complete path against the actual goal."""
from dataclasses import dataclass

import numpy as np

from .beam_history import HistoryEntry, reconstruct_history


class TouchHashCollision(ValueError):
    """A Hash128 K1 match did not replay to the actual goal."""


@dataclass(frozen=True)
class ReplayedTouchSolution:
    moves: tuple[int, ...]
    origin_rank: int
    origin_parent: int


def replay_touch_record(record, *, depth, history, initial_parents, initial_counts,
                        generators, central, zobrist, neighborhood, suffixes=None):
    """Reconstruct beam prefix, K2 suffix and K1 suffix; reject false hits.

    The record stores the hash after its K2 suffix. K1's host map supplies the
    remaining inverse-neighborhood path. Hash membership alone never certifies
    a solution: recompute the hash and replay the complete path to `central`.
    """
    record, parents, gen, goal, table = map(np.asarray,
        (record, initial_parents, generators, central, zobrist))
    if (record.shape != (10,) or record.dtype != np.uint32 or type(depth) is not int
            or depth <= 0 or int(record[8]) != depth or int(record[6]) != 0
            or parents.ndim != 3 or parents.dtype != np.uint8 or gen.ndim != 2
            or gen.dtype != np.int32 or gen.shape[1] != parents.shape[2]
            or goal.shape != (parents.shape[2],) or goal.dtype != np.uint8
            or len(initial_counts) != parents.shape[0] or table.ndim != 2
            or table.shape[0] != 4 or table.shape[1] % parents.shape[2]
            or table.dtype != np.uint32):
        raise ValueError('invalid touch record or search geometry')
    suffix_id = int(record[9])
    if suffixes is None:
        if suffix_id != 0:
            raise ValueError('suffix ID requires a K2 table')
        k2_moves = ()
    else:
        if (not 0 <= suffix_id < suffixes.count or suffixes.move_count != gen.shape[0]
                or suffixes.words.shape[0] != 3):
            raise ValueError('invalid K2 suffix ID or table')
        packed = int(suffixes.words[0, suffix_id]) | (int(suffixes.words[1, suffix_id]) << 32)
        length = int(suffixes.words[2, suffix_id])
        if length > suffixes.radius or length > 3 or (suffix_id == 0 and length != 0):
            raise ValueError('invalid K2 suffix length')
        bits_per_move = suffixes.bits_per_move
        move_mask = (1 << bits_per_move) - 1
        k2_moves = tuple((packed >> (bits_per_move * i)) & move_mask for i in range(length))
        if any(move >= gen.shape[0] for move in k2_moves):
            raise ValueError('invalid K2 suffix move')
    cursor = HistoryEntry(int(record[4]) | (int(record[5]) << 32), int(record[7]))
    path = reconstruct_history(cursor, depth=depth, world_size=parents.shape[0],
                               move_count=gen.shape[0], read_entry=history.read_entry)
    for remaining in range(depth, 1, -1):
        cursor = history.read_entry(cursor.route_packed >> 16, remaining - 2, cursor.parent_idx)
    rank, parent = cursor.route_packed >> 16, cursor.parent_idx
    if rank >= len(initial_counts) or parent >= int(initial_counts[rank]) or parent >= parents.shape[1]:
        raise ValueError('touch solution origin exceeds the initial frontier')
    state = parents[rank, parent].copy()
    for move in (*path.moves, *k2_moves):
        state = state[gen[move]]
    classes = table.shape[1] // len(goal)
    if not classes or np.any(state >= classes):
        raise ValueError('touch state exceeds hash table classes')
    key = tuple(map(int, np.bitwise_xor.reduce(table[:, np.arange(len(goal)) * classes + state], axis=1)))
    if key != tuple(map(int, record[:4])):
        raise ValueError('touch hash does not match the projected state')
    if neighborhood is None:
        if not np.array_equal(state, goal):
            raise ValueError('touch solution replay did not reach the exact goal')
        return ReplayedTouchSolution((*path.moves, *k2_moves), rank, parent)
    if key not in neighborhood.suffix_by_hash:
        raise ValueError('touch hash does not match the K1 neighborhood')
    k1_moves = tuple(neighborhood.suffix_by_hash[key])
    for move in k1_moves:
        if not 0 <= move < gen.shape[0]:
            raise ValueError('invalid K1 suffix move')
        state = state[gen[move]]
    if not np.array_equal(state, goal):
        raise TouchHashCollision('touch solution replay did not reach the goal')
    return ReplayedTouchSolution((*path.moves, *k2_moves, *k1_moves), rank, parent)
