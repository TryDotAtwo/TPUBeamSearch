"""Exercise the large TPU collection oracle with independently built history."""
from array import array
from types import SimpleNamespace

import numpy as np
import pytest

from tpu_beam_search.beam_history import RankHistoryStore
from validation.tpu_v5e4_collect_s2 import check_history_and_frontier
from validation.tpu_v5e4_collect_search import fixture


def test_replays_complete_two_layer_frontier_and_rejects_corruption():
    _, parents, generators, _, _, expected = fixture(16, 32)
    first = {}
    for rank in range(4):
        for parent in range(16):
            for move in range(2):
                state = parents[rank, parent, generators[move]]
                first.setdefault(bytes(state), (rank, parent, move))

    history = RankHistoryStore(world_size=4)
    frontiers, counts = [], []
    keys = list(first)
    for rank in range(4):
        selected = keys[rank::4]
        parents1 = array('Q', (first[key][1] for key in selected))
        routes1 = array('I', ((first[key][0] << 16) | first[key][2] for key in selected))
        parents2 = array('Q', range(len(selected)))
        routes2 = array('I', [rank << 16] * len(selected))  # identity move at layer two
        history._layers[rank] = [(parents1, routes1), (parents2, routes2)]
        frontiers.append(np.stack([np.frombuffer(key, np.uint8) for key in selected]))
        counts.append(len(selected))
    result = SimpleNamespace(published=SimpleNamespace(history=history, frontiers=frontiers), counts=counts)
    _, _, replayed = check_history_and_frontier(result, parents, generators, expected, 16)
    assert replayed == len(expected)

    frontiers[2][0, 0] ^= np.uint8(1)
    with pytest.raises(AssertionError):
        check_history_and_frontier(result, parents, generators, expected, 16)
