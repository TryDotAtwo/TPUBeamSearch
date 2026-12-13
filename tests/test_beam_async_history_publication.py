"""Bounded speculative depth execution must not publish unchecked history."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_publication import PublishedBeamDepth
from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore


def _states(*, rank1_parent=0):
    result = []
    for rank in range(2):
        history = np.zeros((1, 5, 128), np.uint32)
        history[0, :, 0] = [rank1_parent if rank else 0, 0,
                            (rank << 16) | (rank + 1), 0, 1]
        zero = jnp.zeros((1, 128), jnp.uint32)
        result.append(FinalMaterializationState(
            jnp.full((128, 160), rank + 1, jnp.uint8), jnp.asarray(history),
            zero, jnp.zeros((2, 128), jnp.uint32), zero,
            jnp.zeros((2, 128), jnp.uint32), zero))
    return tuple(result)


def _root():
    return PublishedBeamDepth(0, tuple(jnp.zeros((128, 160), jnp.uint8) for _ in range(2)),
                              (1, 1), RankHistoryStore(world_size=2))


def test_history_staging_can_overlap_next_private_depth(monkeypatch):
    import tpu_beam_search.beam_final_publication as publication

    gate, started = Event(), Event()
    real_commit = publication.commit_final_publication

    def slow_commit(*args, **kwargs):
        started.set()
        assert gate.wait(10), 'test did not release history worker'
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(publication, 'commit_final_publication', slow_commit)
    root = _root()
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            first = publication.submit_final_epoch_states(
                root, states_by_rank=_states(), target_counts=np.array([1, 1], np.uint32),
                move_count=4, executor=executor, interpret=True)
            assert started.wait(10)
            # The candidate frontier and counts can feed another private depth
            # while its host history is still deliberately blocked.
            assert first.depth == 1 and first.counts == (1, 1)
            assert not first.future.done()
            second = publication.submit_final_epoch_states(
                first, states_by_rank=_states(), target_counts=np.array([1, 1], np.uint32),
                move_count=4, executor=executor, interpret=True)
            assert second.depth == 2 and not second.future.done()
        finally:
            gate.set()
        result = publication.resolve_final_publication(second)
    assert result.depth == 2
    assert result.history.read_entry(1, 0, 0) == HistoryEntry(0, (1 << 16) | 2)
    assert result.history.read_entry(0, 1, 0) == HistoryEntry(0, 1)
    with pytest.raises(IndexError):
        root.history.read_entry(0, 0, 0)


def test_invalid_previous_history_cancels_speculative_publication():
    from tpu_beam_search.beam_final_publication import (
        resolve_final_publication, submit_final_epoch_states,
    )

    root = _root()
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = submit_final_epoch_states(
            root, states_by_rank=_states(rank1_parent=1),
            target_counts=np.array([1, 1], np.uint32), move_count=4,
            executor=executor, interpret=True)
        second = submit_final_epoch_states(
            first, states_by_rank=_states(), target_counts=np.array([1, 1], np.uint32),
            move_count=4, executor=executor, interpret=True)
        with pytest.raises(ValueError, match='previous logical frontier'):
            resolve_final_publication(second)
    assert root.depth == 0 and root.counts == (1, 1)
    with pytest.raises(IndexError):
        root.history.read_entry(1, 0, 0)
