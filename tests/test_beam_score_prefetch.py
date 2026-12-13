"""Speculative score groups must preserve live admission and error boundaries."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest


class State(NamedTuple):
    seen: jax.Array
    error: jax.Array


@pytest.mark.parametrize(('capacity', 'count', 'active_rings', 'fail_ring'), [
    (10, 10, 5, -1),  # full final group is padded
    (7, 7, 4, -1),    # both last ring and final score group are padded
    (10, 5, 3, -1),   # live boundary inside a group
    (10, 0, 5, -1),   # empty rank still executes agreed rings
    (10, 10, 5, 1),   # a failure prevents all later rings being published
])
@pytest.mark.parametrize('in_transport', [False, True])
def test_prefetched_scores_preserve_order_and_failure(capacity, count, active_rings, fail_ring, in_transport):
    from tpu_beam_search.beam_fixed_score_depth import _scan_prefetched_ring_scores

    parents = jnp.arange(1, capacity + 1, dtype=jnp.uint8)[:, None]
    initial = State(jnp.zeros(((capacity + 1) // 2 * 2,), jnp.uint32), jnp.uint32(0))
    count_array = jnp.array([count], jnp.uint32)

    def score(chunk, generators, weights):
        return jnp.zeros((4, 1, 128), jnp.uint32).at[:, 0, 0].set(chunk[:, 0])

    def active(state, index):
        return (index < active_rings) & (state.error == 0)

    def admit(state, scores, index, work_fn=None, work_value=None):
        offsets = index * 2 + jnp.arange(2, dtype=jnp.uint32)
        live = offsets < count_array[0]
        values = jnp.where(live, scores[:, 0, 0], jnp.uint32(0))
        seen = jax.lax.dynamic_update_slice_in_dim(state.seen, values, index * 2, axis=0)
        error = jnp.maximum(state.error, (index == fail_ring).astype(jnp.uint32))
        # A failed reserve can reject the ring before the peer producer runs;
        # it returns the original private payload instead of the next one.
        work_result = (jax.lax.cond(index == fail_ring, lambda _: work_value,
                                   lambda _: work_fn(work_value), None)
                       if work_fn is not None else None)
        return State(seen, error), work_result

    result = jax.jit(lambda: _scan_prefetched_ring_scores(initial, parents, None, None,
        count_array, parent_batch=1, inference_batch=4, slot_count=2, score_capacity=128,
        score_batch_fn=score, is_active=active, admit_ring=admit,
        prefetch_in_transport=in_transport))()
    expected = np.zeros(result.seen.shape, np.uint32)
    admitted = min(capacity, active_rings * 2, (fail_ring + 1) * 2 if fail_ring >= 0 else capacity)
    expected[:min(count, admitted)] = np.arange(1, min(count, admitted) + 1)
    np.testing.assert_array_equal(result.seen, expected)
    assert int(result.error) == (fail_ring >= 0 and fail_ring < active_rings)


def test_score_prefetch_rejects_unaligned_groups():
    from tpu_beam_search.beam_fixed_score_depth import _scan_prefetched_ring_scores

    with pytest.raises(ValueError, match='aligned'):
        _scan_prefetched_ring_scores(None, jnp.zeros((6, 1), jnp.uint8), None, None,
            jnp.array([6], jnp.uint32), parent_batch=1, inference_batch=3, slot_count=2,
            score_capacity=128, score_batch_fn=lambda *x: None,
            is_active=lambda *x: True, admit_ring=lambda *x: None)


@pytest.mark.parametrize(('capacity', 'count', 'active_rings', 'fail_ring'), [
    (10, 10, 5, -1), (7, 7, 4, -1), (10, 5, 3, -1),
    (10, 0, 5, -1), (10, 10, 5, 1),
])
def test_s2_prefetch_reuses_private_next_ring_only_after_admission(capacity, count,
                                                               active_rings, fail_ring):
    from tpu_beam_search.beam_fixed_score_depth import _scan_prefetched_ring_scores
    parents = jnp.arange(1, capacity + 1, dtype=jnp.uint8)[:, None]
    initial = State(jnp.zeros(((capacity + 1) // 2 * 2,), jnp.uint32), jnp.uint32(0))
    count_array = jnp.array([count], jnp.uint32)

    def score(chunk, generators, weights):
        return jnp.zeros((4, 1, 128), jnp.uint32).at[:, 0, 0].set(chunk[:, 0])

    def active(state, index):
        return (index < active_rings) & (state.error == 0)

    def prepare(index, scores):
        # Ring ID makes stale cache reuse observable, even when scores repeat.
        return scores[:, 0, 0] + 100 * index

    def admit(state, scores, index, work_fn=None, work_value=None, prebuilt_batches=None):
        offsets = index * 2 + jnp.arange(2, dtype=jnp.uint32)
        live = offsets < count_array[0]
        values = jnp.where(live, prebuilt_batches - 100 * index, jnp.uint32(0))
        seen = jax.lax.dynamic_update_slice_in_dim(state.seen, values, index * 2, axis=0)
        error = jnp.maximum(state.error, (index == fail_ring).astype(jnp.uint32))
        work_result = (jax.lax.cond(index == fail_ring, lambda _: work_value,
                                   lambda _: work_fn(work_value), None)
                       if work_fn is not None else None)
        return State(seen, error), work_result

    result = jax.jit(lambda: _scan_prefetched_ring_scores(initial, parents, None, None,
        count_array, parent_batch=1, inference_batch=4, slot_count=2, score_capacity=128,
        score_batch_fn=score, is_active=active, admit_ring=admit,
        prefetch_in_transport=True, prepare_ring_fn=prepare))()
    expected = np.zeros(result.seen.shape, np.uint32)
    admitted = min(capacity, active_rings * 2, (fail_ring + 1) * 2 if fail_ring >= 0 else capacity)
    expected[:min(count, admitted)] = np.arange(1, min(count, admitted) + 1)
    np.testing.assert_array_equal(result.seen, expected)
    assert int(result.error) == (fail_ring >= 0 and fail_ring < active_rings)


@pytest.mark.parametrize(('ready_rings', 'fail_ring'), [(1, -1), (3, -1), (3, 1)])
def test_s2_ready_ring_queue_preserves_order_and_discards_failed_lookahead(ready_rings, fail_ring):
    from tpu_beam_search.beam_fixed_score_depth import _scan_prefetched_ring_scores

    parents = jnp.arange(1, 9, dtype=jnp.uint8)[:, None]
    initial = State(jnp.zeros((8,), jnp.uint32), jnp.uint32(0))
    parent_count = jnp.asarray([8], jnp.uint32)

    def score(chunk, generators, weights):
        return jnp.zeros((4, 1, 128), jnp.uint32).at[:, 0, 0].set(chunk[:, 0])

    def prepare(index, ring_scores):
        return ring_scores[:, 0, 0] + index * jnp.uint32(100)

    def active(state, index):
        return (index < 4) & (state.error == 0)

    def admit(state, ring_scores, index, *, work_fn, work_value, prebuilt_batches):
        values = prebuilt_batches - index * jnp.uint32(100)
        seen = jax.lax.dynamic_update_slice_in_dim(state.seen, values, index * 2, axis=0)
        error = jnp.maximum(state.error, (index == fail_ring).astype(jnp.uint32))
        next_value = jax.lax.cond(index == fail_ring, lambda _: work_value,
                                  lambda _: work_fn(work_value), None)
        return State(seen, error), next_value

    result = jax.jit(lambda: _scan_prefetched_ring_scores(initial, parents, None, None,
        parent_count, parent_batch=1, inference_batch=4, slot_count=2, score_capacity=128,
        score_batch_fn=score, is_active=active, admit_ring=admit,
        prefetch_in_transport=True, prepare_ring_fn=prepare,
        ready_ring_count=ready_rings))()

    expected = np.zeros((8,), np.uint32)
    admitted_rings = 4 if fail_ring < 0 else fail_ring + 1
    expected[:admitted_rings * 2] = np.arange(1, admitted_rings * 2 + 1)
    np.testing.assert_array_equal(result.seen, expected)
    assert int(result.error) == (fail_ring >= 0)
