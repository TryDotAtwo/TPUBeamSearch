import jax.numpy as jnp
import pytest

from tpu_beam_search.beam_candidate_outer_ring import (
    CandidateOuterRingPool,
    FREE,
    READY_FOR_STREAM3,
    STREAM1_RUNNING,
    STREAM3_RUNNING,
)
from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
from tpu_beam_search.beam_stream2_batch import Stream2Batch


def _ring(capacity=128):
    return CandidateRingBatch(
        Stream2Batch(
            jnp.zeros((8, capacity), jnp.uint32),
            jnp.zeros((1, capacity), jnp.uint32),
            jnp.asarray([capacity], jnp.uint32),
            jnp.zeros((2, 128), jnp.uint32),
            jnp.zeros((1, capacity), jnp.uint32),
            jnp.zeros((4, capacity), jnp.uint32),
            jnp.zeros((1, capacity), jnp.uint32),
        ),
        jnp.ones((1, capacity), jnp.uint32),
        jnp.zeros((1, 128), jnp.uint32),
        jnp.zeros((2, 128), jnp.uint32),
    )


class _PendingResult:
    def __init__(self):
        self.ready = False

    def is_ready(self):
        return self.ready

    def block_until_ready(self):
        self.ready = True
        return self


def test_ring_count_tracks_independent_epochs_and_consumer_gated_reuse():
    pool = CandidateOuterRingPool(ring_count=2, candidate_capacity=128)

    assert pool.begin_production(epoch=0) == 0
    assert pool.snapshot() == ((0, STREAM1_RUNNING), (None, FREE))
    pool.publish_ready(epoch=0, ring=_ring())
    ring0 = pool.begin_stream3(epoch=0)
    assert ring0.batch.words.shape == (8, 128)
    assert pool.snapshot() == ((0, STREAM3_RUNNING), (None, FREE))

    assert pool.begin_production(epoch=1) == 1
    pool.publish_ready(epoch=1, ring=_ring())
    assert pool.snapshot() == ((0, STREAM3_RUNNING), (1, READY_FOR_STREAM3))

    with pytest.raises(RuntimeError, match='still owned'):
        pool.begin_production(epoch=2)

    pool.release_after_consumer(epoch=0, completion=(jnp.zeros((1,)), jnp.zeros((1,))))
    assert pool.snapshot() == ((0, FREE), (1, READY_FOR_STREAM3))
    assert pool.begin_production(epoch=2) == 0


def test_outer_ring_rejects_early_or_stale_transitions():
    pool = CandidateOuterRingPool(ring_count=1, candidate_capacity=128)

    with pytest.raises(RuntimeError, match='does not own'):
        pool.begin_stream3(epoch=0)
    pool.begin_production(epoch=0)
    with pytest.raises(RuntimeError, match='not ready'):
        pool.begin_stream3(epoch=0)
    pool.publish_ready(epoch=0, ring=_ring())
    with pytest.raises(RuntimeError, match='not being produced'):
        pool.publish_ready(epoch=0, ring=_ring())
    with pytest.raises(RuntimeError, match='no active'):
        pool.release_after_consumer(epoch=0, completion=jnp.zeros((1,)))

    pool.begin_stream3(epoch=0)
    with pytest.raises(ValueError, match='async result arrays'):
        pool.release_after_consumer(epoch=0, completion=())
    pool.release_after_consumer(epoch=0, completion=jnp.zeros((1,)))
    assert pool.snapshot() == ((0, FREE),)


def test_outer_ring_rejects_wrong_capacity_before_ready():
    pool = CandidateOuterRingPool(ring_count=1, candidate_capacity=256)
    pool.begin_production(epoch=0)
    with pytest.raises(ValueError, match='does not match'):
        pool.publish_ready(epoch=0, ring=_ring(capacity=128))
    assert pool.snapshot() == ((0, STREAM1_RUNNING),)


def test_ring_reference_is_retained_until_async_consumer_result_is_ready():
    pool = CandidateOuterRingPool(ring_count=1, candidate_capacity=128)
    pool.begin_production(epoch=0)
    pool.publish_ready(epoch=0, ring=_ring())
    pool.begin_stream3(epoch=0)
    pending = _PendingResult()
    pool.release_after_consumer(epoch=0, completion=(pending,))

    assert pool.snapshot() == ((0, STREAM3_RUNNING),)
    with pytest.raises(RuntimeError, match='still owned'):
        pool.begin_production(epoch=1)

    pending.ready = True
    assert pool.reap_completed() == (0,)
    assert pool.begin_production(epoch=1) == 0


def test_ring_wrap_waits_on_consumer_completion_without_reading_candidate_data():
    pool = CandidateOuterRingPool(ring_count=1, candidate_capacity=128)
    pool.begin_production(epoch=0)
    pool.publish_ready(epoch=0, ring=_ring())
    pool.begin_stream3(epoch=0)
    pending = _PendingResult()
    pool.release_after_consumer(epoch=0, completion=(pending,))

    assert pool.next_epoch == 1
    assert pool.wait_until_reusable(epoch=1) == 0
    assert pending.ready
    assert pool.snapshot() == ((0, FREE),)
    assert pool.begin_production(epoch=1) == 0


def test_failed_producer_releases_and_rewinds_the_reserved_ring():
    pool = CandidateOuterRingPool(ring_count=1, candidate_capacity=128)
    pool.begin_production(epoch=0)

    pool.abort_production(epoch=0)

    assert pool.next_epoch == 0
    assert pool.snapshot() == ((None, FREE),)
    assert pool.begin_production(epoch=0) == 0


def test_failed_stream3_start_releases_a_ready_ring_for_retry():
    pool = CandidateOuterRingPool(ring_count=1, candidate_capacity=128)
    pool.begin_production(epoch=0)
    pool.publish_ready(epoch=0, ring=_ring())

    pool.abort_ready(epoch=0)

    assert pool.next_epoch == 0
    assert pool.snapshot() == ((None, FREE),)
    assert pool.begin_production(epoch=0) == 0


def test_synchronous_consumer_failure_drains_and_rewinds_the_ring():
    pool = CandidateOuterRingPool(ring_count=1, candidate_capacity=128)
    pool.begin_production(epoch=0)
    pool.publish_ready(epoch=0, ring=_ring())
    pool.begin_stream3(epoch=0)

    pool.abort_stream3(epoch=0)

    assert pool.next_epoch == 0
    assert pool.snapshot() == ((None, FREE),)
    assert pool.begin_production(epoch=0) == 0


def test_async_completion_error_still_releases_consumer_owned_slot():
    class _FailedCompletion:
        def block_until_ready(self):
            raise RuntimeError('asynchronous TPU completion failed')

    pool = CandidateOuterRingPool(ring_count=1, candidate_capacity=128)
    pool.begin_production(epoch=0)
    pool.publish_ready(epoch=0, ring=_ring())
    pool.begin_stream3(epoch=0)

    with pytest.raises(RuntimeError, match='asynchronous TPU completion failed'):
        pool.abort_stream3(epoch=0, completion=(_FailedCompletion(),))

    assert pool.next_epoch == 0
    assert pool.snapshot() == ((None, FREE),)
    assert pool.begin_production(epoch=0) == 0
