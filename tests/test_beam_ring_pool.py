from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep

import pytest

from tpu_beam_search.beam_ring_pool import (
    BoundedRingPool,
    RingPhase,
    RingPoolFullError,
    RingPoolStoppedError,
)


def test_pool_bounds_producers_consumes_fifo_and_reuses_generations():
    started = [Event(), Event()]
    release = Event()
    consumed = []
    ready = []

    def produce(value):
        started[value].set()
        assert release.wait(5)
        return ("payload", value)

    pool = BoundedRingPool(2, wait_until_ready=ready.append)
    try:
        ticket0 = pool.submit(0, produce, 0)
        ticket1 = pool.submit(1, produce, 1)
        assert started[0].wait(2)
        assert started[1].wait(2)
        with pytest.raises(RingPoolFullError):
            pool.submit(2, produce, 0)

        release.set()
        result0 = pool.consume_next(
            lambda ticket, payload: consumed.append((ticket.ring_id, payload[1]))
            or ("consumer", ticket.ring_id))
        ticket2 = pool.submit(2, produce, 0)
        result1 = pool.consume_next(
            lambda ticket, payload: consumed.append((ticket.ring_id, payload[1]))
            or ("consumer", ticket.ring_id))
        result2 = pool.consume_next(
            lambda ticket, payload: consumed.append((ticket.ring_id, payload[1]))
            or ("consumer", ticket.ring_id))

        assert (ticket0.slot_id, ticket0.generation) == (0, 0)
        assert (ticket1.slot_id, ticket1.generation) == (1, 0)
        assert (ticket2.slot_id, ticket2.generation) == (0, 1)
        assert [result0[0].ring_id, result1[0].ring_id, result2[0].ring_id] == [0, 1, 2]
        assert consumed == [(0, 0), (1, 1), (2, 0)]
        assert Counter(ready) == Counter([
            ("payload", 0), ("consumer", 0),
            ("payload", 1), ("consumer", 1),
            ("payload", 0), ("consumer", 2),
        ])
    finally:
        release.set()
        pool.close()


def test_later_ring_becomes_ready_before_a_slow_head_is_consumed():
    release_head = Event()
    head_started = Event()
    pool = BoundedRingPool(2, wait_until_ready=lambda _value: None)

    def slow_head():
        head_started.set()
        assert release_head.wait(5)
        return "ring-zero"

    try:
        pool.submit(0, slow_head)
        pool.submit(1, lambda: "ring-one")
        assert head_started.wait(2)
        deadline = monotonic() + 3
        while pool.snapshot()[1].phase.value != "ready" and monotonic() < deadline:
            sleep(0.005)

        snapshot = pool.snapshot()
        assert snapshot[0].phase is RingPhase.PRODUCING
        assert snapshot[1].phase.value == "ready"
        release_head.set()
        consumed = []
        pool.consume_next(lambda ticket, payload: consumed.append((ticket.ring_id, payload)))
        pool.consume_next(lambda ticket, payload: consumed.append((ticket.ring_id, payload)))
        assert consumed == [(0, "ring-zero"), (1, "ring-one")]
    finally:
        release_head.set()
        pool.close()


def test_slot_stays_owned_until_consumer_readiness_barrier_finishes():
    consumer_waiting = Event()
    release_consumer = Event()
    consumed = []

    def wait_until_ready(value):
        if value == "consumer-completion":
            consumer_waiting.set()
            assert release_consumer.wait(5)

    pool = BoundedRingPool(1, wait_until_ready=wait_until_ready)
    pool.submit(0, lambda: "ring-zero")

    def consume():
        consumed.append(pool.consume_next(
            lambda ticket, payload: "consumer-completion"))

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(consume)
        assert consumer_waiting.wait(2)
        snapshot = pool.snapshot()
        assert snapshot[0].phase is RingPhase.CONSUMING
        with pytest.raises(RingPoolFullError):
            pool.submit(1, lambda: "ring-one")
        release_consumer.set()
        future.result(timeout=5)

    reused = pool.submit(1, lambda: "ring-one")
    assert (reused.slot_id, reused.generation) == (0, 1)
    pool.close()
    assert consumed[0][0].ring_id == 0


def test_ring_ids_must_be_contiguous_and_stop_blocks_new_producers():
    ready = []
    started = Event()
    pool = BoundedRingPool(2, wait_until_ready=ready.append)
    with pytest.raises(ValueError, match="contiguous"):
        pool.submit(1, lambda: "wrong-ring")

    pool.submit(0, lambda: (started.set(), "ring-zero")[1])
    assert started.wait(2)
    pool.stop_admission()
    with pytest.raises(RingPoolStoppedError):
        pool.submit(1, lambda: "ring-one")

    pool.close()
    assert ready == ["ring-zero"]
    assert all(slot.phase is RingPhase.FREE for slot in pool.snapshot())


def test_producer_failure_stops_admission_and_is_reported_in_source_order():
    pool = BoundedRingPool(2, wait_until_ready=lambda _value: None)

    def fail():
        raise LookupError("producer failed")

    pool.submit(0, fail)
    with pytest.raises(LookupError, match="producer failed"):
        pool.consume_next(lambda _ticket, payload: payload)
    with pytest.raises(RingPoolStoppedError):
        pool.submit(1, lambda: "must-not-start")

    pool.close()
    assert all(slot.phase is RingPhase.FREE for slot in pool.snapshot())


def test_later_producer_failure_stops_refill_while_head_ring_finishes():
    failed_producer = Event()
    pool = BoundedRingPool(3, wait_until_ready=lambda _value: None)

    def produce_head():
        assert failed_producer.wait(5)
        return "ring-zero"

    def fail_later():
        failed_producer.set()
        raise LookupError("ring one failed")

    try:
        pool.submit(0, produce_head)
        pool.submit(1, fail_later)
        deadline = monotonic() + 3
        while pool.snapshot()[1].phase.value != "failed" and monotonic() < deadline:
            sleep(0.005)
        assert pool.snapshot()[1].phase.value == "failed"
        with pytest.raises(RingPoolStoppedError):
            pool.submit(2, lambda: "must-not-start")

        ticket, result = pool.consume_next(
            lambda ring, payload: (ring.ring_id, payload))
        assert (ticket.ring_id, result) == (0, (0, "ring-zero"))
        with pytest.raises(LookupError, match="ring one failed"):
            pool.consume_next(lambda _ticket, payload: payload)
    finally:
        try:
            pool.close()
        except LookupError:
            pass


