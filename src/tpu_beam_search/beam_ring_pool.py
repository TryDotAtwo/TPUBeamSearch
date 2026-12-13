"""Bounded, source-ordered host ownership for reusable outer beam rings.

This module models the MultiGPUBeamSearch dispatcher boundary. Producers may
run concurrently, while consumers remain FIFO. TPU callers must provide a
``wait_until_ready`` callback that waits for device completion (for example,
by blocking on every JAX array leaf); it must not copy candidate arrays to the
host. This primitive is not wired into the fixed-depth search yet and does not
assert that the TPU runtime overlaps separate dispatches.
"""

from collections import deque
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from threading import Event, RLock
from typing import Callable


_UINT32_MAX = (1 << 32) - 1


class RingPoolError(RuntimeError):
    """Base class for bounded outer-ring scheduler errors."""


class RingPoolFullError(RingPoolError):
    """Raised when every physical ring slot is still owned."""


class RingPoolEmptyError(RingPoolError):
    """Raised when there is no submitted head ring to consume."""


class RingPoolStoppedError(RingPoolError):
    """Raised when admission has stopped or the pool has failed."""


class RingPhase(Enum):
    FREE = "free"
    PRODUCING = "producing"
    READY = "ready"
    CONSUMING = "consuming"
    FAILED = "failed"


@dataclass(frozen=True)
class RingTicket:
    """Stable logical ring identity and its current physical-slot generation."""

    ring_id: int
    slot_id: int
    generation: int


@dataclass(frozen=True)
class RingSlotSnapshot:
    slot_id: int
    phase: RingPhase
    ticket: RingTicket | None


@dataclass
class _RingSlot:
    slot_id: int
    phase: RingPhase = RingPhase.FREE
    ticket: RingTicket | None = None
    future: Future | None = None
    ready: Event = field(default_factory=Event)
    payload: object = None
    failure: BaseException | None = None


class BoundedRingPool:
    """Run a bounded producer pool and consume completed rings in source order.

    ``producer`` callbacks return opaque payloads, commonly device-resident
    arrays. ``wait_until_ready`` is called once for each producer payload and
    once for each consumer result. The latter barrier is what makes physical
    slot reuse safe. The callback is required so TPU users cannot accidentally
    rely on host-side Python function return as a device-completion event.

    A consumer that raises after dispatching device work must complete or drain
    that work before raising. Its slot remains owned after failure and is never
    reused.
    """

    def __init__(self, capacity: int, *,
                 wait_until_ready: Callable[[object], None], first_ring_id: int = 0):
        if type(capacity) is not int or not 1 <= capacity <= _UINT32_MAX:
            raise ValueError("capacity must be an integer in [1, UINT32_MAX]")
        if not callable(wait_until_ready):
            raise TypeError("wait_until_ready must be callable")
        if type(first_ring_id) is not int or not 0 <= first_ring_id <= _UINT32_MAX:
            raise ValueError("first_ring_id must fit uint32")

        self.capacity = capacity
        self._wait_until_ready = wait_until_ready
        self._slots = [_RingSlot(slot_id) for slot_id in range(capacity)]
        self._pending: deque[RingTicket] = deque()
        self._next_submit = first_ring_id
        self._accepting = True
        self._closed = False
        self._consumer_active = False
        self._failure: BaseException | None = None
        self._failure_ticket: RingTicket | None = None
        self._failure_observed = False
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=capacity,
            thread_name_prefix="beam-ring-producer",
        )

    def submit(self, ring_id: int, producer: Callable[..., object], /,
               *args, **kwargs) -> RingTicket:
        """Reserve a slot and dispatch its producer without reusing occupied storage."""
        if not callable(producer):
            raise TypeError("producer must be callable")
        if type(ring_id) is not int or not 0 <= ring_id <= _UINT32_MAX:
            raise ValueError("ring_id must fit uint32")

        with self._lock:
            self._ensure_open()
            if self._failure is not None:
                raise RingPoolStoppedError("ring pool failed; admission is stopped") from self._failure
            if not self._accepting:
                raise RingPoolStoppedError("ring pool admission is stopped")
            if ring_id != self._next_submit:
                raise ValueError(
                    f"ring IDs must be contiguous: expected {self._next_submit}, got {ring_id}")

            slot_id = ring_id % self.capacity
            slot = self._slots[slot_id]
            if slot.phase is not RingPhase.FREE:
                raise RingPoolFullError(
                    f"ring pool is full: slot {slot_id} still owns ring "
                    f"{slot.ticket.ring_id if slot.ticket else 'unknown'}")

            ticket = RingTicket(ring_id, slot_id, ring_id // self.capacity)
            slot.phase = RingPhase.PRODUCING
            slot.ticket = ticket
            slot.payload = None
            slot.failure = None
            slot.ready.clear()
            self._pending.append(ticket)
            try:
                future = self._executor.submit(
                    self._run_producer, ticket, producer, args, kwargs)
            except BaseException:
                self._pending.pop()
                slot.phase = RingPhase.FREE
                slot.ticket = None
                raise
            slot.future = future
            self._next_submit += 1
            return ticket

    def consume_next(self, consumer: Callable[[RingTicket, object], object]
                     ) -> tuple[RingTicket, object]:
        """Wait for and consume the head ring, freeing its slot after completion."""
        if not callable(consumer):
            raise TypeError("consumer must be callable")
        with self._lock:
            self._ensure_open()
            if self._consumer_active:
                raise RingPoolError("only one source-ordered consumer may run at a time")
            if not self._pending:
                if self._failure is not None:
                    raise RingPoolStoppedError("ring pool failed; no ring remains consumable") from self._failure
                raise RingPoolEmptyError("ring pool has no pending ring")
            ticket = self._pending[0]
            if (self._failure_ticket is not None
                    and ticket.ring_id > self._failure_ticket.ring_id):
                raise RingPoolStoppedError(
                    "a prior producer failed; later queued rings remain private") from self._failure
            slot = self._slot_for(ticket)
            if slot.phase not in (RingPhase.PRODUCING, RingPhase.READY,
                                  RingPhase.FAILED) or slot.future is None:
                raise RingPoolError("ring head is not owned by a producer")
            ready = slot.ready
            self._consumer_active = True

        try:
            ready.wait()
            with self._lock:
                if slot.ticket != ticket:
                    raise RingPoolError("producer ownership changed before ring readiness")
                if slot.phase is RingPhase.FAILED:
                    if slot.failure is None:
                        raise RingPoolError("failed producer did not retain its failure")
                    raise slot.failure
                if slot.phase is not RingPhase.READY:
                    raise RingPoolError("producer readiness completed in an invalid phase")
                slot.phase = RingPhase.CONSUMING
                payload = slot.payload

            result = consumer(ticket, payload)
            self._wait_until_ready(result)
        except BaseException as exc:
            with self._lock:
                if self._failure is None:
                    self._failure = exc
                    self._failure_ticket = ticket
                    self._failure_observed = True
                elif self._failure_ticket == ticket:
                    self._failure_observed = True
                self._accepting = False
                self._consumer_active = False
            raise

        with self._lock:
            if not self._pending or self._pending[0] != ticket:
                self._failure = RingPoolError("source-order consumer queue changed unexpectedly")
                self._failure_ticket = ticket
                self._failure_observed = True
                self._accepting = False
                self._consumer_active = False
                raise self._failure
            slot.phase = RingPhase.FREE
            slot.ticket = None
            slot.future = None
            slot.payload = None
            slot.failure = None
            slot.ready.clear()
            self._pending.popleft()
            self._consumer_active = False
        return ticket, result

    def stop_admission(self) -> None:
        """Stop adding rings while allowing already submitted rings to drain."""
        with self._lock:
            self._ensure_open()
            self._accepting = False

    def snapshot(self) -> tuple[RingSlotSnapshot, ...]:
        """Return immutable slot ownership for diagnostics and tests."""
        with self._lock:
            return tuple(RingSlotSnapshot(slot.slot_id, slot.phase, slot.ticket)
                         for slot in self._slots)

    def close(self) -> None:
        """Stop admission, cancel unstarted producers, and drain all producer work.

        A slot whose consumer failed remains in ``CONSUMING``. It is deliberately
        not released because the scheduler has no completion event for a
        consumer callback that raised after dispatch.
        """
        with self._lock:
            if self._closed:
                self._raise_unobserved_failure()
                return
            if self._consumer_active:
                raise RingPoolError("cannot close while the ordered consumer is active")
            self._accepting = False
            pending = tuple(self._pending)

        for ticket in pending:
            with self._lock:
                slot = self._slot_for(ticket)
                if slot.phase is RingPhase.CONSUMING:
                    continue
                future = slot.future
            if future is not None:
                if not future.cancel():
                    try:
                        future.result()
                    except CancelledError:
                        pass
                    except BaseException as exc:
                        self._record_close_failure(ticket, exc)
            with self._lock:
                if slot.phase is not RingPhase.CONSUMING:
                    slot.phase = RingPhase.FREE
                    slot.ticket = None
                    slot.future = None
                    slot.payload = None
                    slot.failure = None
                    slot.ready.clear()
                    try:
                        self._pending.remove(ticket)
                    except ValueError:
                        pass

        self._executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            self._closed = True
            self._raise_unobserved_failure()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RingPoolStoppedError("ring pool is closed")

    def _slot_for(self, ticket: RingTicket) -> _RingSlot:
        slot = self._slots[ticket.slot_id]
        if slot.ticket != ticket:
            raise RingPoolError("ring ticket does not own its physical slot")
        return slot

    def _run_producer(self, ticket: RingTicket, producer: Callable[..., object],
                      args: tuple, kwargs: dict) -> object:
        try:
            payload = producer(*args, **kwargs)
            self._wait_until_ready(payload)
        except BaseException as exc:
            with self._lock:
                slot = self._slots[ticket.slot_id]
                if slot.ticket == ticket:
                    slot.failure = exc
                    slot.phase = RingPhase.FAILED
                    slot.ready.set()
                    if self._failure is None:
                        self._failure = exc
                        self._failure_ticket = ticket
                        self._failure_observed = False
                    self._accepting = False
            raise

        with self._lock:
            slot = self._slots[ticket.slot_id]
            if slot.ticket != ticket or slot.phase is not RingPhase.PRODUCING:
                raise RingPoolError("producer ownership changed before completion")
            slot.payload = payload
            slot.phase = RingPhase.READY
            slot.ready.set()
        return payload

    def _record_close_failure(self, ticket: RingTicket, exc: BaseException) -> None:
        with self._lock:
            if self._failure is None:
                self._failure = exc
                self._failure_ticket = ticket
                self._failure_observed = False
            self._accepting = False

    def _raise_unobserved_failure(self) -> None:
        if self._failure is not None and not self._failure_observed:
            self._failure_observed = True
            raise self._failure

    def __enter__(self) -> "BoundedRingPool":
        with self._lock:
            self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        try:
            self.close()
        except BaseException:
            if exc_type is None:
                raise
        return False
