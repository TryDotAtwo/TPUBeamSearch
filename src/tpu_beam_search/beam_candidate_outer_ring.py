"""Host control for donor-style candidate-ring lifetimes.

Candidate arrays remain JAX device values. The host tracks only epoch, state,
object ownership, and asynchronous readiness; it never reads candidate data.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .beam_candidate_ring import CandidateRingBatch


FREE = 'Free'
STREAM1_RUNNING = 'Stream1Running'
READY_FOR_STREAM3 = 'ReadyForStream3'
STREAM3_RUNNING = 'Stream3Running'


@dataclass
class _OuterRingSlot:
    epoch: int | None = None
    state: str = FREE
    ring: CandidateRingBatch | None = None
    completion: object | None = None


class CandidateOuterRingPool:
    """Bounded RING_COUNT owner with a consumer-gated reuse contract.

    ``begin_production`` reserves ``epoch % ring_count``. The caller runs all
    S1/S2 slot producers and assembles the one S3 ring before calling
    ``publish_ready``. JAX dependencies order Stream3 after those producer
    outputs. ``release_after_consumer`` retains the ring and consumer result
    until every result leaf reports ready; reuse is then allowed without a
    forced host synchronization. Pass ``rank_count`` when storing global
    rank-leading arrays returned by ``shard_map``; omit it for one local ring.
    This models ownership, but does not guarantee concurrent TPU streams.
    """

    def __init__(self, *, ring_count: int, candidate_capacity: int,
                 rank_count: int | None = None):
        if type(ring_count) is not int or ring_count < 1:
            raise ValueError('ring_count must be a positive integer')
        if (type(candidate_capacity) is not int
                or not 128 <= candidate_capacity <= 16384
                or candidate_capacity & (candidate_capacity - 1)):
            raise ValueError('candidate_capacity must be a power of two in [128,16384]')
        if rank_count is not None and (type(rank_count) is not int or rank_count < 1):
            raise ValueError('rank_count must be a positive integer when supplied')
        self.ring_count = ring_count
        self.candidate_capacity = candidate_capacity
        self.rank_count = rank_count
        self._slots = [_OuterRingSlot() for _ in range(ring_count)]
        self._next_epoch = 0

    @property
    def next_epoch(self) -> int:
        """Next producer epoch; host control metadata only."""
        return self._next_epoch

    def _owned(self, epoch: int) -> tuple[int, _OuterRingSlot]:
        if type(epoch) is not int or epoch < 0:
            raise ValueError('epoch must be a nonnegative integer')
        index = epoch % self.ring_count
        slot = self._slots[index]
        if slot.epoch != epoch:
            raise RuntimeError('epoch does not own this outer ring')
        return index, slot

    def begin_production(self, *, epoch: int) -> int:
        if type(epoch) is not int or epoch != self._next_epoch:
            raise RuntimeError('epoch must be the next outer-ring epoch')
        index = epoch % self.ring_count
        self._reap_index(index)
        slot = self._slots[index]
        if slot.state != FREE:
            raise RuntimeError('outer ring is still owned by an earlier consumer')
        slot.epoch = epoch
        slot.state = STREAM1_RUNNING
        slot.ring = None
        slot.completion = None
        self._next_epoch += 1
        return index

    def abort_production(self, *, epoch: int, completion=None) -> None:
        """Release a producer reservation after its synchronous call failed.

        If a ring value was returned before validation failed, wait for its
        leaves before dropping the pool's ownership. The failed epoch is made
        retryable because no Stream3 consumer was submitted.
        """
        _, slot = self._owned(epoch)
        if slot.state != STREAM1_RUNNING:
            raise RuntimeError('only an active producer can be aborted')
        self._require_last_epoch(epoch)
        failure = self._block_value(completion) if completion is not None else None
        self._clear_slot(slot)
        self._next_epoch = epoch
        if failure is not None:
            raise failure

    def abort_ready(self, *, epoch: int) -> None:
        """Release a published ring when Stream3 could not be started."""
        _, slot = self._owned(epoch)
        if slot.state != READY_FOR_STREAM3:
            raise RuntimeError('only a ready ring can be aborted before Stream3')
        self._require_last_epoch(epoch)
        failure = self._block_value(slot.ring)
        self._clear_slot(slot)
        self._next_epoch = epoch
        if failure is not None:
            raise failure

    def abort_stream3(self, *, epoch: int, completion=None) -> None:
        """Release a synchronously rejected consumer after its last reader.

        ``completion`` is supplied when the consumer returned output arrays
        but completion registration failed. With no completion, the consumer
        call raised before returning; the producer ring is drained before its
        ownership is released. Failed device completions are surfaced after
        all returned leaves have become ready.
        """
        _, slot = self._owned(epoch)
        if slot.state != STREAM3_RUNNING:
            raise RuntimeError('only an active Stream3 consumer can be aborted')
        self._require_last_epoch(epoch)
        value = slot.ring if completion is None else completion
        failure = self._block_value(value)
        self._clear_slot(slot)
        self._next_epoch = epoch
        if failure is not None:
            raise failure

    def wait_until_reusable(self, *, epoch: int) -> int:
        """Wait only when this epoch wraps onto an unfinished consumer slot.

        The wait is a host scheduling barrier over returned completion arrays;
        it never transfers candidate values to the host. Use it at ring wrap,
        where JAX exposes no CUDA-event-style dependency for overwriting the
        old physical ring allocation.
        """
        if type(epoch) is not int or epoch != self._next_epoch:
            raise RuntimeError('epoch must be the next outer-ring epoch')
        index = epoch % self.ring_count
        self._reap_index(index)
        slot = self._slots[index]
        if slot.state == STREAM3_RUNNING:
            self._wait_consumer(slot)
        if slot.state != FREE:
            raise RuntimeError('outer ring is still owned by an earlier producer or consumer')
        return index

    def wait_for_consumers(self) -> None:
        """Complete all submitted consumers before final threshold flushing."""
        for slot in self._slots:
            if slot.state == STREAM3_RUNNING:
                self._wait_consumer(slot)
            elif slot.state != FREE:
                raise RuntimeError('outer ring has an unconsumed producer result')

    def _wait_consumer(self, slot: _OuterRingSlot) -> None:
        if slot.state != STREAM3_RUNNING or slot.completion is None:
            raise RuntimeError('outer ring has no pending consumer completion')
        leaves = jax.tree_util.tree_leaves(slot.completion)
        if not leaves:
            raise ValueError('completion must contain async result arrays')
        failure = self._block_value(slot.completion)
        if self._completion_ready(slot.completion):
            slot.state = FREE
            slot.ring = None
            slot.completion = None
        if failure is not None:
            raise failure
        if slot.state != FREE:
            raise RuntimeError('consumer completion cannot be awaited by this result type')

    @staticmethod
    def _block_value(value):
        if value is None:
            return None
        failure = None
        for leaf in jax.tree_util.tree_leaves(value):
            block = getattr(leaf, 'block_until_ready', None)
            if callable(block):
                try:
                    block()
                except BaseException as error:
                    if failure is None:
                        failure = error
        return failure

    def _require_last_epoch(self, epoch: int) -> None:
        if self._next_epoch != epoch + 1:
            raise RuntimeError('cannot abort an epoch after a later producer was reserved')

    @staticmethod
    def _clear_slot(slot: _OuterRingSlot) -> None:
        slot.epoch = None
        slot.state = FREE
        slot.ring = None
        slot.completion = None

    def publish_ready(self, *, epoch: int, ring: CandidateRingBatch) -> None:
        _, slot = self._owned(epoch)
        if slot.state != STREAM1_RUNNING:
            raise RuntimeError('outer ring is not being produced')
        self.validate_ring(ring)
        # The assembled JAX pytree carries dependencies from all per-slot
        # producers; no candidate values are transferred to the host.
        slot.ring = ring
        slot.state = READY_FOR_STREAM3

    def validate_ring(self, ring: CandidateRingBatch, *, window_width=None) -> None:
        """Check one ring or a window of rings with a leading window axis."""
        if not isinstance(ring, CandidateRingBatch):
            raise TypeError('ring must be a CandidateRingBatch')
        batch = ring.batch
        rank_prefix = () if self.rank_count is None else (self.rank_count,)
        if window_width is not None:
            if type(window_width) is not int or not 1 <= window_width <= self.ring_count:
                raise ValueError('candidate window exceeds the outer-ring bound')
            rank_prefix = (window_width, *rank_prefix)
        payload_ok = (window_width is not None if batch.payload is None else
                      batch.payload.shape == rank_prefix + (1, self.candidate_capacity))
        if (batch.words.shape != rank_prefix + (8, self.candidate_capacity)
                or not payload_ok
                or batch.count.shape != rank_prefix + (1,)
                or batch.error.shape != rank_prefix + (2, 128)
                or ring.valid_mask.shape != rank_prefix + (1, self.candidate_capacity)
                or ring.valid_mask.dtype != jnp.uint32
                or ring.live_count.shape != rank_prefix + (1, 128)
                or ring.error.shape != rank_prefix + (2, 128)):
            raise ValueError('candidate ring does not match this outer-ring pool')

    def record_consumed_block(self, *, epoch: int, count: int) -> None:
        """Record the completed prefix of a drained, privately owned block.

        The scheduler holds the block's ring arrays until its device call
        completes. Speculative rings after a terminal result use no epochs.
        """
        if type(epoch) is not int or epoch != self._next_epoch:
            raise RuntimeError('block must begin at the next outer-ring epoch')
        if type(count) is not int or not 0 <= count <= self.ring_count:
            raise ValueError('completed block count exceeds the outer-ring bound')
        if any(slot.state != FREE for slot in self._slots):
            raise RuntimeError('cannot record a block while a ring is in use')
        for completed in range(epoch, epoch + count):
            self._slots[completed % self.ring_count].epoch = completed
        self._next_epoch += count

    def begin_stream3(self, *, epoch: int) -> CandidateRingBatch:
        _, slot = self._owned(epoch)
        if slot.state != READY_FOR_STREAM3 or slot.ring is None:
            raise RuntimeError('outer ring is not ready for Stream3')
        slot.state = STREAM3_RUNNING
        return slot.ring

    def release_after_consumer(self, *, epoch: int, completion) -> None:
        _, slot = self._owned(epoch)
        if slot.state != STREAM3_RUNNING:
            raise RuntimeError('outer ring has no active Stream3 consumer')
        # Include updated state and every returned consumer job in completion.
        # Readiness polling checks metadata only and does not block the submitter.
        self._completion_ready(completion)
        slot.completion = completion
        self.reap_completed()

    @staticmethod
    def _completion_ready(completion) -> bool:
        leaves = jax.tree_util.tree_leaves(completion)
        if not leaves:
            raise ValueError('completion must contain async result arrays')
        readiness = [
            leaf.is_ready for leaf in leaves
            if callable(getattr(leaf, 'is_ready', None))
        ]
        if not readiness:
            raise ValueError('completion must contain async result arrays')
        return all(check() for check in readiness)

    def reap_completed(self) -> tuple[int, ...]:
        """Release consumer-complete rings by checking async readiness only."""
        released = []
        for slot in self._slots:
            if slot.state != STREAM3_RUNNING or slot.completion is None:
                continue
            if self._completion_ready(slot.completion):
                released.append(slot.epoch)
                slot.ring = None
                slot.completion = None
                slot.state = FREE
        return tuple(released)

    def _reap_index(self, index: int) -> None:
        slot = self._slots[index]
        if slot.state == STREAM3_RUNNING and slot.completion is not None:
            self.reap_completed()

    def snapshot(self) -> tuple[tuple[int | None, str], ...]:
        """Return control metadata only, for diagnostics and state tests."""
        return tuple((slot.epoch, slot.state) for slot in self._slots)
