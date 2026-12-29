"""Donor-style per-slot validity for one completed candidate ring."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from .beam_stream2_batch import Stream2Batch
from .tpu_layout import pad_to_multiple


def _slot_pitch(slot_candidate_capacity):
    """S2 operates on 128 lanes. Logical slot intervals stay adjacent."""
    if type(slot_candidate_capacity) is not int or slot_candidate_capacity <= 0:
        raise ValueError('slot_candidate_capacity must be a positive integer')
    return pad_to_multiple(slot_candidate_capacity, 128)


class CandidateRingBatch(NamedTuple):
    batch: Stream2Batch
    valid_mask: jax.Array
    live_count: jax.Array
    error: jax.Array


def pallas_candidate_ring_validity(parent_counts, *, slot_candidate_capacity,
                                   move_count, candidate_capacity,
                                   slot_candidate_counts=None,
                                   interpret=False):
    """Build the live-child mask for all slots in one completed outer ring.

    The fixed slot intervals match the donor's ``B_MICRO * MOVE_COUNT``
    layout. ``parent_counts`` uses one aligned 128-lane control row per slot;
    only lane zero may be nonzero. The result is a fixed-shape scan mask,
    total live child count, and a two-row fail-closed error summary.

    S3 must receive the full candidate capacity as its scan count when this
    mask is used: live prefixes can be separated by empty or partial slots.
    The mask is applied before thresholding and global deduplication.
    """
    if (parent_counts.ndim != 2 or parent_counts.shape[1] != 128
            or not 1 <= parent_counts.shape[0] <= 128
            or parent_counts.dtype != jnp.uint32):
        raise ValueError('parent_counts must be uint32 [slot_count,128]')
    slots = parent_counts.shape[0]
    _slot_pitch(slot_candidate_capacity)
    if (type(move_count) is not int or not 1 <= move_count <= 256
            or slot_candidate_capacity % move_count):
        raise ValueError('move_count must divide the fixed slot capacity')
    if slot_candidate_counts is None:
        slot_candidate_counts = jnp.zeros((slots,128),jnp.uint32).at[:,0].set(
            parent_counts[:,0] * jnp.uint32(move_count))
    if (slot_candidate_counts.shape != (slots,128)
            or slot_candidate_counts.dtype != jnp.uint32):
        raise ValueError('slot_candidate_counts must be uint32 [slot_count,128]')
    if (type(candidate_capacity) is not int or not 128 <= candidate_capacity <= 16384
            or candidate_capacity & (candidate_capacity - 1)):
        raise ValueError('candidate_capacity must be a power of two in [128,16384]')
    ring_capacity = slots * slot_candidate_capacity
    if ring_capacity > candidate_capacity:
        raise ValueError('candidate capacity is smaller than the complete ring')
    parents_per_slot = slot_candidate_capacity // move_count

    expected = parent_counts[:, 0] * jnp.uint32(move_count)
    bad_header = ((parent_counts[:, 0] > parents_per_slot)
                  | (slot_candidate_counts[:, 0] != expected))
    bad_tail = ((parent_counts[:, 1:] != 0)
                | (slot_candidate_counts[:, 1:] != 0))
    malformed = jnp.concatenate((bad_header[:, None], bad_tail), axis=1)
    indices = jnp.arange(slots * 128, dtype=jnp.int32).reshape(slots, 128)
    sentinel = jnp.int32(0x7fffffff)
    first = jnp.min(jnp.where(malformed, indices, sentinel))
    failed = first != sentinel
    first = jnp.where(failed, first.astype(jnp.uint32), jnp.uint32(0xffffffff))
    lane0 = ((0, 0), (0, 127))
    error = jnp.pad(jnp.stack((failed.astype(jnp.uint32), first))[:, None], lane0)
    live_count = jnp.where(failed, jnp.uint32(0), jnp.sum(expected, dtype=jnp.uint32))
    total = jnp.pad(live_count.reshape(1, 1), lane0)
    slot_lanes = jnp.arange(slot_candidate_capacity, dtype=jnp.uint32)
    live = (slot_lanes < expected[:, None]) & ~failed
    mask = jnp.pad(live.reshape(1, ring_capacity).astype(jnp.uint32),
                   ((0, 0), (0, candidate_capacity - ring_capacity)))
    return mask, total, error


def assemble_candidate_ring(slot_batches, parent_counts, *,
                            slot_candidate_capacity, move_count,
                            candidate_capacity, interpret=False):
    """Pack fixed slot outputs into one full-shape S3 scan.

    Slot order preserves each candidate's donor payload order whether IDs are
    explicit or implicit. ``batch.count`` is the complete padded scan extent because
    valid prefixes may have gaps between slots; ``valid_mask`` carries the
    independent slot counts into S3. S2 errors and invalid count metadata are
    merged into the batch error before the round can write A/B.
    """
    if not isinstance(slot_batches, tuple) or not 1 <= len(slot_batches) <= 128:
        raise ValueError('slot_batches must be a tuple with 1..128 entries')
    slots = len(slot_batches)
    pitch = _slot_pitch(slot_candidate_capacity)
    ring_capacity = slots * slot_candidate_capacity
    has_payload = slot_batches[0].payload is not None
    for batch in slot_batches:
        payload_ok = (batch.payload is not None and batch.payload.shape == (1, pitch)
                      if has_payload else batch.payload is None)
        if (batch.words.shape != (8,pitch)
                or not payload_ok
                or batch.count.shape != (1,)
                or batch.error.shape != (2,128)
                or batch.found.shape != (1,pitch)
                or batch.solution_hashes.shape != (4,pitch)
                or batch.suffix_ids.shape != (1,pitch)
                or any(x.dtype != jnp.uint32 for x in batch if x is not None)):
            raise ValueError('slot Stream2Batch does not match the fixed ring slot ABI')
    if (parent_counts.shape != (slots,128)
            or parent_counts.dtype != jnp.uint32):
        raise ValueError('parent_counts must match the ring slot controls')

    slot_errors = jnp.stack(tuple(batch.error for batch in slot_batches))
    slot_error_counts = slot_errors[:,0,0]
    slot_first_errors = slot_errors[:,1,0]
    # S2 deliberately closes a failed slot by reporting zero candidates.
    # Check the actual parent controls, but do not turn that closure into
    # a second malformed header that masks the first bad candidate.
    actual = jnp.stack(tuple(batch.count[0] for batch in slot_batches))
    closed = (slot_error_counts != 0) & (actual == 0)
    reported = jnp.zeros((slots,128),jnp.uint32)
    reported = reported.at[:,0].set(jnp.where(
        closed, parent_counts[:,0] * jnp.uint32(move_count), actual))
    valid_mask, live_count, validity_error = pallas_candidate_ring_validity(
        parent_counts,
        slot_candidate_capacity=slot_candidate_capacity,
        move_count=move_count,
        candidate_capacity=candidate_capacity,
        slot_candidate_counts=reported,
        interpret=interpret,
    )

    rejected = jnp.any(slot_error_counts != 0)
    valid_mask = jnp.where(rejected, jnp.uint32(0), valid_mask)
    live_count = jnp.where(rejected, jnp.uint32(0), live_count)

    def pack_plane(name, rows):
        # Trim each physical S2 tail *before* joining the slots. The
        # implicit ordinal and explicit payload must name the same lane.
        values = jnp.stack(tuple(getattr(batch, name)[:, :slot_candidate_capacity]
                                 for batch in slot_batches))
        return jnp.transpose(values,(1,0,2)).reshape((rows,ring_capacity))

    words = pack_plane('words',8)
    payload = pack_plane('payload',1) if has_payload else None
    found = pack_plane('found',1)
    # The donor applies each slot's parent count before both S3 admission and
    # solved collection. Keep that guard explicit even if an S2 producer ever
    # leaves a stale or malformed flag in an inactive tail.
    found = found * valid_mask[:,:ring_capacity]
    solution_hashes = pack_plane('solution_hashes',4)
    suffix_ids = pack_plane('suffix_ids',1)
    padding = candidate_capacity-ring_capacity
    if padding:
        words = jnp.pad(words,((0,0),(0,padding)))
        words = words.at[6,ring_capacity:].set(jnp.uint32(0xffffffff))
        if has_payload:
            payload = jnp.pad(payload,((0,0),(0,padding)))
        found = jnp.pad(found,((0,0),(0,padding)))
        solution_hashes = jnp.pad(solution_hashes,((0,0),(0,padding)))
        suffix_ids = jnp.pad(suffix_ids,((0,0),(0,padding)))

    total_errors = jnp.uint32(0)
    first_error = jnp.uint32(0xffffffff)
    for slot in range(slots):
        amount = slot_error_counts[slot]
        total_errors = jnp.where(
            total_errors > jnp.uint32(0xffffffff)-amount,
            jnp.uint32(0xffffffff),total_errors+amount)
        first_error = jnp.minimum(
            first_error,
            jnp.where(amount != 0,slot_first_errors[slot],jnp.uint32(0xffffffff)))
    validity_amount = validity_error[0,0]
    total_errors = jnp.where(
        total_errors > jnp.uint32(0xffffffff)-validity_amount,
        jnp.uint32(0xffffffff),total_errors+validity_amount)
    first_error = jnp.minimum(first_error,validity_error[1,0])
    lanes = jnp.arange(128,dtype=jnp.uint32)
    error = jnp.stack((
        jnp.where(lanes == 0,total_errors,jnp.uint32(0)),
        jnp.where(lanes == 0,first_error,jnp.uint32(0)),
    ))
    batch = Stream2Batch(
        words,payload,jnp.asarray([candidate_capacity],jnp.uint32),error,
        found,solution_hashes,suffix_ids)
    return CandidateRingBatch(batch,valid_mask,live_count,error)
