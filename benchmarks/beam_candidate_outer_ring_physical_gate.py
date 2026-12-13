"""Four-device outer-ring integration gate with a synthetic fixed scorer.

The workload processes a large, rank-sharded frontier through two fixed slots
per ring, wraps a four-ring pool multiple times, and ends with one partial
slot. Candidate values remain on TPU while the scheduler runs. Two completed
producer outputs are copied only after the consumer drain for comparison with
an independent NumPy S2 oracle. This is not a model-backed search, CUDA parity
run, or overlap benchmark.
"""
from dataclasses import dataclass
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_candidate_outer_ring import (
    CandidateOuterRingPool,
    STREAM3_RUNNING,
)
from tpu_beam_search.beam_candidate_round import (
    CandidateRoundState,
    make_candidate_round_call,
)
from tpu_beam_search.beam_frontier_scheduler import (
    candidate_round_state_specs,
    make_sharded_frontier_calls,
    run_sharded_frontier_depth,
)
from tpu_beam_search.beam_runner import StreamRoundState


RANKS = 4
MOVE_COUNT = 30
STATE_WIDTH = 128
LOGICAL_STATE_WIDTH = 120
PARENTS_PER_SLOT = 64
SLOT_COUNT = 2
RING_COUNT = 4
FRONTIER_COUNT = 2401
FRONTIER_CAPACITY = 4096
BANK_CAPACITY = 8192
CANDIDATE_CAPACITY = 4096
RECEIVE_CAPACITY = 3072
BINS = 16384
PARENTS_PER_RING = PARENTS_PER_SLOT * SLOT_COUNT
SLOT_CANDIDATE_CAPACITY = PARENTS_PER_SLOT * MOVE_COUNT
RING_CANDIDATE_COUNT = PARENTS_PER_RING * MOVE_COUNT
RING_EPOCHS = (FRONTIER_COUNT + PARENTS_PER_RING - 1) // PARENTS_PER_RING
BEAM_COUNT = 3811
ORACLE_EPOCHS = (0, RING_EPOCHS - 1)


@dataclass(frozen=True)
class Problem:
    frontier: np.ndarray
    generators: np.ndarray
    central: np.ndarray
    zobrist: np.ndarray
    scores: np.ndarray
    rank_counts: tuple[int, ...]


def _mix64(value):
    mask = (1 << 64) - 1
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9 & mask
    value = (value ^ (value >> 27)) * 0x94d049bb133111eb & mask
    return value ^ (value >> 31)


def _owner(hash_words):
    mask = (1 << 64) - 1
    lo = int(hash_words[0]) | (int(hash_words[1]) << 32)
    hi = int(hash_words[2]) | (int(hash_words[3]) << 32)
    rotated_hi = ((hi & 0xffffffff) << 32) | (hi >> 32)
    added = (hi + 0x9e3779b97f4a7c15) & mask
    mixed = _mix64(lo ^ rotated_hi ^ 0x243f6a8885a308d3 ^ _mix64(added))
    return mixed % RANKS


def _hash_state(state, zobrist):
    classes = zobrist.shape[1] // STATE_WIDTH
    positions = np.arange(STATE_WIDTH, dtype=np.int64)
    addresses = positions * classes + state.astype(np.int64)
    return np.bitwise_xor.reduce(zobrist[:, addresses], axis=1)


def _encode_parent_id(value):
    digits = np.zeros((9,), np.uint8)
    for index in range(digits.size):
        digits[index] = value % 3
        value //= 3
    if value:
        raise ValueError('synthetic parent id exceeds its base-3 encoding')
    return digits


def _decode_parent_id(state):
    return sum(int(state[index]) * 3**index for index in range(9))


def _build_problem(rank_counts=None):
    if rank_counts is None:
        rank_counts = (FRONTIER_COUNT,) * RANKS
    rank_counts = tuple(int(count) for count in rank_counts)
    if (len(rank_counts) != RANKS
            or any(count < 0 or count > FRONTIER_COUNT
                   for count in rank_counts)):
        raise ValueError('rank_counts must contain four counts in [0, FRONTIER_COUNT]')
    central = np.zeros((STATE_WIDTH,), np.uint8)
    frontier = np.zeros((RANKS, FRONTIER_CAPACITY, STATE_WIDTH), np.uint8)
    rng = np.random.default_rng(0x5E4_0A71)
    for rank in range(RANKS):
        for parent_index in range(rank_counts[rank]):
            parent_id = rank * FRONTIER_COUNT + parent_index
            frontier[rank, parent_index, :9] = _encode_parent_id(parent_id)
            frontier[rank, parent_index, 9:LOGICAL_STATE_WIDTH] = rng.integers(
                0, 3, LOGICAL_STATE_WIDTH - 9, dtype=np.uint8)
        # One exact cross-slot parent duplicate per ring gives S3 a stable,
        # independently checkable 30-hash dedup case without collapsing the
        # rest of the large frontier to a handful of repeated states.
        for ring_start in range(0, rank_counts[rank], PARENTS_PER_RING):
            duplicate = ring_start + PARENTS_PER_SLOT
            if duplicate < rank_counts[rank]:
                frontier[rank, duplicate] = frontier[rank, ring_start]

    generators = np.empty((MOVE_COUNT, STATE_WIDTH), np.int32)
    identity = np.arange(STATE_WIDTH, dtype=np.int32)
    for move, shift in enumerate(range(1, MOVE_COUNT + 1)):
        generators[move] = identity
        generators[move, :LOGICAL_STATE_WIDTH] = np.roll(
            np.arange(LOGICAL_STATE_WIDTH, dtype=np.int32), shift)

    zobrist = np.random.default_rng(0x5E4_0A71).integers(
        0, 1 << 32, (4, STATE_WIDTH * 3), dtype=np.uint32)
    # The last eight bytes are storage padding and remain zero in every state.
    zobrist[:, LOGICAL_STATE_WIDTH * 3:] = 0
    scores = np.zeros((MOVE_COUNT,), dtype=np.float32)
    return Problem(frontier, generators, central, zobrist, scores,
                   rank_counts)


def _expected_ring(problem, epoch):
    words = np.zeros((RANKS, 8, CANDIDATE_CAPACITY), np.uint32)
    words[:, 6, :] = np.uint32(0xffffffff)
    payload = np.zeros((RANKS, 1, CANDIDATE_CAPACITY), np.uint32)
    valid = np.zeros((RANKS, 1, CANDIDATE_CAPACITY), np.uint32)
    live_count = np.zeros((RANKS, 1, 128), np.uint32)
    error = np.zeros((RANKS, 2, 128), np.uint32)
    ring_error = np.zeros((RANKS, 2, 128), np.uint32)
    error[:, 1, 0] = np.uint32(0xffffffff)
    ring_error[:, 1, 0] = np.uint32(0xffffffff)
    parent_start = epoch * PARENTS_PER_RING
    for rank in range(RANKS):
        amount = max(0, min(PARENTS_PER_RING,
                            problem.rank_counts[rank] - parent_start))
        live_count[rank, 0, 0] = amount * MOVE_COUNT
        for slot in range(SLOT_COUNT):
            slot_start = parent_start + slot * PARENTS_PER_SLOT
            parent_amount = max(0, min(PARENTS_PER_SLOT,
                                       problem.rank_counts[rank] - slot_start))
            slot_candidate_start = slot * SLOT_CANDIDATE_CAPACITY
            for parent_local in range(parent_amount):
                parent_index = slot_start + parent_local
                parent = problem.frontier[rank, parent_index]
                parent_id = _decode_parent_id(parent)
                for move in range(MOVE_COUNT):
                    lane = slot_candidate_start + parent_local * MOVE_COUNT + move
                    words[rank, :4, lane] = _hash_state(
                        parent[problem.generators[move]], problem.zobrist)
                    words[rank, 4, lane] = np.uint32(parent_index)
                    words[rank, 5, lane] = np.uint32(0)
                    words[rank, 6, lane] = np.uint32(parent_id)
                    words[rank, 7, lane] = np.uint32(move)
                    payload[rank, 0, lane] = np.uint32(
                        epoch * RING_CANDIDATE_COUNT + lane)
                    valid[rank, 0, lane] = np.uint32(1)
    return {
        'words': words,
        'payload': payload,
        'count': np.full((RANKS, 1), CANDIDATE_CAPACITY, np.uint32),
        'valid_mask': valid,
        'live_count': live_count,
        'error': error,
        'ring_error': ring_error,
    }


def _sha256_array(array):
    value = np.ascontiguousarray(array)
    return hashlib.sha256(value.view(np.uint8)).hexdigest()


def _compare_producer_to_cpu(ring, problem, epoch):
    expected = _expected_ring(problem, epoch)
    actual = {
        'words': np.asarray(ring.batch.words),
        'payload': np.asarray(ring.batch.payload),
        'count': np.asarray(ring.batch.count),
        'valid_mask': np.asarray(ring.valid_mask),
        'live_count': np.asarray(ring.live_count),
        'error': np.asarray(ring.batch.error),
        'ring_error': np.asarray(ring.error),
    }
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name],
                                      err_msg=f'epoch {epoch}: producer {name}')

    per_rank_unique = []
    cross_slot_shared = []
    for rank in range(RANKS):
        live = actual['valid_mask'][rank, 0] != 0
        hashes = [tuple(map(int, row)) for row in
                  actual['words'][rank, :4][:, live].T]
        per_rank_unique.append(len(set(hashes)))
        left_start, right_start = 0, SLOT_CANDIDATE_CAPACITY
        left = actual['words'][rank, :4,
            left_start:left_start + SLOT_CANDIDATE_CAPACITY]
        right = actual['words'][rank, :4,
            right_start:right_start + SLOT_CANDIDATE_CAPACITY]
        left_live = actual['valid_mask'][rank, 0,
            left_start:left_start + SLOT_CANDIDATE_CAPACITY] != 0
        right_live = actual['valid_mask'][rank, 0,
            right_start:right_start + SLOT_CANDIDATE_CAPACITY] != 0
        left_hashes = {tuple(map(int, row)) for row in left[:, left_live].T}
        right_hashes = {tuple(map(int, row)) for row in right[:, right_live].T}
        cross_slot_shared.append(len(left_hashes & right_hashes))
    expected_diagnostics = _expected_ring_diagnostics(problem, epoch)
    expected_unique = expected_diagnostics['expected_unique_hashes_per_rank']
    if per_rank_unique != expected_unique:
        raise AssertionError(
            f'expected {expected_unique} unique hashes per rank, got {per_rank_unique}')
    expected_shared = expected_diagnostics[
        'duplicate_hashes_shared_across_slots_per_rank']
    if cross_slot_shared != expected_shared:
        raise AssertionError(
            f'expected cross-slot duplicate counts {expected_shared}, '
            f'got {cross_slot_shared}')
    return {
        'cpu_exact': True,
        'epoch': epoch,
        'live_candidates_per_rank': actual['live_count'][:, 0, 0].tolist(),
        'unique_hashes_per_rank': per_rank_unique,
        **expected_diagnostics,
        'duplicate_hashes_shared_across_slots_per_rank': cross_slot_shared,
        'words_sha256': _sha256_array(actual['words']),
        'payload_sha256': _sha256_array(actual['payload']),
        'valid_mask_sha256': _sha256_array(actual['valid_mask']),
    }


def _expected_ring_diagnostics(problem, epoch):
    """Derive producer duplicate counts from each rank's live tail."""
    parent_start = epoch * PARENTS_PER_RING
    expected_unique = []
    cross_slot_shared = []
    for rank_count in problem.rank_counts:
        live_parents = max(0, min(PARENTS_PER_RING,
                                 rank_count - parent_start))
        duplicate_parent = parent_start + PARENTS_PER_SLOT
        duplicate_count = (MOVE_COUNT if duplicate_parent < rank_count else 0)
        expected_unique.append(live_parents * MOVE_COUNT - duplicate_count)
        cross_slot_shared.append(duplicate_count)
    return {
        'expected_unique_hashes_per_rank': expected_unique,
        'duplicate_hashes_shared_across_slots_per_rank': cross_slot_shared,
    }


def _expected_gate_threshold(problem):
    """Expected fixed-score cutoff for this gate's 3,811-record beam.

    Every parent contributes 30 candidates. The fixture deliberately makes
    parent 64 a byte-identical duplicate of parent 0, so scores through offset
    127 leave 3,810 unique candidates and offset 128 crosses the requested
    beam. Rank IDs occupy disjoint consecutive ranges of FRONTIER_COUNT.
    """
    first_active_rank = next(
        (rank for rank, count in enumerate(problem.rank_counts) if count), None)
    if first_active_rank is None or problem.rank_counts[first_active_rank] < 129:
        raise ValueError(
            'the fixed-score gate requires at least 129 parents on its first '
            'active rank to place the beam cutoff at parent offset 128')
    return first_active_rank * FRONTIER_COUNT + 128


def _expected_gate_final_record_count(problem):
    first_active_rank = next(
        (rank for rank, count in enumerate(problem.rank_counts) if count), None)
    if first_active_rank is None or problem.rank_counts[first_active_rank] < 129:
        raise ValueError(
            'the fixed-score gate requires at least 129 parents on its first '
            'active rank')
    # Scores through offset 128 contain 129 parent rows; the exact duplicate
    # at offset 64 removes one 30-move group from the Hash128 union.
    return 129 * MOVE_COUNT - MOVE_COUNT


def _cpu_ring_unique_records(problem, source_rank, epoch, threshold):
    """Return S3's thresholded Hash128 survivors for one source ring."""
    candidates = {}
    parent_start = epoch * PARENTS_PER_RING
    for slot in range(SLOT_COUNT):
        slot_start = parent_start + slot * PARENTS_PER_SLOT
        parent_amount = max(0, min(PARENTS_PER_SLOT,
                                   problem.rank_counts[source_rank] - slot_start))
        slot_candidate_start = slot * SLOT_CANDIDATE_CAPACITY
        for parent_local in range(parent_amount):
            parent_index = slot_start + parent_local
            parent = problem.frontier[source_rank, parent_index]
            score_key = _decode_parent_id(parent)
            if score_key > threshold:
                continue
            for move in range(MOVE_COUNT):
                lane = slot_candidate_start + parent_local * MOVE_COUNT + move
                hash_words = tuple(map(int, _hash_state(
                    parent[problem.generators[move]], problem.zobrist)))
                payload = epoch * RING_CANDIDATE_COUNT + lane
                record = (hash_words, parent_index, score_key, move, payload)
                prior = candidates.get(hash_words)
                # CUDA Stream3 orders equal hashes by packed
                # (score_key, original_payload_id), not by payload alone.
                if prior is None or (score_key, payload) < (prior[2], prior[4]):
                    candidates[hash_words] = record
    return tuple(candidates[key] for key in sorted(candidates))


def _incoming_capacity_oracle(problem, epochs):
    per_ring = []
    for epoch in epochs:
        incoming = [0] * RANKS
        unique = 0
        for source_rank in range(RANKS):
            for record in _cpu_ring_unique_records(
                    problem, source_rank, epoch, threshold=0xffffffff):
                unique += 1
                owner = _owner(record[0])
                if owner != source_rank:
                    incoming[owner] += 1
        per_ring.append({
            'epoch': epoch,
            'global_unique_candidates': unique,
            'incoming_by_rank': incoming,
            'max_incoming': max(incoming),
        })
    maximum = max(item['max_incoming'] for item in per_ring)
    if maximum > RECEIVE_CAPACITY:
        raise AssertionError(
            f'CPU exact owner routing requires {maximum} incoming records, '
            f'exceeding reserved capacity {RECEIVE_CAPACITY}')
    return {
        'checked_rings': len(per_ring),
        'receive_capacity': RECEIVE_CAPACITY,
        'max_incoming': maximum,
        'per_ring': per_ring,
    }


def _cpu_expected_final_records(problem, threshold):
    expected = [[] for _ in range(RANKS)]
    for epoch in range(RING_EPOCHS):
        for source_rank in range(RANKS):
            for hash_words, parent_index, score_key, move, _ in (
                    _cpu_ring_unique_records(problem, source_rank, epoch,
                                             threshold=threshold)):
                owner = _owner(hash_words)
                route = (source_rank << 16) | (owner << 8) | move
                record = hash_words + (parent_index, 0, score_key, route)
                expected[owner].append(record)
    return expected


def _compare_final_banks_to_cpu(state, problem, threshold):
    expected = _cpu_expected_final_records(problem, threshold)
    actual_state = state.streams
    a, b, controls = map(np.asarray,
                         (actual_state.a, actual_state.b, actual_state.controls))
    observed = []
    total_records = 0
    for rank in range(RANKS):
        control = controls[rank, 0]
        count_a = int(control[0, 0]) + int(control[2, 0])
        count_b = int(control[1, 0]) + int(control[3, 0])
        if count_a > BANK_CAPACITY or count_b > BANK_CAPACITY:
            raise AssertionError(f'rank {rank} A/B capacity exceeded: {count_a}/{count_b}')
        actual = []
        actual.extend(tuple(map(int, row)) for row in a[rank, 0, :, :count_a].T)
        actual.extend(tuple(map(int, row)) for row in b[rank, 0, :, :count_b].T)
        if sorted(actual) != sorted(expected[rank]):
            missing = sorted(set(expected[rank]) - set(actual))[:3]
            extra = sorted(set(actual) - set(expected[rank]))[:3]
            raise AssertionError(
                f'rank {rank} A/B records differ from CPU S2+owner oracle; '
                f'actual={len(actual)} expected={len(expected[rank])} '
                f'missing={missing} extra={extra}')
        total_records += len(actual)
        observed.append({
            'rank': rank,
            'clean_a': int(control[0, 0]),
            'clean_b': int(control[1, 0]),
            'dirty_a': int(control[2, 0]),
            'dirty_b': int(control[3, 0]),
            'fatal': int(control[7, 0]),
            'records': len(actual),
        })
    expected_threshold = _expected_gate_threshold(problem)
    expected_record_count = _expected_gate_final_record_count(problem)
    if threshold != expected_threshold or total_records != expected_record_count:
        raise AssertionError(
            f'expected threshold {expected_threshold} and '
            f'{expected_record_count} globally unique records, '
            f'got threshold={threshold}, records={total_records}')
    errors = np.asarray(state.error)
    stops = np.asarray(state.stop)
    if errors.any() or stops.any():
        raise AssertionError('synthetic no-solution workload set error or stop')
    epoch = np.asarray(actual_state.epoch)
    threshold_a = np.asarray(actual_state.threshold_a)
    threshold_b = np.asarray(actual_state.threshold_b)
    threshold_active = np.asarray(actual_state.threshold_active)
    selected_thresholds = []
    initialized = []
    updates = []
    completed_jobs = []
    for rank in range(RANKS):
        active = int(threshold_active[rank, 0, 0])
        selected = threshold_a[rank] if active == 0 else threshold_b[rank]
        selected_thresholds.append(int(selected[0, 0]))
        initialized.append(int(selected[1, 0]))
        completed_jobs.append(int(epoch[rank, 0, 0]))
        updates.append(int(epoch[rank, 1, 0]))
    if (selected_thresholds != [expected_threshold] * RANKS
            or initialized != [1] * RANKS):
        raise AssertionError(
            'request-2 exact threshold must publish '
            f'{expected_threshold} on all ranks; '
            f'values={selected_thresholds}, initialized={initialized}')
    if updates != [1] * RANKS:
        raise AssertionError(f'expected exactly one request-2 update per rank, got {updates}')
    return {'cpu_exact': True, 'global_unique_records': total_records,
            'ranks': observed, 'errors': errors[:, 0, 0].tolist(),
            'stops': stops[:, 0, 0].tolist(),
            'selected_thresholds': selected_thresholds,
            'threshold_initialized': initialized,
            's5_completed_jobs': completed_jobs,
            's5_threshold_updates': updates}


def _round_status_history(snapshots):
    history = []
    previous_updates = [0] * RANKS
    update_epochs = []
    for ring_epoch, snapshot in enumerate(snapshots):
        controls = np.asarray(snapshot['controls'])
        epoch = np.asarray(snapshot['epoch'])
        threshold_a = np.asarray(snapshot['threshold_a'])
        threshold_b = np.asarray(snapshot['threshold_b'])
        threshold_active = np.asarray(snapshot['threshold_active'])
        errors = np.asarray(snapshot['error'])
        stops = np.asarray(snapshot['stop'])
        updates = epoch[:, 1, 0].astype(np.int64).tolist()
        if updates != previous_updates:
            update_epochs.append(ring_epoch)
        previous_updates = updates
        banks = []
        thresholds = []
        for rank in range(RANKS):
            control = controls[rank, 0]
            count_a = int(control[0, 0]) + int(control[2, 0])
            count_b = int(control[1, 0]) + int(control[3, 0])
            banks.append([count_a, count_b])
            active = int(threshold_active[rank, 0, 0])
            selected = threshold_a[rank] if active == 0 else threshold_b[rank]
            thresholds.append(int(selected[0, 0])
                              if int(selected[1, 0]) != 0 else None)
        history.append({
            'ring_epoch': ring_epoch,
            'a_b_counts_by_rank': banks,
            'selected_thresholds': thresholds,
            'threshold_updates': updates,
            'errors': errors[:, 0, 0].tolist(),
            'stops': stops[:, 0, 0].tolist(),
        })
    return history, update_epochs


def _empty_round_state():
    ranks = RANKS
    streams = StreamRoundState(
        jnp.zeros((ranks, 1, 8, BANK_CAPACITY), jnp.uint32),
        jnp.zeros((ranks, 1, 8, BANK_CAPACITY), jnp.uint32),
        jnp.zeros((ranks, 1, 8, 128), jnp.uint32),
        jnp.zeros((ranks, 2, BINS), jnp.uint32),
        jnp.zeros((ranks, 2, BINS), jnp.uint32),
        jnp.zeros((ranks, 1, 128), jnp.uint32),
        jnp.zeros((ranks, 4, 128), jnp.uint32),
        jnp.zeros((ranks, 2, 128), jnp.uint32),
        jnp.zeros((ranks, 2, 128), jnp.uint32),
        jnp.zeros((ranks, 1, 128), jnp.uint32),
    )
    return CandidateRoundState(
        streams,
        jnp.zeros((ranks, 10, 128), jnp.uint32),
        jnp.zeros((ranks, 4, 128), jnp.uint32),
        jnp.zeros((ranks, 1, 128), jnp.uint32),
        jnp.zeros((ranks, 1, 128), jnp.uint32),
    )


class ObservedRingPool(CandidateOuterRingPool):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.wait_observations = []
        self.oracle_samples = {}

    def publish_ready(self, *, epoch, ring):
        if epoch in ORACLE_EPOCHS:
            # Retain only epoch 0 and the partial final epoch. Values are read
            # after all consumers drain, never to drive producer/selection.
            self.oracle_samples[epoch] = ring
        return super().publish_ready(epoch=epoch, ring=ring)

    def wait_until_reusable(self, *, epoch):
        index = epoch % self.ring_count
        slot = self._slots[index]
        was_running = slot.state == STREAM3_RUNNING
        was_pending = (was_running and slot.completion is not None
                       and not self._completion_ready(slot.completion))
        started = time.perf_counter()
        result = super().wait_until_reusable(epoch=epoch)
        self.wait_observations.append({
            'epoch': epoch,
            'ring_index': index,
            'state_before': slot.state if not was_running else STREAM3_RUNNING,
            'consumer_pending_before_wait': was_pending,
            'wait_seconds': time.perf_counter() - started,
            'state_after': slot.state,
        })
        return result


def _versions(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _save(report, output):
    path = output / 'beam_candidate_outer_ring_physical_gate.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding='utf-8')
    temporary.replace(path)


def _save_hlo(executable, path):
    as_text = getattr(executable, 'as_text', None)
    if not callable(as_text):
        return None
    content = as_text()
    path.write_text(content, encoding='utf-8')
    return {'file': path.name, 'bytes': len(content.encode('utf-8')),
            'sha256': hashlib.sha256(content.encode('utf-8')).hexdigest()}


def run_gate(output, *, source_head='unknown', donor_head='unknown',
             source_bundle_sha256='unknown', rank_counts=None):
    if rank_counts is None:
        rank_counts = (FRONTIER_COUNT,) * RANKS
    rank_counts = tuple(int(count) for count in rank_counts)
    if (len(rank_counts) != RANKS
            or any(count < 0 or count > FRONTIER_COUNT
                   for count in rank_counts)
            or max(rank_counts) != FRONTIER_COUNT):
        raise ValueError(
            'the physical gate requires four rank counts in range and a '
            'maximum equal to FRONTIER_COUNT')
    first_active_rank = next(rank for rank, count in enumerate(rank_counts) if count)
    if rank_counts[first_active_rank] < 129:
        raise ValueError(
            'the fixed-score gate requires at least 129 parents on its first '
            'active rank')
    expected_threshold = first_active_rank * FRONTIER_COUNT + 128
    expected_final_records = 129 * MOVE_COUNT - MOVE_COUNT
    last_epoch_start = (RING_EPOCHS - 1) * PARENTS_PER_RING
    last_ring_parent_counts = []
    for count in rank_counts:
        remaining = max(0, count - last_epoch_start)
        last_ring_parent_counts.append([
            min(PARENTS_PER_SLOT,
                max(0, remaining - slot * PARENTS_PER_SLOT))
            for slot in range(SLOT_COUNT)
        ])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        'status': 'running',
        'exact': False,
        'source_head': source_head,
        'donor_head': donor_head,
        'source_bundle_sha256': source_bundle_sha256,
        'scope': (
            'four physical TPU v5e devices; 2 fixed 64-parent slots per ring; '
            'four-entry outer ring reused across 19 ring epochs with a partial final slot; '
            f'rank counts {list(rank_counts)}; synthetic device-side scorer; '
            'NumPy S2/hash/owner oracle; '
            'no trained model, full search, CUDA parity, or overlap claim'),
        'jax': jax.__version__,
        'jaxlib': _versions('jaxlib'),
        'libtpu': _versions('libtpu'),
        'geometry': {
            'ranks': RANKS,
            'move_count': MOVE_COUNT,
            'state_width': STATE_WIDTH,
            'logical_state_width': LOGICAL_STATE_WIDTH,
            'parents_per_slot': PARENTS_PER_SLOT,
            'slot_count': SLOT_COUNT,
            'outer_ring_count': RING_COUNT,
            'slot_candidate_capacity': SLOT_CANDIDATE_CAPACITY,
            'ring_candidate_count': RING_CANDIDATE_COUNT,
            'candidate_capacity': CANDIDATE_CAPACITY,
            'frontier_counts_per_rank': list(rank_counts),
            'frontier_padded_capacity': FRONTIER_CAPACITY,
            'ring_epochs': RING_EPOCHS,
            'last_ring_parent_counts_per_rank': last_ring_parent_counts,
            'bank_capacity': BANK_CAPACITY,
            'receive_capacity': RECEIVE_CAPACITY,
            'round_reservation_required': CANDIDATE_CAPACITY + RECEIVE_CAPACITY,
            'histogram_bins': BINS,
            'requested_beam': BEAM_COUNT,
            's5_period': 100,
            'expected_request2_threshold': expected_threshold,
            'expected_final_unique_records': expected_final_records,
            'live_candidates_across_all_ranks': sum(rank_counts) * MOVE_COUNT,
            'padded_candidate_scans_across_all_ranks': (
                RANKS * RING_EPOCHS * CANDIDATE_CAPACITY),
        },
        'compile': {},
    }
    _save(report, output)
    try:
        devices = jax.devices()
        if len(devices) != RANKS or any(device.platform != 'tpu' for device in devices):
            raise RuntimeError('requires exactly four physical TPU devices (v5e-4)')
        report['devices'] = [
            {'id': device.id, 'kind': device.device_kind,
             'process_index': device.process_index}
            for device in devices
        ]
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        P = jax.sharding.PartitionSpec
        replicated = jax.sharding.NamedSharding(mesh, P())
        frontier_sharding = jax.sharding.NamedSharding(mesh, P('core', None, None))

        fixture_started = time.perf_counter()
        problem = _build_problem(rank_counts=rank_counts)
        report['incoming_capacity_oracle'] = _incoming_capacity_oracle(
            problem, range(min(2, RING_EPOCHS)))
        report['expected_producer_diagnostics'] = [
            {'epoch': epoch, **_expected_ring_diagnostics(problem, epoch)}
            for epoch in ORACLE_EPOCHS
        ]
        report['fixture_seconds'] = time.perf_counter() - fixture_started
        frontier = jax.device_put(problem.frontier, frontier_sharding)
        rank_counts_device = jax.device_put(
            np.asarray(problem.rank_counts, np.uint32), replicated)
        weights = jax.device_put(problem.scores, replicated)
        generators = jax.device_put(problem.generators, replicated)
        central = jax.device_put(problem.central, replicated)
        zobrist = jax.device_put(problem.zobrist, replicated)
        neutral = jnp.zeros((8, CANDIDATE_CAPACITY), jnp.uint32)
        neutral = neutral.at[6, :].set(jnp.uint32(0xffffffff))
        neutral = jax.device_put(neutral, replicated)
        beam = np.zeros((2, 128), np.uint32)
        beam[0, 0] = np.uint32(BEAM_COUNT)
        beam = jax.device_put(beam, replicated)
        depth = jax.device_put(np.asarray([0], np.uint32), replicated)
        force = jax.device_put(np.asarray([0], np.uint32), replicated)

        state_specs = candidate_round_state_specs()
        state_sharding = jax.tree.map(
            lambda spec: jax.sharding.NamedSharding(mesh, spec), state_specs)
        initial_state = jax.device_put(_empty_round_state(), state_sharding)

        round_call = make_candidate_round_call(
            mesh,
            bins=BINS,
            period=100,
            clean_ready_threshold=4096,
            dirty_trigger=1,
            stop_on_found=False,
            candidate_capacity=CANDIDATE_CAPACITY,
            receive_capacity=RECEIVE_CAPACITY,
            interpret=False,
        )

        def synthetic_score(states, score_keys):
            del score_keys
            powers = jnp.asarray([3**index for index in range(9)], jnp.uint32)
            parent_ids = jnp.sum(
                states[:, :9].astype(jnp.uint32) * powers[None, :], axis=1)
            scores = parent_ids.astype(jnp.float32) / jnp.float32(1024.0)
            return jnp.broadcast_to(scores[:, None],
                                    (PARENTS_PER_SLOT, MOVE_COUNT))

        calls = make_sharded_frontier_calls(
            round_call,
            mesh,
            state_specs=state_specs,
            score_one_slot=synthetic_score,
            parents_per_slot=PARENTS_PER_SLOT,
            slot_count=SLOT_COUNT,
            move_count=MOVE_COUNT,
            weights_example=weights,
        )
        first_ring_index = jax.device_put(np.asarray([0], np.uint32), replicated)
        ring_example = jax.eval_shape(
            calls.producer,
            frontier,
            rank_counts_device,
            first_ring_index,
            weights,
            generators,
            central,
            zobrist,
            None,
            None,
        )

        print('COMPILE outer_ring_producer', flush=True)
        started = time.perf_counter()
        producer_exe = calls.producer.lower(
            frontier, rank_counts_device, first_ring_index, weights,
            generators, central, zobrist, None, None).compile()
        report['compile']['producer_seconds'] = time.perf_counter() - started
        report['compile']['producer_hlo'] = _save_hlo(
            producer_exe, output / 'outer_ring_producer.hlo.txt')
        _save(report, output)

        print('COMPILE outer_ring_consumer', flush=True)
        started = time.perf_counter()
        consumer_exe = calls.consumer.lower(
            initial_state, ring_example, depth, beam, force, neutral).compile()
        report['compile']['consumer_seconds'] = time.perf_counter() - started
        report['compile']['consumer_hlo'] = _save_hlo(
            consumer_exe, output / 'outer_ring_consumer.hlo.txt')
        _save(report, output)

        round_status_snapshots = []

        def observed_consumer(*args):
            next_state, jobs = consumer_exe(*args)
            streams = next_state.streams
            # Retain only small controls and threshold arrays. No candidate,
            # score, hash, or payload values are read back to steer the loop.
            round_status_snapshots.append({
                'controls': streams.controls,
                'epoch': streams.epoch,
                'threshold_a': streams.threshold_a,
                'threshold_b': streams.threshold_b,
                'threshold_active': streams.threshold_active,
                'error': next_state.error,
                'stop': next_state.stop,
            })
            return next_state, jobs

        compiled_calls = calls._replace(producer=producer_exe,
                                        consumer=observed_consumer)
        pool = ObservedRingPool(
            ring_count=RING_COUNT,
            candidate_capacity=CANDIDATE_CAPACITY,
            rank_count=RANKS,
        )
        print(f'RUN outer_ring_epochs={RING_EPOCHS}', flush=True)
        started = time.perf_counter()
        final_state, job_batches = run_sharded_frontier_depth(
            compiled_calls,
            pool,
            initial_state,
            frontier,
            problem.rank_counts,
            weights,
            generators,
            central,
            zobrist,
            depth=depth,
            beam=beam,
            force=force,
            neutral=neutral,
        )
        jax.block_until_ready(final_state)
        report['run_seconds'] = time.perf_counter() - started
        report['consumer_jobs_per_ring'] = len(job_batches)
        report['pool_after_run'] = pool.snapshot()
        report['outer_ring_wait_observations'] = pool.wait_observations
        report['round_status_history'], threshold_update_epochs = (
            _round_status_history(round_status_snapshots))
        report['threshold_update_epochs'] = threshold_update_epochs

        final_streams = final_state.streams
        epoch = np.asarray(final_streams.epoch)
        thresholds_a = np.asarray(final_streams.threshold_a)
        thresholds_b = np.asarray(final_streams.threshold_b)
        threshold_active = np.asarray(final_streams.threshold_active)
        selected_thresholds = []
        threshold_initialized = []
        for rank in range(RANKS):
            active = int(threshold_active[rank, 0, 0])
            selected = thresholds_a[rank] if active == 0 else thresholds_b[rank]
            selected_thresholds.append(int(selected[0, 0]))
            threshold_initialized.append(int(selected[1, 0]))
        report['terminal_controls'] = {
            'errors': np.asarray(final_state.error)[:, 0, 0].tolist(),
            'stops': np.asarray(final_state.stop)[:, 0, 0].tolist(),
            'selected_thresholds': selected_thresholds,
            'threshold_initialized': threshold_initialized,
            's5_completed_jobs': epoch[:, 0, 0].tolist(),
            's5_threshold_updates': epoch[:, 1, 0].tolist(),
        }
        if len(job_batches) != RING_EPOCHS:
            raise AssertionError(
                f'expected {RING_EPOCHS} completed ring consumers, got '
                f'{len(job_batches)}; terminal_controls={report["terminal_controls"]}')
        if threshold_update_epochs != [2]:
            raise AssertionError(
                'expected the capacity-driven exact request-2 update on ring 2 '
                f'after two rings fill A/B; observed {threshold_update_epochs}')
        if np.any(epoch[:, 0, 0] >= 100):
            raise AssertionError(
                'periodic threshold could have fired; request-2 attribution is ambiguous')

        if set(pool.oracle_samples) != set(ORACLE_EPOCHS):
            raise AssertionError(f'missing diagnostic ring captures: {sorted(pool.oracle_samples)}')
        report['producer_cpu_oracles'] = [
            _compare_producer_to_cpu(pool.oracle_samples[epoch], problem, epoch)
            for epoch in ORACLE_EPOCHS
        ]
        report['final_bank_cpu_oracle'] = _compare_final_banks_to_cpu(
            final_state, problem, selected_thresholds[0])

        wrap = next((event for event in pool.wait_observations
                     if event['epoch'] == RING_COUNT), None)
        if wrap is None:
            raise AssertionError('outer-ring reuse epoch was not reached')
        if wrap['state_after'] != 'Free':
            raise AssertionError(f'outer-ring slot was reused before release: {wrap}')
        report['outer_ring_wait_observations'] = pool.wait_observations
        report['ring_wrap'] = wrap
        report['consumer_pending_wait_observed'] = bool(
            wrap['consumer_pending_before_wait'])
        report['pool_after_drain'] = pool.snapshot()
        if any(state_name != 'Free' for _, state_name in pool.snapshot()):
            raise AssertionError(f'outer ring still owned after depth drain: {pool.snapshot()}')

        report['status'] = 'complete'
        report['exact'] = True
        _save(report, output)
        print(json.dumps(report, sort_keys=True), flush=True)
        return report
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        report['traceback'] = traceback.format_exc()
        _save(report, output)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source-head', default='unknown')
    parser.add_argument('--donor-head', default='unknown')
    parser.add_argument('--source-bundle-sha256', default='unknown')
    parser.add_argument('--rank-counts', type=int, nargs=RANKS)
    args = parser.parse_args()
    run_gate(args.output, source_head=args.source_head, donor_head=args.donor_head,
             source_bundle_sha256=args.source_bundle_sha256,
             rank_counts=args.rank_counts)


if __name__ == '__main__':
    main()
