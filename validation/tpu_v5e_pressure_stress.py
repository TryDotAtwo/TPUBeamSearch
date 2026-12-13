"""Exercise large, full A/B banks and repeated all-to-all S3 rounds on TPU v5e.

The result is a checkpointed JSON report. The host reference retains every
eight-word record and computes the exact A/B union cutoff independently.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
from itertools import count, islice
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import jax
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'src'))

from beam_pressure_fixture import empty_round_inputs
from test_beam_hash import oracle as hash_distribution
from tpu_beam_search.beam_runner import StreamRoundState, make_stream_round_call


RANKS = 8
BATCH = 128
PER_OWNER = BATCH // RANKS
INVALID = np.uint32(0xffffffff)
SALT = 0x243f6a8885a308d3


def owner_keys(owner: int, amount: int, upper: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    high = upper[1] | (upper[2] << 32)
    candidates = (key for key in count(16)
                  if hash_distribution(key | (upper[0] << 32), high, SALT) % RANKS == owner)
    return np.fromiter(islice(candidates, amount), dtype=np.uint32, count=amount)


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def fresh_inputs(capacity: int, beam_size: int):
    inputs = list(empty_round_inputs(RANKS, beam_size=beam_size))
    banks = np.zeros((RANKS, 1, 8, capacity), dtype=np.uint32)
    banks[:, :, 6, :] = INVALID
    inputs[0] = inputs[0]._replace(a=banks, b=banks.copy())
    return inputs


def compressible_case(capacity: int):
    unique = capacity // 4
    overlap = unique // 2
    union_count = unique + overlap
    scores = (np.arange(union_count, dtype=np.uint32) * 192) // union_count
    beam = RANKS * (union_count // 2) + 1
    union_scores = np.tile(scores, RANKS)
    physical_scores = np.tile(np.concatenate((scores[:unique], scores[overlap:])), RANKS)
    cutoff = int(np.partition(union_scores, beam - 1)[beam - 1])
    double_counted = int(np.partition(physical_scores, beam - 1)[beam - 1])
    if cutoff == double_counted:
        raise AssertionError('fixture must distinguish union and physical-bank counts')
    inputs = fresh_inputs(capacity, beam)
    state = inputs[0]
    expected = []
    for rank in range(RANKS):
        keys = owner_keys(rank, union_count)
        winners = []
        for bank_index, bank in enumerate((state.a, state.b)):
            start = 0 if bank_index == 0 else overlap
            ordinals = np.arange(start, start + unique, dtype=np.uint32)
            tiled = np.tile(ordinals, 4)
            rows = bank[rank, 0]
            rows[0] = keys[tiled]
            rows[4] = np.arange(capacity, dtype=np.uint32)
            rows[5] = 0xa1000000 | (rank << 8) | bank_index
            rows[6] = scores[tiled]
            rows[7] = (rank << 16) | (rank << 8) | (tiled & 0xff)
            keep = scores[ordinals] <= cutoff
            winners.append(rows[:, :unique].T[keep].copy())
        state.controls[rank, 0, 2:4, 0] = capacity
        expected.append(np.concatenate(winners))
    return inputs, expected, cutoff, double_counted


def tied_case(capacity: int):
    inputs = fresh_inputs(capacity, 1)
    state = inputs[0]
    for rank in range(RANKS):
        keys = owner_keys(rank, 2 * capacity)
        for bank_index, bank in enumerate((state.a, state.b)):
            rows = bank[rank, 0]
            rows[0] = keys[bank_index * capacity:(bank_index + 1) * capacity]
            rows[4] = np.arange(capacity, dtype=np.uint32)
            rows[5] = 0xb2000000 | (rank << 8) | bank_index
            rows[6] = 1
            rows[7] = (rank << 16) | (rank << 8) | (rows[4] & 0xff)
        state.controls[rank, 0, 2:4, 0] = capacity
    return inputs


def round_words(inputs, round_index: int):
    words, payload, counts = inputs[1:4]
    words.fill(0)
    words[:, 6, :] = INVALID
    payload.fill(0)
    arrivals = [[] for _ in range(RANKS)]
    for sender in range(RANKS):
        upper = (0x11000000 | (round_index << 8) | sender, 0x55667788, 0x99aabbcc)
        for owner in range(RANKS):
            first = owner * PER_OWNER
            last = first + PER_OWNER
            keys = owner_keys(owner, PER_OWNER, upper)
            words[sender, 0, first:last] = keys
            words[sender, 1:4, first:last] = np.asarray(upper, dtype=np.uint32)[:, None]
            words[sender, 4, first:last] = (round_index << 16) | (sender << 8) | np.arange(first, last)
            words[sender, 5, first:last] = 0xa5a50000 | sender
            words[sender, 6, first:last] = (np.arange(first, last) + sender + round_index) % 96
            words[sender, 7, first:last] = (np.arange(first, last) * 13 + sender) & 0xff
            payload[sender, 0, first:last] = np.arange(first, last)
            outgoing = words[sender, :, first:last].T.copy()
            outgoing[:, 7] |= (sender << 16) | (owner << 8)
            arrivals[owner].append(outgoing)
    counts[:, 0] = BATCH
    return [np.concatenate(items) for items in arrivals]


def sorted_records(records: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(records, dtype=np.uint32)
    return np.sort(contiguous.view(np.dtype((np.void, 32))).reshape(-1))


def check_round(state, error, expected, cutoff: int, capacity: int) -> None:
    np.testing.assert_array_equal(error[:, 0, 0], np.zeros(RANKS, dtype=np.uint32))
    for rank in range(RANKS):
        selected = int(state.threshold_active[rank, 0, 0])
        slot = (state.threshold_a, state.threshold_b)[selected][rank, :, 0]
        np.testing.assert_array_equal(slot, [cutoff, 1])
        control = state.controls[rank, 0, :, 0]
        assert control[7] == 0
        actual = []
        for bank_index, bank in enumerate((state.a, state.b)):
            clean = int(control[bank_index])
            dirty = int(control[bank_index + 2])
            used = clean + dirty
            assert 0 <= used <= capacity
            rows = bank[rank, 0].T
            actual.append(rows[:used])
            np.testing.assert_array_equal(rows[used:, 6], INVALID)
            np.testing.assert_array_equal(rows[used:, [0, 1, 2, 3, 4, 5, 7]], 0)
            hist_index = int(state.hist_active[rank, 0, bank_index])
            histogram = (state.hist_a, state.hist_b)[hist_index][rank, bank_index]
            expected_hist = np.bincount(rows[:clean, 6].astype(np.int64), minlength=384)
            np.testing.assert_array_equal(histogram, expected_hist)
        np.testing.assert_array_equal(sorted_records(np.concatenate(actual)), sorted_records(expected[rank]))


def make_executable(mesh, capacity: int, inputs):
    shard = jax.sharding.PartitionSpec('core')
    state_specs = StreamRoundState(*(shard,) * len(StreamRoundState._fields))
    round_call = make_stream_round_call(
        mesh, bins=259, period=2**31, clean_ready_threshold=capacity,
        dirty_trigger=capacity + 1, stream3_batch_candidates=BATCH,
        recv_slot_capacity=2 * BATCH, interpret=False,
    )

    def local(*args):
        result = round_call(*jax.tree.map(lambda value: value[0], args))
        return jax.tree.map(lambda value: value[None], result)

    mapped = jax.jit(jax.shard_map(
        local, mesh=mesh, in_specs=(state_specs, *(shard,) * 6),
        out_specs=(state_specs, shard, shard), check_vma=False,
    ))
    sharding = jax.sharding.NamedSharding(mesh, shard)
    executable = mapped.lower(*jax.device_put(inputs, sharding)).compile()

    def execute(args):
        return jax.device_get(executable(*jax.device_put(args, sharding)))

    return execute


def main():
    global RANKS, PER_OWNER
    parser = argparse.ArgumentParser()
    parser.add_argument('--capacity', type=int, default=4096)
    parser.add_argument('--rounds', type=int, default=40)
    parser.add_argument('--ranks', type=int, choices=(4, 8), default=8)
    parser.add_argument('--output', type=Path, default=Path('v5e-pressure-stress.json'))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    RANKS = args.ranks
    PER_OWNER = BATCH // RANKS
    if args.capacity < 1024 or args.capacity > 16384 or args.capacity & (args.capacity - 1):
        parser.error('capacity must be a power of two between 1024 and 16384')
    if not 1 <= args.rounds <= 255:
        parser.error('rounds must be between 1 and 255')
    inputs, expected, cutoff, double_counted = compressible_case(args.capacity)
    report = {
        'status': 'prepared', 'capacity': args.capacity, 'rounds_requested': args.rounds,
        'ranks': RANKS, 'records_in_full_banks': 2 * args.capacity * RANKS,
        'batch_per_rank': BATCH, 'incoming_per_rank': (RANKS - 1) * PER_OWNER,
        'global_beam': int(inputs[4][0, 0, 0]), 'expected_union_cutoff': cutoff,
        'incorrect_double_counted_cutoff': double_counted,
        'script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(), 'events': [],
    }
    # The archived manifest describes the initial upload. Pressure fixes may
    # have been copied later, so bind this run to its actual source files.
    tracked = sorted((ROOT / 'src').rglob('*.py'))
    tracked += [ROOT / 'tests' / 'beam_pressure_fixture.py',
                ROOT / 'tests' / 'test_beam_hash.py', Path(__file__).resolve()]
    report['source_sha256'] = {
        str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in tracked
    }
    manifest = ROOT / 'SHA256SUMS'
    if manifest.exists():
        report['initial_archive_manifest_sha256'] = sha256(manifest.read_bytes()).hexdigest()
    save_report(args.output, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if args.prepare_only:
        return
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != RANKS
                or len({d.id for d in devices}) != RANKS
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError(f'expected {RANKS} distinct v5e devices on one host: {devices}')
        report['runtime'] = {
            'python': platform.python_version(), 'jax': jax.__version__,
            'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
            'devices': [{'id': d.id, 'kind': d.device_kind, 'process': d.process_index}
                        for d in devices],
        }
        report['status'] = 'compiling'
        save_report(args.output, report)
        print(f'Compiling the {RANKS}-rank pressure round', flush=True)
        start = time.perf_counter()
        execute = make_executable(jax.sharding.Mesh(np.asarray(devices), ('core',)), args.capacity, inputs)
        report['compile_seconds'] = time.perf_counter() - start
        report['status'] = 'running'
        save_report(args.output, report)

        for round_index in range(args.rounds):
            incoming = round_words(inputs, round_index)
            for rank in range(RANKS):
                expected[rank] = np.concatenate((expected[rank], incoming[rank]))
            start = time.perf_counter()
            state, error, jobs = execute(inputs)
            elapsed = time.perf_counter() - start
            check_round(state, error, expected, cutoff, args.capacity)
            if np.any(jobs):
                raise AssertionError(f'unexpected ordinary S4 job in round {round_index}')
            inputs[0] = state
            report['events'].append({'case': 'admitted', 'round': round_index,
                                     'seconds': elapsed, 'records_per_rank': len(expected[0]),
                                     'controls': state.controls[:, 0, :, 0].tolist()})
            save_report(args.output, report)
            print(f'round {round_index + 1}/{args.rounds}: {len(expected[0])} records/rank, {elapsed:.3f}s', flush=True)

        tied = tied_case(args.capacity)
        round_words(tied, 0)
        before = tied[0]
        start = time.perf_counter()
        state, error, jobs = execute(tied)
        np.testing.assert_array_equal(error[:, 0, 0], np.ones(RANKS, dtype=np.uint32))
        np.testing.assert_array_equal(state.a, before.a)
        np.testing.assert_array_equal(state.b, before.b)
        np.testing.assert_array_equal(state.controls[:, 0, :4, 0],
            np.tile([args.capacity, args.capacity, 0, 0], (RANKS, 1)))
        np.testing.assert_array_equal(state.controls[:, 0, 7, 0], np.ones(RANKS, dtype=np.uint32))
        np.testing.assert_array_equal(jobs, 0)
        for rank in range(RANKS):
            selected = int(state.threshold_active[rank, 0, 0])
            np.testing.assert_array_equal((state.threshold_a, state.threshold_b)[selected][rank, :, 0], [1, 1])
        report['events'].append({'case': 'cutoff_ties_rejected_on_all_ranks',
                                 'seconds': time.perf_counter() - start})
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save_report(args.output, report)
        print(f'Report: {args.output} ({report["status"]})', flush=True)


if __name__ == '__main__':
    main()
