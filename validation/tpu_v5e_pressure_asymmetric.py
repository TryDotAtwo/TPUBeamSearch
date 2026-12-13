"""Large, asymmetric pre-S3 overflow on one physical eight-chip TPU v5e VM.

One rank's A/B banks contain distinct, cutoff-tied records while all other
ranks start empty and every rank has candidates to send. The host checks that
the common rejection leaves all records unchanged. ``--prepare-only`` checks
the host fixture without claiming any TPU execution.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'validation'))
import tpu_v5e_pressure_stress as stress


def make_case(capacity: int, overloaded_rank: int):
    inputs = stress.fresh_inputs(capacity, beam_size=1)
    state = inputs[0]
    keys = stress.owner_keys(overloaded_rank, 2 * capacity)
    if len(np.unique(keys)) != 2 * capacity:
        raise AssertionError('fixture hashes must all be distinct')
    for bank_index, bank in enumerate((state.a, state.b)):
        rows = bank[overloaded_rank, 0]
        rows[0] = keys[bank_index * capacity:(bank_index + 1) * capacity]
        rows[4] = np.arange(capacity, dtype=np.uint32)
        rows[5] = np.uint32(0xb2000000 | (overloaded_rank << 8) | bank_index)
        rows[6] = np.uint32(1)
        rows[7] = (overloaded_rank << 16) | (overloaded_rank << 8) | (rows[4] & 0xff)
    state.controls[overloaded_rank, 0, 2:4, 0] = capacity
    stress.round_words(inputs, 0)
    np.testing.assert_array_equal(inputs[3][:, 0], np.full(stress.RANKS, stress.BATCH))
    expected_counts = np.zeros((stress.RANKS, 4), np.uint32)
    expected_counts[overloaded_rank, 2:4] = capacity
    np.testing.assert_array_equal(state.controls[:, 0, :4, 0], expected_counts)
    for bank in (state.a, state.b):
        np.testing.assert_array_equal(bank[overloaded_rank, 0, 6], 1)
        for rank in range(stress.RANKS):
            if rank != overloaded_rank:
                np.testing.assert_array_equal(bank[rank, 0, 6], stress.INVALID)
    return inputs


def check_case(state, error, jobs, before, capacity: int, overloaded_rank: int):
    np.testing.assert_array_equal(error[:, 0, 0], np.ones(stress.RANKS, np.uint32))
    np.testing.assert_array_equal(state.a, before.a)
    np.testing.assert_array_equal(state.b, before.b)
    expected_counts = np.zeros((stress.RANKS, 4), np.uint32)
    expected_counts[overloaded_rank, :2] = capacity
    np.testing.assert_array_equal(state.controls[:, 0, :4, 0], expected_counts)
    np.testing.assert_array_equal(state.controls[:, 0, 7, 0], np.ones(stress.RANKS, np.uint32))
    np.testing.assert_array_equal(jobs, 0)
    for rank in range(stress.RANKS):
        selected = int(state.threshold_active[rank, 0, 0])
        slot = (state.threshold_a, state.threshold_b)[selected][rank, :, 0]
        np.testing.assert_array_equal(slot, [1, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capacity', type=int, default=16384)
    parser.add_argument('--ranks', type=int, choices=(4, 8), default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.capacity < 1024 or args.capacity > 16384 or args.capacity & (args.capacity - 1):
        parser.error('capacity must be a power of two between 1024 and 16384')
    stress.RANKS = args.ranks
    stress.PER_OWNER = stress.BATCH // args.ranks
    cases = [0, args.ranks - 1]
    tracked = sorted((ROOT / 'src').rglob('*.py'))
    tracked += [ROOT / 'tests' / 'beam_pressure_fixture.py', ROOT / 'tests' / 'test_beam_hash.py',
                ROOT / 'validation' / 'tpu_v5e_pressure_stress.py', Path(__file__).resolve()]
    report = {
        'status': 'preparing', 'ranks': args.ranks, 'capacity': args.capacity,
        'overloaded_rank_cases': cases, 'records_on_overloaded_rank': 2 * args.capacity,
        'initial_records_on_other_ranks': 0, 'score_cutoff': 1, 'global_beam': 1,
        'local_batch_per_rank': stress.BATCH, 'reserved_per_shard': 3 * stress.BATCH,
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked},
        'events': [],
    }
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(args.output.name + '.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(args.output)
    save()
    try:
        first = make_case(args.capacity, cases[0])
        report['status'] = 'prepared'
        save()
        if args.prepare_only:
            make_case(args.capacity, cases[1])
            report['prepared_rank_cases'] = cases
            return
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != args.ranks
                or len({d.id for d in devices}) != args.ranks
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError(f'expected {args.ranks} distinct v5e devices on one host: {devices}')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                             'libtpu': version('libtpu'),
                             'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        report['status'] = 'compiling'
        save()
        started = time.perf_counter()
        execute = stress.make_executable(jax.sharding.Mesh(np.asarray(devices), ('core',)),
                                         args.capacity, first)
        report['compile_seconds'] = time.perf_counter() - started
        report['status'] = 'running'
        save()
        for overloaded in cases:
            inputs = first if overloaded == cases[0] else make_case(args.capacity, overloaded)
            before = inputs[0]
            started = time.perf_counter()
            state, error, jobs = execute(inputs)
            check_case(state, error, jobs, before, args.capacity, overloaded)
            report['events'].append({'overloaded_rank': overloaded,
                                     'seconds': time.perf_counter() - started,
                                     'outcome': 'all_ranks_rejected_without_record_writes'})
            save()
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
