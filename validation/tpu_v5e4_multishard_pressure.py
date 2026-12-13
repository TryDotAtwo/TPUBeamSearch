"""Four-rank, two-shard A/B pressure and reservation test for one v5e-4.

Each physical bank starts full. The host oracle independently computes one
winner per full Hash128 across both banks and all ranks, and verifies the
published cutoff and every retained/incoming 8-word record. A second case
forces an irreducible tie overflow in only the last rank's last shard.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_runner import StreamRoundState, make_stream_round_call

RANKS, SHARDS, BATCH = 4, 2, 128
INVALID = np.uint32(0xffffffff)
OWNER_SALT, SHARD_SALT = 0x243f6a8885a308d3, 0x13198a2e03707344
MASK64 = (1 << 64) - 1


def _mix_scalar(value):
    value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & MASK64
    return value ^ (value >> 31)


def route_hash(row):
    """Independent Python-integer oracle for owner and logical shard."""
    lo = int(row[0]) | (int(row[1]) << 32)
    hi = int(row[2]) | (int(row[3]) << 32)
    common = lo ^ (((hi << 32) | (hi >> 32)) & MASK64) ^ _mix_scalar((hi + 0x9e3779b97f4a7c15) & MASK64)
    return _mix_scalar(common ^ OWNER_SALT) % RANKS, _mix_scalar(common ^ SHARD_SALT) % SHARDS


def _mix_vector(value):
    value = np.asarray(value, dtype=np.uint64)
    with np.errstate(over='ignore'):
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return value ^ (value >> np.uint64(31))


def route_keys(amount, upper=(0, 0, 0)):
    """Generate unique increasing low words for every owner/shard pair."""
    if amount <= 0:
        raise ValueError('positive amount required')
    collected = [[[] for _ in range(SHARDS)] for _ in range(RANKS)]
    counts = np.zeros((RANKS, SHARDS), np.int64)
    offset = 16
    while np.any(counts < amount):
        length = max(4096, amount * RANKS * SHARDS * 2)
        keys = np.arange(offset, offset + length, dtype=np.uint64)
        hi = np.uint64(int(upper[1]) | int(upper[2]) << 32)
        lo = keys | (np.uint64(upper[0]) << np.uint64(32))
        with np.errstate(over='ignore'):
            common = lo ^ ((hi << np.uint64(32)) | (hi >> np.uint64(32))) ^ _mix_vector(hi + np.uint64(0x9e3779b97f4a7c15))
        owners = _mix_vector(common ^ np.uint64(OWNER_SALT)) % np.uint64(RANKS)
        shards = _mix_vector(common ^ np.uint64(SHARD_SALT)) % np.uint64(SHARDS)
        for rank in range(RANKS):
            for shard in range(SHARDS):
                missing = amount - counts[rank, shard]
                if missing > 0:
                    selected = keys[(owners == rank) & (shards == shard)][:missing].astype(np.uint32)
                    collected[rank][shard].append(selected)
                    counts[rank, shard] += len(selected)
        offset += length
        if offset >= 1 << 32:
            raise ValueError('fixture low-word domain exhausted')
    return [[np.concatenate(collected[r][s]) for s in range(SHARDS)] for r in range(RANKS)]


def empty_inputs(capacity, beam_size):
    if type(capacity) is not int or not 1024 <= capacity <= 16384 or capacity & (capacity - 1):
        raise ValueError('capacity must be a power of two in [1024,16384]')
    def zeros(*shape):
        return np.zeros((RANKS, *shape), np.uint32)
    banks = zeros(SHARDS, 8, capacity)
    banks[:, :, 6] = INVALID
    state = StreamRoundState(banks, banks.copy(), zeros(SHARDS, 8, 128),
        zeros(2 * SHARDS, 384), zeros(2 * SHARDS, 384), zeros(1, 128),
        zeros(4, 128), zeros(2, 128), zeros(2, 128), zeros(1, 128))
    state.hist_active[:, 0, :2 * SHARDS] = [1, 0] * SHARDS
    state.threshold_a[:, :, 0] = [INVALID, 0]
    beam = zeros(2, 128)
    beam[:, 0, 0] = beam_size
    neutral = zeros(8, 128)
    neutral[:, 6] = INVALID
    return [state, neutral.copy(), zeros(1, 128), zeros(1), beam, zeros(1), neutral]


def _bank_winners(bank):
    winners = {}
    for row in bank.T:
        key = tuple(int(x) for x in row[:4])
        ordering = (int(row[6]), (int(row[5]) << 32) | int(row[4]), int(row[7]))
        if key not in winners or ordering < winners[key][0]:
            winners[key] = (ordering, row.copy())
    return winners


def _fill_arrivals(inputs, cutoff):
    words, payload, counts = inputs[1:4]
    result = [[[] for _ in range(SHARDS)] for _ in range(RANKS)]
    group = BATCH // (RANKS * SHARDS)
    for sender in range(RANKS):
        upper = (0x11000000 | sender, 0x55667788, 0x99aabbcc)
        keys = route_keys(group, upper)
        for rank in range(RANKS):
            for shard in range(SHARDS):
                start = (rank * SHARDS + shard) * group
                end = start + group
                pos = np.arange(start, end, dtype=np.uint32)
                words[sender, 0, start:end] = keys[rank][shard]
                words[sender, 1:4, start:end] = np.asarray(upper, np.uint32)[:, None]
                words[sender, 4, start:end] = (sender << 8) | pos
                words[sender, 5, start:end] = 0xa5a50000 | sender
                words[sender, 6, start:end] = (pos + sender) % max(1, cutoff)
                words[sender, 7, start:end] = (pos * 13 + sender) & 255
                payload[sender, 0, start:end] = pos
                rows = words[sender, :, start:end].T.copy()
                rows[:, 7] |= (sender << 16) | (rank << 8)
                result[rank][shard].append(rows)
        counts[sender, 0] = BATCH
    return [[np.concatenate(result[r][s]) for s in range(SHARDS)] for r in range(RANKS)]


def admission_fixture(capacity=16384):
    unique = capacity // 4
    overlap = unique // 2
    logical_count = unique + overlap
    beam = RANKS * SHARDS * (logical_count // 2) + 1
    inputs = empty_inputs(capacity, beam)
    state = inputs[0]
    keys = route_keys(logical_count)
    base = (np.arange(logical_count, dtype=np.uint32) * 192) // logical_count
    for rank in range(RANKS):
        for shard in range(SHARDS):
            for bank_no, bank in enumerate((state.a, state.b)):
                start = 0 if bank_no == 0 else overlap
                ordinals = np.tile(np.arange(start, start + unique, dtype=np.uint32), 4)
                rows = bank[rank, shard]
                rows[0] = keys[rank][shard][ordinals]
                rows[4] = np.arange(capacity, dtype=np.uint32)
                rows[5] = 0xa1000000 | (rank << 12) | (shard << 8) | bank_no
                score = base[ordinals]
                rows[6] = np.where((bank_no == 1) & (ordinals < unique),
                                   np.maximum(score, 7) - 7, score)
                rows[7] = (rank << 16) | (rank << 8) | (ordinals & 255)
            state.controls[rank, shard, 2:4, 0] = capacity
    winners, union, physical = [], {}, []
    for rank in range(RANKS):
        rank_winners = []
        for shard in range(SHARDS):
            banks = [_bank_winners(bank[rank, shard]) for bank in (state.a, state.b)]
            rank_winners.append(banks)
            for bank in banks:
                for key, (order, _) in bank.items():
                    union[key] = min(union.get(key, order[0]), order[0])
                    physical.append(order[0])
        winners.append(rank_winners)
    union_scores = np.fromiter(union.values(), dtype=np.uint32)
    physical_scores = np.asarray(physical, np.uint32)
    cutoff = int(np.partition(union_scores, beam - 1)[beam - 1])
    physical_cutoff = int(np.partition(physical_scores, beam - 1)[beam - 1])
    if cutoff == physical_cutoff:
        raise AssertionError('fixture does not distinguish cross-bank deduplication')
    residents = [[[np.asarray([row for order, row in winners[r][s][b].values()
                               if order[0] <= cutoff], np.uint32).reshape(-1, 8)
                   for b in range(2)] for s in range(SHARDS)] for r in range(RANKS)]
    arrivals = _fill_arrivals(inputs, cutoff)
    return inputs, {'cutoff': cutoff, 'incorrect_physical_cutoff': physical_cutoff,
        'union_count': len(union), 'cross_bank_duplicates': len(physical_scores) - len(union),
        'residents': residents, 'arrivals': arrivals}


def tie_fixture(capacity=16384, rank=3, shard=1):
    if not 0 <= rank < RANKS or not 0 <= shard < SHARDS:
        raise ValueError('invalid overloaded pair')
    inputs = empty_inputs(capacity, 1)
    state = inputs[0]
    keys = route_keys(2 * capacity)[rank][shard]
    for bank_no, bank in enumerate((state.a, state.b)):
        rows = bank[rank, shard]
        rows[0] = keys[bank_no * capacity:(bank_no + 1) * capacity]
        rows[4] = np.arange(capacity, dtype=np.uint32)
        rows[5] = 0xb2000000 | (rank << 12) | (shard << 8) | bank_no
        rows[6] = 1
        rows[7] = (rank << 16) | (rank << 8) | (rows[4] & 255)
    state.controls[rank, shard, 2:4, 0] = capacity
    _fill_arrivals(inputs, 1)
    return inputs


def _sorted_records(rows):
    rows = np.ascontiguousarray(rows, dtype=np.uint32)
    return np.sort(rows.view(np.dtype((np.void, 32))).reshape(-1))


def check_admission(state, error, jobs, expected, capacity):
    np.testing.assert_array_equal(error[:, 0, 0], np.zeros(RANKS, np.uint32))
    np.testing.assert_array_equal(jobs, 0)
    np.testing.assert_array_equal(state.epoch[:, 1, 0], np.ones(RANKS, np.uint32))
    for rank in range(RANKS):
        selected = int(state.threshold_active[rank, 0, 0])
        np.testing.assert_array_equal((state.threshold_a, state.threshold_b)[selected][rank, :, 0],
                                      [expected['cutoff'], 1])
        for shard in range(SHARDS):
            control = state.controls[rank, shard, :, 0]
            assert int(control[7]) == 0
            actual = []
            for bank_no, bank in enumerate((state.a, state.b)):
                clean, dirty = int(control[bank_no]), int(control[bank_no + 2])
                assert 0 <= clean <= clean + dirty <= capacity
                rows = bank[rank, shard].T
                actual.append(rows[:clean + dirty])
                np.testing.assert_array_equal(rows[clean + dirty:, 6], INVALID)
                which = int(state.hist_active[rank, 0, 2 * shard + bank_no])
                hist = (state.hist_a, state.hist_b)[which][rank, 2 * shard + bank_no]
                np.testing.assert_array_equal(hist, np.bincount(rows[:clean, 6], minlength=384))
            wanted = np.concatenate((*expected['residents'][rank][shard], expected['arrivals'][rank][shard]))
            np.testing.assert_array_equal(_sorted_records(np.concatenate(actual)), _sorted_records(wanted))


def check_ties(state, error, jobs, before, capacity, rank=3, shard=1):
    np.testing.assert_array_equal(error[:, 0, 0], np.ones(RANKS, np.uint32))
    np.testing.assert_array_equal(state.a, before.a)
    np.testing.assert_array_equal(state.b, before.b)
    counts = np.zeros((RANKS, SHARDS, 4), np.uint32)
    counts[rank, shard, :2] = capacity
    np.testing.assert_array_equal(state.controls[:, :, :4, 0], counts)
    np.testing.assert_array_equal(state.controls[:, :, 7, 0], np.ones((RANKS, SHARDS), np.uint32))
    np.testing.assert_array_equal(jobs, 0)
    for r in range(RANKS):
        selected = int(state.threshold_active[r, 0, 0])
        np.testing.assert_array_equal((state.threshold_a, state.threshold_b)[selected][r, :, 0], [1, 1])


def make_executable(devices, inputs, capacity):
    import jax

    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    state_specs = StreamRoundState(*(part,) * len(StreamRoundState._fields))
    round_ = make_stream_round_call(mesh, bins=259, period=2**31,
        clean_ready_threshold=capacity, dirty_trigger=capacity + 1,
        stream3_batch_candidates=BATCH, recv_slot_capacity=2 * BATCH, interpret=False)

    def local(*args):
        return jax.tree.map(lambda value: value[None],
                            round_(*jax.tree.map(lambda value: value[0], args)))

    mapped = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(state_specs, *(part,) * 6), out_specs=(state_specs, part, part), check_vma=False))
    sharding = jax.sharding.NamedSharding(mesh, part)
    executable = mapped.lower(*jax.device_put(inputs, sharding)).compile()

    def execute(args):
        return jax.device_get(executable(*jax.device_put(args, sharding)))
    return execute


def main():
    import jax

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capacity', type=int, default=16384)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh output path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'initializing', 'scope': 'two-shard pressure/round, not a full search',
              'ranks': RANKS, 'shards_per_rank': SHARDS, 'capacity': args.capacity,
              'bank_records_before_admission': RANKS * SHARDS * 2 * args.capacity,
              'batch_per_rank': BATCH, 'reserved_per_shard': BATCH * 3, 'events': [],
              'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                                for p in [*sorted((ROOT / 'src').rglob('*.py')), Path(__file__).resolve()]}}

    def save():
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temp.replace(args.output)

    save()
    try:
        inputs, expected = admission_fixture(args.capacity)
        ties = tie_fixture(args.capacity)
        report.update(status='prepared', union_unique=expected['union_count'],
            cross_bank_duplicates=expected['cross_bank_duplicates'],
            expected_union_cutoff=expected['cutoff'],
            incorrect_physical_cutoff=expected['incorrect_physical_cutoff'],
            global_beam=int(inputs[4][0, 0, 0]), arrivals=RANKS * BATCH,
            asymmetric_overloaded_pair=[3, 1])
        save()
        if args.prepare_only:
            return
        devices = tuple(jax.local_devices(backend='tpu'))
        if (jax.process_count() != 1 or len(devices) != RANKS or len({d.id for d in devices}) != RANKS
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError(f'expected four distinct v5e devices: {devices}')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
            'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        report['status'] = 'compiling'
        save()
        start = time.perf_counter()
        execute = make_executable(devices, inputs, args.capacity)
        report['compile_seconds'] = time.perf_counter() - start
        report['status'] = 'running'
        save()
        start = time.perf_counter()
        state, error, jobs = execute(inputs)
        check_admission(state, error, jobs, expected, args.capacity)
        report['events'].append({'case': 'exact_cross_bank_union_and_incoming', 'status': 'passed',
            'seconds': time.perf_counter() - start, 'cutoff': expected['cutoff'],
            'checked_initial_and_incoming_records': sum(len(bank) for rank in expected['residents']
                                                        for shard in rank for bank in shard) + RANKS * BATCH})
        save()
        start = time.perf_counter()
        state, error, jobs = execute(ties)
        check_ties(state, error, jobs, ties[0], args.capacity)
        report['events'].append({'case': 'asymmetric_ties_rejected_before_incoming',
            'status': 'passed', 'seconds': time.perf_counter() - start,
            'overloaded_pair': [3, 1], 'rejected_ranks': RANKS})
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
