"""Four-device physical gate for the full Stream3 pressure round.

This checks the large bounded request-2 path and one complete local/remote
collector round. It is not a full beam search, eight-chip validation, or speed
claim. All rank decisions and data movement execute inside the TPU program.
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

from tpu_beam_search.beam_runner import StreamRoundState, make_stream_round_call
from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call
from tpu_beam_search.beam_types import pack_candidates


RANKS = 4
BANK_CAPACITY = 8192
CANDIDATE_CAPACITY = 2048
RECEIVE_CAPACITY = 6144
BINS = 16384
BEAM_SUCCESS = RANKS * CANDIDATE_CAPACITY
BEAM_OVERFLOW = RANKS * 2 * BANK_CAPACITY


@dataclass(frozen=True)
class PressureCase:
    state: StreamRoundState
    words: np.ndarray
    payload: np.ndarray
    count: np.ndarray
    beam: np.ndarray
    force: np.ndarray
    neutral: np.ndarray
    metadata: dict


def _mix64(value):
    mask = (1 << 64) - 1
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9 & mask
    value = (value ^ (value >> 27)) * 0x94d049bb133111eb & mask
    return value ^ (value >> 31)


def _owner(hash128, ranks):
    mask = (1 << 64) - 1
    low = hash128 & mask
    high = (hash128 >> 64) & mask
    swapped_high = ((high & 0xffffffff) << 32) | (high >> 32)
    added = (high + 0x9e3779b97f4a7c15) & mask
    mixed = _mix64(low ^ swapped_high ^ 0x243f6a8885a308d3 ^ _mix64(added))
    return mixed & (ranks - 1) if ranks & (ranks - 1) == 0 else mixed % ranks


def _route_hash_buckets():
    targets = [2 * BANK_CAPACITY] * RANKS
    targets[0] += RANKS * CANDIDATE_CAPACITY
    buckets = [[] for _ in range(RANKS)]
    value = 1
    while any(len(bucket) < target for bucket, target in zip(buckets, targets)):
        owner = _owner(value, RANKS)
        if len(buckets[owner]) < targets[owner]:
            buckets[owner].append(value)
        value += 1
        if value >= 1 << 32:
            raise RuntimeError('failed to construct deterministic owner fixtures')
    return buckets


def _pack_bank(hashes, scores, *, rank, bank):
    parents = [((rank * 2 + bank) << 32) | index
               for index in range(len(hashes))]
    return pack_candidates(hashes, parents, scores, [0] * len(hashes),
                           capacity=BANK_CAPACITY)


def _case(*, scenario, buckets):
    banks_a, banks_b = [], []
    words, payload, count, neutral = [], [], [], []
    for rank in range(RANKS):
        a_hashes = buckets[rank][:BANK_CAPACITY]
        if scenario == 'success':
            b_hashes = a_hashes
            scores_a = list(range(BANK_CAPACITY))
            scores_b = list(range(BANK_CAPACITY, 2 * BANK_CAPACITY))
        else:
            b_hashes = buckets[rank][BANK_CAPACITY:2 * BANK_CAPACITY]
            scores_a = [0] * BANK_CAPACITY
            scores_b = [0] * BANK_CAPACITY
        banks_a.append(_pack_bank(a_hashes, scores_a, rank=rank, bank=0))
        banks_b.append(_pack_bank(b_hashes, scores_b, rank=rank, bank=1))

        source_hashes = buckets[0][2 * BANK_CAPACITY
            + rank * CANDIDATE_CAPACITY:
            2 * BANK_CAPACITY + (rank + 1) * CANDIDATE_CAPACITY]
        source_parents = [((rank + 1) << 40) | index
                          for index in range(CANDIDATE_CAPACITY)]
        words.append(pack_candidates(source_hashes, source_parents,
                                     [0] * CANDIDATE_CAPACITY,
                                     [0] * CANDIDATE_CAPACITY,
                                     capacity=CANDIDATE_CAPACITY))
        payload.append(np.arange(rank * CANDIDATE_CAPACITY,
                                 (rank + 1) * CANDIDATE_CAPACITY,
                                 dtype=np.uint32)[None])
        count.append(np.asarray([CANDIDATE_CAPACITY], np.uint32))
        neutral_words = np.zeros((8, CANDIDATE_CAPACITY), np.uint32)
        neutral_words[6] = np.uint32(0xffffffff)
        neutral.append(neutral_words)

    controls = np.zeros((RANKS, 1, 8, 128), np.uint32)
    controls[:, 0, 0, 0] = BANK_CAPACITY
    controls[:, 0, 1, 0] = BANK_CAPACITY
    hist_a = np.zeros((RANKS, 2, BINS), np.uint32)
    hist_b = np.zeros_like(hist_a)
    hist_active = np.zeros((RANKS, 1, 128), np.uint32)
    epoch = np.zeros((RANKS, 4, 128), np.uint32)
    threshold_a = np.zeros((RANKS, 2, 128), np.uint32)
    threshold_b = np.zeros_like(threshold_a)
    threshold_active = np.zeros((RANKS, 1, 128), np.uint32)
    state = StreamRoundState(
        np.stack(banks_a)[:, None], np.stack(banks_b)[:, None], controls,
        hist_a, hist_b, hist_active, epoch, threshold_a, threshold_b,
        threshold_active)

    beam_count = BEAM_SUCCESS if scenario == 'success' else BEAM_OVERFLOW
    beam = np.zeros((2, 128), np.uint32)
    beam[0, 0] = np.uint32(beam_count)
    metadata = dict(
        scenario=scenario,
        ranks=RANKS,
        bank_capacity=BANK_CAPACITY,
        candidate_capacity=CANDIDATE_CAPACITY,
        receive_capacity=RECEIVE_CAPACITY,
        required=BANK_CAPACITY,
        bins=BINS,
        beam_count=beam_count,
    )
    return PressureCase(
        state=state,
        words=np.stack(words),
        payload=np.stack(payload),
        count=np.stack(count),
        beam=beam,
        force=np.zeros((1,), np.uint32),
        neutral=np.stack(neutral),
        metadata=metadata)


def build_pressure_cases():
    """Create matched large success/fail-closed fixtures without TPU runtime."""
    buckets = _route_hash_buckets()
    return _case(scenario='success', buckets=buckets), _case(
        scenario='overflow', buckets=buckets)


def _state_specs(P):
    return StreamRoundState(
        P('core', None, None, None), P('core', None, None, None),
        P('core', None, None, None), P('core', None, None),
        P('core', None, None), P('core', None, None),
        P('core', None, None), P('core', None, None),
        P('core', None, None), P('core', None, None))


def _drop_rank_axis(state):
    return jax.tree.map(lambda value: value[0], state)


def _add_rank_axis(state):
    return jax.tree.map(lambda value: value[None, ...], state)


def _versions(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _save(report, output):
    path = output / 'beam_stream_round_physical_gate.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding='utf-8')
    temporary.replace(path)


def _place(case, mesh, state_specs):
    from jax.sharding import NamedSharding, PartitionSpec
    state_sharding = StreamRoundState(*(
        NamedSharding(mesh, spec) for spec in state_specs))
    return (
        jax.device_put(case.state, state_sharding),
        jax.device_put(case.words, NamedSharding(mesh, PartitionSpec('core', None, None))),
        jax.device_put(case.payload, NamedSharding(mesh, PartitionSpec('core', None, None))),
        jax.device_put(case.count, NamedSharding(mesh, PartitionSpec('core', None))),
        jax.device_put(case.beam, NamedSharding(mesh, PartitionSpec())),
        jax.device_put(case.force, NamedSharding(mesh, PartitionSpec())),
        jax.device_put(case.neutral, NamedSharding(mesh, PartitionSpec('core', None, None))),
    )


def _selected_threshold(state):
    active = np.asarray(state.threshold_active)[:, 0, 0]
    ta = np.asarray(state.threshold_a)[:, 0, 0]
    tb = np.asarray(state.threshold_b)[:, 0, 0]
    return np.where(active == 0, ta, tb)


def _assert_bounded(state, *, expected_a, expected_b):
    controls = np.asarray(state.controls)
    clean_a, clean_b = controls[:, 0, 0, 0], controls[:, 0, 1, 0]
    dirty_a, dirty_b = controls[:, 0, 2, 0], controls[:, 0, 3, 0]
    if np.any(clean_a.astype(np.uint64) + dirty_a > BANK_CAPACITY):
        raise AssertionError('A bank exceeded its physical capacity')
    if np.any(clean_b.astype(np.uint64) + dirty_b > BANK_CAPACITY):
        raise AssertionError('B bank exceeded its physical capacity')
    np.testing.assert_array_equal(clean_a, expected_a)
    np.testing.assert_array_equal(clean_b, expected_b)


def _assert_staged_success(state, jobs, *, remote_count):
    # The pressured fixture keeps 2048 distinct old A rows per rank.
    # Only rank 0 gets new rows: local in A before its S4 claim, peer in B.
    _assert_bounded(state, expected_a=[4096, 2048, 2048, 2048],
                    expected_b=[0] * RANKS)
    controls = np.asarray(state.controls)[:, 0, :, 0]
    np.testing.assert_array_equal(controls[:, 2], [0] * RANKS)
    np.testing.assert_array_equal(controls[:, 3], [remote_count, 0, 0, 0])
    np.testing.assert_array_equal(controls[:, 6], [1, 0, 0, 0])
    np.testing.assert_array_equal(np.asarray(jobs)[:, 0, :, 0],
                                  [[1, 0], [0, 0], [0, 0], [0, 0]])


def _assert_tree_equal(left, right):
    left_leaves = jax.tree.leaves(left)
    right_leaves = jax.tree.leaves(right)
    if len(left_leaves) != len(right_leaves):
        raise AssertionError('pressure and already-prepared rounds changed output ABI')
    for index, (a, b) in enumerate(zip(left_leaves, right_leaves, strict=True)):
        if not np.array_equal(np.asarray(a), np.asarray(b)):
            raise AssertionError(f'pressure and pre-reserved round differ at output leaf {index}')


def run_gate(output, *, source_head='unknown', donor_head='unknown'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        status='running', exact=False,
        source_head=source_head, donor_head=donor_head,
        scope=('four physical TPU devices; maximum exact A/B pressure geometry; '
               'full serialized Stream3 local+remote round; no full search, '
               'eight-chip acceptance, or speed claim'),
        jax=jax.__version__, jaxlib=_versions('jaxlib'), libtpu=_versions('libtpu'),
        cases=[])
    _save(report, output)
    try:
        devices = jax.devices()
        if len(devices) != RANKS or any(device.platform != 'tpu' for device in devices):
            raise RuntimeError('requires exactly four physical TPU devices (v5e-4)')
        report['devices'] = [dict(id=device.id, kind=device.device_kind,
                                  process_index=device.process_index)
                             for device in devices]
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        P = jax.sharding.PartitionSpec
        state_specs = _state_specs(P)

        fixture_start = time.perf_counter()
        success, overflow = build_pressure_cases()
        report['fixture_seconds'] = time.perf_counter() - fixture_start
        report['fixture_metadata'] = success.metadata

        preflight = make_stream3_preflight_call(
            mesh, bins=BINS, candidate_capacity=CANDIDATE_CAPACITY,
            receive_capacity=RECEIVE_CAPACITY, clean_ready_threshold=4096,
            dirty_trigger=1, period=1, pin_write_buffer=False, interpret=False)
        def local_preflight(state, beam):
            updated, admitted, error = preflight(_drop_rank_axis(state), beam)
            return _add_rank_axis(updated), admitted, error[None, ...]
        distributed_preflight = jax.shard_map(
            local_preflight, mesh=mesh,
            in_specs=(state_specs, P()),
            out_specs=(state_specs, P(), P('core', None, None)),
            check_vma=False)
        preflight_fn = jax.jit(distributed_preflight)

        round_call = make_stream_round_call(
            mesh, bins=BINS, period=1, clean_ready_threshold=4096,
            dirty_trigger=1, candidate_capacity=CANDIDATE_CAPACITY,
            receive_capacity=RECEIVE_CAPACITY, interpret=False)
        def local_round(state, words, payload, count, beam, force, neutral):
            updated, error, jobs = round_call(
                _drop_rank_axis(state), words[0], payload[0], count[0],
                beam, force, neutral[0])
            return _add_rank_axis(updated), error[None, ...], jobs[None, ...]
        distributed_round = jax.shard_map(
            local_round, mesh=mesh,
            in_specs=(state_specs, P('core', None, None),
                      P('core', None, None), P('core', None), P(), P(),
                      P('core', None, None)),
            out_specs=(state_specs, P('core', None, None),
                       P('core', None, None, None)),
            check_vma=False)
        round_fn = jax.jit(distributed_round)

        success_args = _place(success, mesh, state_specs)
        overflow_args = _place(overflow, mesh, state_specs)

        print('COMPILE preflight', flush=True)
        start = time.perf_counter()
        preflight_exe = preflight_fn.lower(success_args[0], success_args[4]).compile()
        report['preflight_compile_seconds'] = time.perf_counter() - start
        (output / 'pressure_preflight.hlo.txt').write_text(preflight_exe.as_text(),
                                                           encoding='utf-8')

        print('COMPILE stream_round', flush=True)
        start = time.perf_counter()
        round_exe = round_fn.lower(*success_args).compile()
        report['stream_round_compile_seconds'] = time.perf_counter() - start
        (output / 'stream_round.hlo.txt').write_text(round_exe.as_text(),
                                                    encoding='utf-8')
        _save(report, output)

        print('RUN pressure_preflight_success', flush=True)
        start = time.perf_counter()
        prepared, admitted, preflight_error = jax.block_until_ready(
            preflight_exe(success_args[0], success_args[4]))
        admitted_value = int(np.asarray(admitted))
        error_values = np.asarray(preflight_error)[:, 0, 0]
        observed_controls = np.asarray(prepared.controls)
        report['preflight_observed'] = dict(
            admitted=admitted_value,
            errors=error_values.tolist(),
            selected_threshold=_selected_threshold(prepared).tolist(),
            threshold_active=np.asarray(prepared.threshold_active)[:,0,0].tolist(),
            threshold_a=np.asarray(prepared.threshold_a)[:,:,0].tolist(),
            threshold_b=np.asarray(prepared.threshold_b)[:,:,0].tolist(),
            clean_a=observed_controls[:,0,0,0].tolist(),
            clean_b=observed_controls[:,0,1,0].tolist(),
            dirty_a=observed_controls[:,0,2,0].tolist(),
            dirty_b=observed_controls[:,0,3,0].tolist(),
            sticky_fatal=observed_controls[:,0,7,0].tolist())
        _save(report, output)
        _assert_bounded(prepared, expected_a=np.full(RANKS, 2048, np.uint32),
                        expected_b=np.zeros(RANKS, np.uint32))
        if admitted_value != 1 or np.any(error_values):
            raise AssertionError('large request-2 pressure preflight did not admit all ranks')
        np.testing.assert_array_equal(np.asarray(prepared.controls)[:, 0, 6, 0],
                                      np.zeros(RANKS, np.uint32))
        np.testing.assert_array_equal(_selected_threshold(prepared),
                                      np.full(RANKS, 2047, np.uint32))
        report['preflight_success'] = dict(
            admitted=admitted_value, errors=error_values.tolist(),
            selected_threshold=_selected_threshold(prepared).tolist(),
            clean_a=np.asarray(prepared.controls)[:, 0, 0, 0].tolist(),
            clean_b=np.asarray(prepared.controls)[:, 0, 1, 0].tolist(),
            execute_seconds=time.perf_counter() - start)
        _save(report, output)

        print('RUN integrated_round_pressure_success', flush=True)
        start = time.perf_counter()
        pressure_result = jax.block_until_ready(round_exe(*success_args))
        pressure_seconds = time.perf_counter() - start
        print('RUN integrated_round_pre_reserved_control', flush=True)
        prepared_args = (prepared, *success_args[1:])
        control_result = jax.block_until_ready(round_exe(*prepared_args))
        _assert_tree_equal(pressure_result, control_result)
        state, error, jobs = pressure_result
        round_errors = np.asarray(error)[:, 0, 0]
        if np.any(round_errors):
            raise AssertionError('large integrated pressure round returned an error')
        _assert_staged_success(state, jobs, remote_count=RECEIVE_CAPACITY)
        report['integrated_success'] = dict(
            exact_equivalent_to_pre_reserved_control=True,
            errors=round_errors.tolist(),
            clean_a=np.asarray(state.controls)[:, 0, 0, 0].tolist(),
            clean_b=np.asarray(state.controls)[:, 0, 1, 0].tolist(),
            dirty_a=np.asarray(state.controls)[:, 0, 2, 0].tolist(),
            dirty_b=np.asarray(state.controls)[:, 0, 3, 0].tolist(),
            s4_jobs_lane0=np.asarray(jobs)[:, 0, 0, 0].tolist(),
            execute_seconds=pressure_seconds)
        _save(report, output)

        print('RUN integrated_round_pressure_overflow', flush=True)
        start = time.perf_counter()
        overflow_result = jax.block_until_ready(round_exe(*overflow_args))
        overflow_state, overflow_error, overflow_jobs = overflow_result
        overflow_errors = np.asarray(overflow_error)[:, 0, 0]
        np.testing.assert_array_equal(overflow_errors, np.ones(RANKS, np.uint32))
        np.testing.assert_array_equal(np.asarray(overflow_state.controls)[:, 0, 7, 0],
                                      np.ones(RANKS, np.uint32))
        _assert_bounded(overflow_state,
                        expected_a=np.full(RANKS, BANK_CAPACITY, np.uint32),
                        expected_b=np.full(RANKS, BANK_CAPACITY, np.uint32))
        if np.asarray(overflow_jobs).any():
            raise AssertionError('fail-closed pressure overflow launched S4 work')
        report['integrated_overflow'] = dict(
            common_errors=overflow_errors.tolist(), sticky_fatal=True,
            clean_a=np.asarray(overflow_state.controls)[:, 0, 0, 0].tolist(),
            clean_b=np.asarray(overflow_state.controls)[:, 0, 1, 0].tolist(),
            s4_jobs_nonzero=False,
            execute_seconds=time.perf_counter() - start)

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
    args = parser.parse_args()
    run_gate(args.output, source_head=args.source_head, donor_head=args.donor_head)


if __name__ == '__main__':
    main()
