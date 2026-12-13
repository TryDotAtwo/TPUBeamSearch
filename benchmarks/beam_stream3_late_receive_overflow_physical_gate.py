"""Four-v5e physical gate for late aggregate S3 receive overflow.

The fixture has a full prior A/B state that request 2 reduces to an exact
threshold, then 8,192 producer records route to owner 0. A 6,143-record remote
limit admits the local append and preflight reservation but rejects the actual
6,144-record peer aggregate. The gate checks round rollback, zero S4/S5 commit,
and a clean retry in the same compiled TPU session.
"""
from dataclasses import replace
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

from benchmarks import beam_stream_round_physical_gate as stream_gate
from tpu_beam_search.beam_runner import make_stream_round_call
from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call
from tpu_beam_search.beam_types import unpack_candidates


RANKS = stream_gate.RANKS
BANK_CAPACITY = stream_gate.BANK_CAPACITY
CANDIDATE_CAPACITY = stream_gate.CANDIDATE_CAPACITY
BINS = stream_gate.BINS
RECEIVE_LIMIT = 3 * CANDIDATE_CAPACITY - 1


def _case_with_rank3_count(base, *, scenario, rank3_count):
    counts = np.asarray(base.count, dtype=np.uint32).copy()
    counts[3, 0] = np.uint32(rank3_count)
    expected_remote = int(counts[1:, 0].sum(dtype=np.uint64))
    metadata = {
        **base.metadata,
        'scenario': scenario,
        'receive_limit': RECEIVE_LIMIT,
        'expected_local_to_rank0': int(counts[0, 0]),
        'expected_remote_to_rank0': expected_remote,
    }
    return replace(base, count=counts, metadata=metadata)


def build_cases():
    """Return exact-cap, one-spare, and cap-plus-one actual receive cases."""
    base, _ = stream_gate.build_pressure_cases()
    exact = _case_with_rank3_count(
        base, scenario='receive_limit_exact', rank3_count=CANDIDATE_CAPACITY - 1)
    one_spare = _case_with_rank3_count(
        base, scenario='receive_limit_plus_one', rank3_count=CANDIDATE_CAPACITY - 2)
    overflow = _case_with_rank3_count(
        base, scenario='receive_limit_minus_one', rank3_count=CANDIDATE_CAPACITY)
    return exact, one_spare, overflow


def _independent_route_summary(case):
    per_source = []
    incoming = np.zeros((RANKS,), dtype=np.uint64)
    local = np.zeros((RANKS,), dtype=np.uint64)
    for source in range(RANKS):
        hashes, _, _, _ = unpack_candidates(
            case.words[source], count=int(case.count[source, 0]))
        counts = np.zeros((RANKS,), dtype=np.uint64)
        for value in hashes:
            counts[stream_gate._owner(value, RANKS)] += 1
        per_source.append(counts.tolist())
        local[source] = counts[source]
        incoming += counts
    incoming -= local
    if any(any(row[rank] for rank in range(RANKS) if rank != 0)
           for row in per_source):
        raise AssertionError('fixture unexpectedly routes a candidate away from owner 0')
    if incoming.tolist() != [case.metadata['expected_remote_to_rank0'], 0, 0, 0]:
        raise AssertionError('independent source/owner routing disagrees with fixture metadata')
    return {
        'source_to_owner_counts': per_source,
        'owner_local_counts': local.tolist(),
        'aggregate_remote_by_receiver': incoming.tolist(),
    }


def _sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _versions(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _save(report, output):
    path = output / 'beam_stream3_late_receive_overflow_physical_gate.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding='utf-8')
    temporary.replace(path)


def _make_calls(mesh, state_specs):
    from jax.sharding import PartitionSpec as P

    round_call = make_stream_round_call(
        mesh, bins=BINS, period=1, clean_ready_threshold=4096,
        dirty_trigger=1, candidate_capacity=CANDIDATE_CAPACITY,
        receive_capacity=RECEIVE_LIMIT,
        max_live_candidates=CANDIDATE_CAPACITY,
        bank_capacity=BANK_CAPACITY, interpret=False)

    def local_round(state, words, payload, count, beam, force, neutral):
        updated, error, jobs = round_call(
            jax.tree.map(lambda value: value[0], state),
            words[0], payload[0], count[0], beam, force, neutral[0])
        return (jax.tree.map(lambda value: value[None, ...], updated),
                error[None, ...], jobs[None, ...])

    round_fn = jax.jit(jax.shard_map(
        local_round, mesh=mesh,
        in_specs=(state_specs, P('core', None, None), P('core', None, None),
                  P('core', None), P(), P(), P('core', None, None)),
        out_specs=(state_specs, P('core', None, None),
                   P('core', None, None, None)),
        check_vma=False))

    preflight = make_stream3_preflight_call(
        mesh, bins=BINS, candidate_capacity=CANDIDATE_CAPACITY,
        receive_capacity=RECEIVE_LIMIT, clean_ready_threshold=4096,
        dirty_trigger=1, period=1, max_live_candidates=CANDIDATE_CAPACITY,
        bank_capacity=BANK_CAPACITY, pin_write_buffer=False, interpret=False)

    def local_preflight(state, beam):
        updated, admitted, error = preflight(
            jax.tree.map(lambda value: value[0], state), beam)
        return (jax.tree.map(lambda value: value[None, ...], updated),
                admitted, error[None, ...])

    preflight_fn = jax.jit(jax.shard_map(
        local_preflight, mesh=mesh,
        in_specs=(state_specs, P()),
        out_specs=(state_specs, P(), P('core', None, None)),
        check_vma=False))
    return round_fn, preflight_fn


def _replace_count(args, case, mesh):
    from jax.sharding import NamedSharding, PartitionSpec as P

    count = jax.device_put(
        case.count, NamedSharding(mesh, P('core', None)))
    return (*args[:3], count, *args[4:])


def run_gate(output, *, source_head='unknown', donor_head='unknown',
             source_bundle_sha256='unknown'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        'status': 'running',
        'exact': False,
        'source_head': source_head,
        'donor_head': donor_head,
        'source_bundle_sha256': source_bundle_sha256,
        'scope': (
            'four physical TPU v5e ranks; 8192 live S2 records; late aggregate '
            'receive overflow after nonempty owner-local collection; request-2 '
            'preflight; common rollback; no S4/S5 publication; same-session retry'),
        'jax': jax.__version__,
        'jaxlib': _versions('jaxlib'),
        'libtpu': _versions('libtpu'),
        'candidate_capacity': CANDIDATE_CAPACITY,
        'bank_capacity': BANK_CAPACITY,
        'receive_limit': RECEIVE_LIMIT,
        'required_reserve': CANDIDATE_CAPACITY + RECEIVE_LIMIT,
        'cases': [],
    }
    _save(report, output)
    try:
        devices = jax.devices()
        if len(devices) != RANKS or any(device.platform != 'tpu' for device in devices):
            raise RuntimeError('requires exactly four physical TPU devices on the v5e-4 VM')
        report['devices'] = [
            {'id': device.id, 'kind': device.device_kind,
             'process_index': device.process_index}
            for device in devices]
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        P = jax.sharding.PartitionSpec
        state_specs = stream_gate._state_specs(P)

        exact, one_spare, overflow = build_cases()
        report['independent_routing'] = {
            case.metadata['scenario']: _independent_route_summary(case)
            for case in (exact, one_spare, overflow)}
        fixture_path = output / 'late_receive_overflow_fixture.npz'
        np.savez_compressed(
            fixture_path,
            source_words=overflow.words,
            source_payload=overflow.payload,
            exact_counts=exact.count,
            one_spare_counts=one_spare.count,
            overflow_counts=overflow.count,
            initial_a=overflow.state.a,
            initial_b=overflow.state.b,
            initial_controls=overflow.state.controls,
        )
        report['fixture'] = {
            'file': fixture_path.name,
            'sha256': hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
            'source_words_sha256': _sha256(overflow.words),
            'source_payload_sha256': _sha256(overflow.payload),
            'initial_a_sha256': _sha256(overflow.state.a),
            'initial_b_sha256': _sha256(overflow.state.b),
            'scenario_remote_counts': [
                exact.metadata['expected_remote_to_rank0'],
                one_spare.metadata['expected_remote_to_rank0'],
                overflow.metadata['expected_remote_to_rank0']],
        }

        base_args = stream_gate._place(overflow, mesh, state_specs)
        exact_args = _replace_count(base_args, exact, mesh)
        spare_args = _replace_count(base_args, one_spare, mesh)
        overflow_args = _replace_count(base_args, overflow, mesh)
        round_fn, preflight_fn = _make_calls(mesh, state_specs)

        print('COMPILE late_receive_preflight', flush=True)
        start = time.perf_counter()
        preflight_exe = preflight_fn.lower(
            base_args[0], base_args[4]).compile()
        report['preflight_compile_seconds'] = time.perf_counter() - start
        (output / 'late_receive_preflight.hlo.txt').write_text(
            preflight_exe.as_text(), encoding='utf-8')

        print('COMPILE late_receive_round', flush=True)
        start = time.perf_counter()
        round_exe = round_fn.lower(*overflow_args).compile()
        report['round_compile_seconds'] = time.perf_counter() - start
        hlo = round_exe.as_text()
        hlo_path = output / 'late_receive_round.hlo.txt'
        hlo_path.write_text(hlo, encoding='utf-8')
        report['round_hlo'] = {
            'file': hlo_path.name,
            'bytes': len(hlo.encode('utf-8')),
            'sha256': hashlib.sha256(hlo.encode('utf-8')).hexdigest(),
        }
        _save(report, output)

        print('RUN request2_preflight_snapshot', flush=True)
        start = time.perf_counter()
        prepared, admitted, preflight_error = jax.block_until_ready(
            preflight_exe(base_args[0], base_args[4]))
        prepared_controls = np.asarray(prepared.controls)
        preflight_errors = np.asarray(preflight_error)[:, 0, 0]
        selected_threshold = stream_gate._selected_threshold(prepared).tolist()
        report['preflight_snapshot'] = {
            'admitted': int(np.asarray(admitted)),
            'errors': preflight_errors.tolist(),
            'selected_threshold': selected_threshold,
            'clean_a': prepared_controls[:, 0, 0, 0].tolist(),
            'clean_b': prepared_controls[:, 0, 1, 0].tolist(),
            'dirty_a': prepared_controls[:, 0, 2, 0].tolist(),
            'dirty_b': prepared_controls[:, 0, 3, 0].tolist(),
            'current_buffer': prepared_controls[:, 0, 6, 0].tolist(),
            'sticky_fatal': prepared_controls[:, 0, 7, 0].tolist(),
            'execute_seconds': time.perf_counter() - start,
        }
        if (int(np.asarray(admitted)) != 1 or np.any(preflight_errors)
                or selected_threshold != [2047] * RANKS
                or prepared_controls[:, 0, 0, 0].tolist() != [2048] * RANKS
                or prepared_controls[:, 0, 1, 0].tolist() != [0] * RANKS
                or prepared_controls[:, 0, 6, 0].any()
                or prepared_controls[:, 0, 7, 0].any()):
            raise AssertionError('request-2 exact preflight did not reach its expected state')
        _save(report, output)

        for case, args in ((exact, exact_args), (one_spare, spare_args)):
            label = case.metadata['scenario']
            print(f'RUN {label}', flush=True)
            start = time.perf_counter()
            state, error, jobs = jax.block_until_ready(round_exe(*args))
            errors = np.asarray(error)[:, 0, 0]
            controls = np.asarray(state.controls)
            jobs_lane0 = np.asarray(jobs)[:, 0, 0, 0].tolist()
            if np.any(errors) or controls[:, 0, 7, 0].any():
                raise AssertionError(f'{label} returned errors={errors.tolist()}')
            stream_gate._assert_staged_success(
                state, jobs, remote_count=case.metadata['expected_remote_to_rank0'])
            report['cases'].append({
                'scenario': label,
                'receive_limit': RECEIVE_LIMIT,
                'actual_remote_to_rank0': case.metadata['expected_remote_to_rank0'],
                'common_errors': errors.tolist(),
                'sticky_fatal': controls[:, 0, 7, 0].tolist(),
                's4_jobs_lane0': jobs_lane0,
                's4_jobs_nonzero': bool(np.asarray(jobs).any()),
                'execute_seconds': time.perf_counter() - start,
            })
            _save(report, output)

        print('RUN one_over_capacity_late_aggregate_overflow', flush=True)
        start = time.perf_counter()
        failed_state, failed_error, failed_jobs = jax.block_until_ready(
            round_exe(*overflow_args))
        failed_controls = np.asarray(failed_state.controls)
        expected_controls = np.asarray(prepared.controls).copy()
        expected_controls[:, 0, 7, 0] = 1
        errors = np.asarray(failed_error)[:, 0, 0]
        bank_a_equal = np.array_equal(np.asarray(failed_state.a), np.asarray(prepared.a))
        bank_b_equal = np.array_equal(np.asarray(failed_state.b), np.asarray(prepared.b))
        controls_equal_except_fatal = np.array_equal(failed_controls, expected_controls)
        no_s4_jobs = not np.asarray(failed_jobs).any()
        unchanged_s4_s5_state = all(np.array_equal(np.asarray(left), np.asarray(right))
            for left, right in zip(
                (failed_state.hist_a, failed_state.hist_b, failed_state.hist_active,
                 failed_state.epoch, failed_state.threshold_a, failed_state.threshold_b,
                 failed_state.threshold_active),
                (prepared.hist_a, prepared.hist_b, prepared.hist_active,
                 prepared.epoch, prepared.threshold_a, prepared.threshold_b,
                 prepared.threshold_active), strict=True))
        report['late_overflow'] = {
            'scenario': overflow.metadata['scenario'],
            'receive_limit': RECEIVE_LIMIT,
            'actual_remote_to_rank0': overflow.metadata['expected_remote_to_rank0'],
            'overflow_by': (overflow.metadata['expected_remote_to_rank0'] - RECEIVE_LIMIT),
            'common_errors': errors.tolist(),
            'sticky_fatal': failed_controls[:, 0, 7, 0].tolist(),
            'a_bytes_match_preflight_snapshot': bank_a_equal,
            'b_bytes_match_preflight_snapshot': bank_b_equal,
            'controls_match_preflight_except_fatal': controls_equal_except_fatal,
            'histogram_epoch_threshold_unchanged': unchanged_s4_s5_state,
            's4_jobs_nonzero': bool(np.asarray(failed_jobs).any()),
            'execute_seconds': time.perf_counter() - start,
            'publication_scope': (
                'no S4/S5 histogram commit; this round-level gate does not invoke '
                'the later frontier/history publisher'),
        }
        if (errors.tolist() != [1] * RANKS
                or failed_controls[:, 0, 7, 0].tolist() != [1] * RANKS
                or not bank_a_equal or not bank_b_equal
                or not controls_equal_except_fatal
                or not unchanged_s4_s5_state or not no_s4_jobs):
            raise AssertionError(f'late aggregate overflow was not atomic: {report["late_overflow"]}')
        _save(report, output)

        print('RUN same_session_clean_retry', flush=True)
        clean_controls = failed_state.controls.at[:, 0, 7, 0].set(0)
        retry_state = failed_state._replace(controls=clean_controls)
        retry_args = (retry_state, *exact_args[1:])
        start = time.perf_counter()
        recovered_state, recovered_error, recovered_jobs = jax.block_until_ready(
            round_exe(*retry_args))
        recovery_errors = np.asarray(recovered_error)[:, 0, 0]
        recovery_controls = np.asarray(recovered_state.controls)
        recovery_jobs = np.asarray(recovered_jobs)[:, 0, 0, 0].tolist()
        stream_gate._assert_staged_success(
            recovered_state, recovered_jobs, remote_count=RECEIVE_LIMIT)
        report['same_session_retry'] = {
            'same_compiled_executable': True,
            'fresh_fatal_control': True,
            'common_errors': recovery_errors.tolist(),
            'sticky_fatal': recovery_controls[:, 0, 7, 0].tolist(),
            's4_jobs_lane0': recovery_jobs,
            'execute_seconds': time.perf_counter() - start,
        }
        if np.any(recovery_errors) or recovery_controls[:, 0, 7, 0].any():
            raise AssertionError(f'clean retry failed in same session: {report["same_session_retry"]}')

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
    args = parser.parse_args()
    run_gate(args.output, source_head=args.source_head,
             donor_head=args.donor_head,
             source_bundle_sha256=args.source_bundle_sha256)


if __name__ == '__main__':
    main()
