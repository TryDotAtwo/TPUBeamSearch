"""Run independent v5e checks on one host, preserving each partial result."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
K2_MODES = ('projection', 'projection_tiled', 'compose', 'merge', 'k2_only', 'k1_k2',
            'k2_loop_tiled_r3', 'k1_k2_loop_tiled_r3')
LARGE_TOUCH = {'k2_loop_large': 'k2_only', 'k1_k2_loop_large': 'k1_k2'}
CASES = ('scalar', 'collect', *(f'k2_{mode}' for mode in K2_MODES), *LARGE_TOUCH,
         'reflection', 'native_layernorm', 'native_layernorm_scalar', 'native_hamming', 'wide_state',
         'cube555_mlp', 'cube555_ensemble')


def _wide_state_common_evidence_valid(data):
    if not isinstance(data, dict):
        return False
    runtime = data.get('runtime')
    devices = runtime.get('devices') if isinstance(runtime, dict) else None
    if (not isinstance(devices, list) or len(devices) != 4
            or any(not isinstance(device, dict) for device in devices)):
        return False
    ids = [device.get('id') for device in devices]
    if (any(type(identifier) is not int for identifier in ids) or len(set(ids)) != 4
            or any(not isinstance(device.get('kind'), str)
                   or device['kind'].lower() not in {'tpu v5 lite', 'tpu v5e'} for device in devices)):
        return False
    graph_hash = data.get('graph_hash')
    if (not isinstance(graph_hash, str) or len(graph_hash) != 64
            or any(char not in '0123456789abcdef' for char in graph_hash)):
        return False
    return (data.get('status') == 'passed' and data.get('state_len') == 150
            and data.get('storage_len') == 256 and data.get('num_classes') == 150
            and data.get('move_count') == 30 and data.get('parents_per_rank') == 4096
            and data.get('candidate_slots') == 491520 and data.get('unique_candidate_states') == 491520
            and data.get('beam') == 16384 and data.get('inference_batch') == 128
            and data.get('parent_batch') == 4 and data.get('bank_capacity') == 16384
            and data.get('graph_hash_verified') is True and data.get('depth') == 1
            and data.get('fully_replayed_final_rows') == 16384
            and data.get('unique_final_states') == 16384 and data.get('top_score_mismatches') == 0)


def _wide_state_evidence_valid(data):
    return (_wide_state_common_evidence_valid(data) and data.get('model_source_dtype') == 'fp16'
            and data.get('model_normalization') == 'none' and data.get('model_output_dim') == 1)


def _cube555_mlp_evidence_valid(data):
    return (_wide_state_common_evidence_valid(data) and data.get('model_type') == 'cube555_resmlpq'
            and data.get('trained') is False and data.get('model_source_dtype') == 'fp32'
            and data.get('model_conversion') == 'fp32_to_fp16_to_bfloat16'
            and data.get('model_artifact_family') == 'upstream_native_to_portable'
            and isinstance(data.get('model_artifact_sha256'), dict)
            and set(data['model_artifact_sha256']) == {'manifest.json', 'parameters.npz'}
            and all(isinstance(value, str) and len(value) == 64
                    and all(char in '0123456789abcdef' for char in value)
                    for value in data['model_artifact_sha256'].values())
            and data.get('physical_probe_values_exact') == 3840)


def _cube555_ensemble_evidence_valid(data):
    if (not _wide_state_common_evidence_valid(data)
            or data.get('model_type') != 'cube555_transformer_resmlp_ensemble'
            or data.get('trained') is not False or data.get('coefficients') != [.5, .5]
            or type(data.get('resident_shards_per_rank')) is not int
            or data['resident_shards_per_rank'] != 2
            or data.get('artifact_families') != ['cube555_transformer', 'cube555_mlp']
            or data.get('physical_probe_values_exact') != 3840
            or not isinstance(data.get('source_sha256'), dict)):
        return False
    for field, folder, names in (
        ('transformer_artifact_sha256', 'cube555_native_transformer_stress',
         {'manifest.json', 'parameters.npz', 'layout.json'}),
        ('mlp_artifact_sha256', 'cube555_native_stress', {'manifest.json', 'parameters.npz'})):
        values = data.get(field)
        if not isinstance(values, dict) or set(values) != names:
            return False
        for name, value in values.items():
            if (not isinstance(value, str) or len(value) != 64
                    or any(char not in '0123456789abcdef' for char in value)
                    or data['source_sha256'].get(f'validation/fixtures/{folder}/{name}') != value):
                return False
    return True


def _hamming_evidence_valid(data):
    if not isinstance(data, dict):
        return False
    runtime = data.get('runtime')
    devices = runtime.get('devices') if isinstance(runtime, dict) else None
    if (not isinstance(devices, list) or len(devices) != 4
            or any(not isinstance(device, dict) for device in devices)):
        return False
    ids = [device.get('id') for device in devices]
    if (any(type(identifier) is not int for identifier in ids) or len(set(ids)) != 4
            or any(not isinstance(device.get('kind'), str)
                   or device['kind'].lower() not in {'tpu v5 lite', 'tpu v5e'} for device in devices)):
        return False
    return (data.get('status') == 'passed' and data.get('parents_per_rank') == 4096
            and data.get('candidate_slots') == 32768 and data.get('unique_candidate_states') == 32768
            and data.get('beam') == 16384 and data.get('model_source_dtype') == 'fp16'
            and data.get('inference_batch') == 128 and data.get('model_normalization') == 'none'
            and data.get('graph_hash_verified') is True and data.get('depth') == 1
            and data.get('fully_replayed_final_rows') == 16384
            and data.get('unique_final_states') == 16384 and data.get('top_score_mismatches') == 0)


def _layernorm_evidence_valid(data, *, head='per_move'):
    if not isinstance(data, dict):
        return False
    runtime = data.get('runtime')
    devices = runtime.get('devices') if isinstance(runtime, dict) else None
    if (not isinstance(devices, list) or len(devices) != 4
            or any(not isinstance(d, dict) for d in devices)):
        return False
    ids = [d.get('id') for d in devices]
    if (any(type(i) is not int for i in ids) or len(set(ids)) != 4
            or any(not isinstance(d.get('kind'), str)
                   or d['kind'].lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
        return False
    return (head in ('per_move', 'scalar') and data.get('head') == head
            and data.get('status') == 'passed' and data.get('live_per_rank') == 1024
            and data.get('candidate_slots') == 8192 and data.get('beam') == 8192
            and data.get('score_values') == 8192 and data.get('depth') == 1
            and data.get('replayed_rows') == 8192 and data.get('unique_rows') == 8192
            and data.get('expected_rows') == 8192
            and type(data.get('max_abs_key_difference')) is int
            and 0 <= data['max_abs_key_difference'] <= 128
            and type(data.get('top128_intersection')) is int
            and 96 <= data['top128_intersection'] <= 128)


def _reflection_evidence_valid(data):
    if not isinstance(data, dict):
        return False
    runtime = data.get('runtime')
    devices = runtime.get('devices') if isinstance(runtime, dict) else None
    if (not isinstance(devices, list) or len(devices) != 4
            or any(not isinstance(d, dict) for d in devices)):
        return False
    ids = [d.get('id') for d in devices]
    if (any(type(i) is not int for i in ids) or len(set(ids)) != 4
            or any(not isinstance(d.get('kind'), str)
                   or d['kind'].lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
        return False
    return (data.get('status') == 'passed' and data.get('reflect_mode') == 'after_original'
            and data.get('run_orientations') == ['original', 'reflected']
            and data.get('run_depths') == [2, 2] and data.get('final_moves') == [1, 1]
            and data.get('searched_moves') == [2, 2] and data.get('source_moves') == [1, 1]
            and data.get('original_replay_verified') is True
            and data.get('reflected_replay_verified') is True)


def _touch_evidence_valid(data, mode):
    if not isinstance(data, dict) or data.get('status') != 'passed':
        return False
    runtime = data.get('runtime')
    devices = runtime.get('devices') if isinstance(runtime, dict) else None
    if not isinstance(devices, list) or len(devices) != 4 or any(not isinstance(d, dict) for d in devices):
        return False
    ids = [d.get('id') for d in devices]
    if (any(type(i) is not int for i in ids) or len(set(ids)) != 4
            or any(not isinstance(d.get('kind'), str)
                   or d['kind'].lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
        return False
    events = data.get('events')
    if not isinstance(events, list) or len(events) != 1 or not isinstance(events[0], dict):
        return False
    event = events[0]
    return (event.get('case') == mode and event.get('status') == 'passed'
            and event.get('parents_per_rank') == 1024 and event.get('candidate_slots') == 8192
            and event.get('k2_radius') == 3 and event.get('k2_scan') == 'loop_tiled'
            and event.get('depth') == 1 and event.get('replay_verified') is True
            and event.get('origin_rank') == 2 and event.get('origin_parent') == 512
            and event.get('moves') == ([1, 1, 1] if mode == 'k1_k2' else [1, 1])
            and event.get('oracle_immediate_hits') == 0
            and type(event.get('oracle_additional_suffix_hits')) is int
            and event['oracle_additional_suffix_hits'] > 0)


def _scalar_evidence_valid(data):
    """Require the planned physical, large-frontier and replay evidence."""
    if not isinstance(data, dict):
        return False
    runtime = data.get('runtime')
    devices = runtime.get('devices') if isinstance(runtime, dict) else None
    if (not isinstance(devices, list) or len(devices) != 4
            or any(not isinstance(device, dict) for device in devices)):
        return False
    ids = [device.get('id') for device in devices]
    kinds = [device.get('kind') for device in devices]
    if (any(type(identifier) is not int for identifier in ids) or len(set(ids)) != 4
            or any(not isinstance(kind, str) or kind.lower() not in {'tpu v5 lite', 'tpu v5e'}
                   for kind in kinds)):
        return False
    return (data.get('status') == 'passed' and data.get('model_source_dtype') == 'bf16'
            and data.get('inference_batch') == 128 and data.get('candidate_slots') == 32640
            and data.get('beam') == 16320 and data.get('fully_replayed_final_rows') == 16320
            and data.get('unique_final_states') == 16320 and data.get('top_score_mismatches') == 0)


def _execute(command, log_path, timeout_seconds):
    started = time.monotonic()
    with log_path.open('wb') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=(os.name == 'posix'))
        try:
            code = process.wait(timeout=timeout_seconds)
            return {'kind': 'returned', 'exit_code': code, 'seconds': time.monotonic() - started}
        except subprocess.TimeoutExpired:
            if os.name == 'posix':
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == 'posix':
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()
            return {'kind': 'timeout', 'exit_code': process.returncode,
                    'seconds': time.monotonic() - started}


def _source_hashes():
    files = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / 'validation' / name for name in (
        'tpu_v5e4_suite.py', 'tpu_v5e4_scalar_search.py', 'tpu_v5e4_wide_search.py',
        'tpu_v5e4_collect_search.py', 'tpu_v5e4_k2_probe.py',
        'tpu_v5e4_k2_projection_tiled.py', 'tpu_v5e4_touch_search.py',
        'tpu_v5e4_reflection_search.py', 'tpu_v5e4_native_layernorm.py',
        'tpu_v5e4_hamming_search.py', 'tpu_v5e4_wide_state_search.py',
        'tpu_v5e4_cube555_mlp_search.py', 'tpu_v5e4_cube555_ensemble_search.py', 'cube555_stress_model.py',
        'fixtures/cube555_native_stress/manifest.json', 'fixtures/cube555_native_stress/parameters.npz',
        'fixtures/cube555_native_transformer_stress/manifest.json',
        'fixtures/cube555_native_transformer_stress/parameters.npz',
        'fixtures/cube555_native_transformer_stress/layout.json')]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}


def run_suite(output, *, executor=_execute, selected=CASES, plan_only=False):
    output = Path(output).resolve()
    selected = tuple(selected)
    if not selected or len(set(selected)) != len(selected) or any(case not in CASES for case in selected):
        raise ValueError('select distinct known cases')
    output.mkdir(parents=True, exist_ok=True)
    if any(p.name in ('suite.json', 'suite.tmp') or p.name.startswith(('suite-', 'k2-'))
           for p in output.iterdir()):
        raise FileExistsError('suite artifacts already exist; use a fresh output directory')
    # Keep probe subdirectories outside output: the cloud supervisor uploads
    # top-level files and may check that every top-level item is a file.
    scratch = Path(tempfile.mkdtemp(prefix=output.name + '-suite-work-', dir=output.parent))
    report = {'status': 'prepared' if plan_only else 'running', 'all_passed': False,
              'scope': 'scalar, collection, reflection, LayerNorm, Hamming, wide-state, Cube555 MLP/ensemble and K2 checks on one v5e-4',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_sha256': _source_hashes(), 'cases': []}

    def save():
        temporary = output / 'suite.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(output / 'suite.json')

    def case_arguments(case):
        if case in LARGE_TOUCH:
            script = ROOT / 'validation' / 'tpu_v5e4_touch_search.py'
            evidence = output / f'suite-{case}.json'
            return ([sys.executable, str(script), '--output', str(evidence),
                     '--mode', LARGE_TOUCH[case], '--k2-scan', 'loop_tiled', '--k2-radius', '3',
                     '--parents-per-rank', '1024', '--bank-capacity', '4096'], evidence, 600)
        if case in ('scalar', 'collect', 'reflection'):
            script = ROOT / 'validation' / f'tpu_v5e4_{case}_search.py'
            evidence = output / f'suite-{case}.json'
            return [sys.executable, str(script), '--output', str(evidence)], evidence, 600
        if case in ('native_layernorm', 'native_layernorm_scalar'):
            script = ROOT / 'validation' / 'tpu_v5e4_native_layernorm.py'
            evidence = output / f'suite-{case}.json'
            command = [sys.executable, str(script), '--output', str(evidence)]
            if case == 'native_layernorm_scalar':
                command.extend(['--head', 'scalar'])
            return command, evidence, 900
        if case == 'native_hamming':
            script = ROOT / 'validation' / 'tpu_v5e4_hamming_search.py'
            evidence = output / f'suite-{case}.json'
            return [sys.executable, str(script), '--output', str(evidence)], evidence, 900
        if case == 'wide_state':
            script = ROOT / 'validation' / 'tpu_v5e4_wide_state_search.py'
            evidence = output / f'suite-{case}.json'
            return [sys.executable, str(script), '--output', str(evidence)], evidence, 1200
        if case in ('cube555_mlp', 'cube555_ensemble'):
            script = ROOT / 'validation' / f'tpu_v5e4_{case}_search.py'
            evidence = output / f'suite-{case}.json'
            return [sys.executable, str(script), '--output', str(evidence)], evidence, 1200
        mode = case.removeprefix('k2_')
        folder = scratch / case
        return ([sys.executable, '-m', 'validation.tpu_v5e4_k2_probe', '--mode', mode,
                 '--output', str(folder)], folder / 'probe.json', 75)

    for case in selected:
        command, _, timeout = case_arguments(case)
        report['cases'].append({'case': case, 'status': 'prepared',
                                'timeout_seconds': timeout, 'command': command, 'passed': False})
    save()
    if plan_only:
        return report

    for row in report['cases']:
        case = row['case']
        command, evidence, timeout = case_arguments(case)
        row['status'] = 'running'
        save()
        try:
            outcome = executor(command, output / f'suite-{case}.log', timeout)
            row.update(outcome)
        except Exception as error:
            row.update(kind='executor_error', error=f'{type(error).__name__}: {error}')
        try:
            data = json.loads(evidence.read_text(encoding='utf-8'))
            row['evidence_status'] = data.get('status')
            if case in LARGE_TOUCH:
                valid = _touch_evidence_valid(data, LARGE_TOUCH[case])
            elif case.startswith('k2_'):
                mode = case.removeprefix('k2_')
                valid = data.get('mode') == mode and data.get('status') == 'executed' and data.get('exact') is True
            elif case == 'scalar':
                valid = _scalar_evidence_valid(data)
            elif case == 'reflection':
                valid = _reflection_evidence_valid(data)
            elif case in ('native_layernorm', 'native_layernorm_scalar'):
                valid = _layernorm_evidence_valid(data,
                    head='scalar' if case == 'native_layernorm_scalar' else 'per_move')
            elif case == 'native_hamming':
                valid = _hamming_evidence_valid(data)
            elif case == 'wide_state':
                valid = _wide_state_evidence_valid(data)
            elif case == 'cube555_mlp':
                valid = _cube555_mlp_evidence_valid(data)
            elif case == 'cube555_ensemble':
                valid = _cube555_ensemble_evidence_valid(data)
            else:
                valid = data.get('status') == 'passed'
            row['passed'] = row.get('kind') == 'returned' and row.get('exit_code') == 0 and valid
        except (OSError, ValueError, AttributeError) as error:
            row['evidence_error'] = f'{type(error).__name__}: {error}'
        if case.startswith('k2_') and case not in LARGE_TOUCH and evidence.parent.exists():
            for path in sorted(evidence.parent.iterdir()):
                if path.is_file() and not path.name.endswith('.tmp'):
                    dest = output / f'k2-{case.removeprefix("k2_")}-{path.name}'
                    temporary = dest.with_name(dest.name + '.tmp')
                    shutil.copyfile(path, temporary)
                    temporary.replace(dest)
        row['status'] = 'finished'
        save()
    report['status'] = 'finished'
    report['all_passed'] = all(row['passed'] for row in report['cases'])
    save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='+', choices=CASES)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args(argv)
    report = run_suite(args.output, selected=args.only or CASES, plan_only=args.plan_only)
    print(json.dumps({'status': report['status'], 'all_passed': report['all_passed'],
                      'cases': [{key: row[key] for key in ('case', 'status', 'passed')}
                                for row in report['cases']]}), flush=True)
    return 0 if args.plan_only or report['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
