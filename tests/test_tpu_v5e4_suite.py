"""The future hardware suite must preserve independent case outcomes."""
import json


def test_suite_continues_after_native_abort_and_verifies_each_result(tmp_path):
    from validation.tpu_v5e4_suite import run_suite
    calls = []

    def execute(command, log, timeout):
        calls.append(command)
        log.write_text('fixture log', encoding='utf-8')
        output = command[command.index('--output') + 1]
        if command[1].endswith('tpu_v5e4_scalar_search.py'):
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'passed', 'model_source_dtype': 'bf16', 'inference_batch': 128,
                    'candidate_slots': 32640, 'beam': 16320, 'fully_replayed_final_rows': 16320,
                    'unique_final_states': 16320, 'top_score_mismatches': 0,
                    'runtime': {'devices': [{'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]}}, f)
            return {'kind': 'returned', 'exit_code': 0}
        if command[1].endswith('tpu_v5e4_collect_search.py'):
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'failed'}, f)
            return {'kind': 'returned', 'exit_code': 0}
        if command[1].endswith('tpu_v5e4_reflection_search.py'):
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'passed', 'runtime': {'devices': [
                    {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
                    'reflect_mode': 'after_original', 'run_orientations': ['original', 'reflected'],
                    'run_depths': [2, 2], 'final_moves': [1, 1], 'searched_moves': [2, 2],
                    'source_moves': [1, 1], 'original_replay_verified': True,
                    'reflected_replay_verified': True}, f)
            return {'kind': 'returned', 'exit_code': 0}
        if command[1].endswith('tpu_v5e4_native_layernorm.py'):
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'passed', 'runtime': {'devices': [
                    {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
                    'head': 'scalar' if '--head' in command else 'per_move',
                    'live_per_rank': 1024, 'candidate_slots': 8192, 'beam': 8192,
                    'score_values': 8192, 'depth': 1, 'replayed_rows': 8192,
                    'unique_rows': 8192, 'expected_rows': 8192,
                    'max_abs_key_difference': 2, 'top128_intersection': 125}, f)
            return {'kind': 'returned', 'exit_code': 0}
        if command[1].endswith('tpu_v5e4_hamming_search.py'):
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'passed', 'runtime': {'devices': [
                    {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
                    'parents_per_rank': 4096, 'candidate_slots': 32768,
                    'unique_candidate_states': 32768, 'model_source_dtype': 'fp16', 'beam': 16384,
                    'inference_batch': 128, 'model_normalization': 'none', 'graph_hash_verified': True,
                    'depth': 1, 'fully_replayed_final_rows': 16384,
                    'unique_final_states': 16384, 'top_score_mismatches': 0}, f)
            return {'kind': 'returned', 'exit_code': 0}
        if command[1].endswith('tpu_v5e4_wide_state_search.py'):
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'passed', 'runtime': {'devices': [
                    {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
                    'state_len': 150, 'storage_len': 256, 'num_classes': 150, 'move_count': 30,
                    'parents_per_rank': 4096, 'candidate_slots': 491520,
                    'unique_candidate_states': 491520, 'beam': 16384, 'inference_batch': 128,
                    'parent_batch': 4, 'bank_capacity': 16384, 'model_source_dtype': 'fp16',
                    'model_normalization': 'none', 'model_output_dim': 1, 'graph_hash': 'a'*64,
                    'graph_hash_verified': True, 'depth': 1, 'fully_replayed_final_rows': 16384,
                    'unique_final_states': 16384, 'top_score_mismatches': 0}, f)
            return {'kind': 'returned', 'exit_code': 0}
        if command[1].endswith('tpu_v5e4_cube555_mlp_search.py'):
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'passed', 'runtime': {'devices': [
                    {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
                    'state_len': 150, 'storage_len': 256, 'num_classes': 150, 'move_count': 30,
                    'parents_per_rank': 4096, 'candidate_slots': 491520,
                    'unique_candidate_states': 491520, 'beam': 16384, 'inference_batch': 128,
                    'parent_batch': 4, 'bank_capacity': 16384, 'model_source_dtype': 'fp32',
                    'model_conversion': 'fp32_to_fp16_to_bfloat16', 'model_type': 'cube555_resmlpq',
                    'model_artifact_family': 'upstream_native_to_portable',
                    'model_artifact_sha256': {'manifest.json': 'a'*64, 'parameters.npz': 'b'*64},
                    'trained': False, 'physical_probe_values_exact': 3840, 'graph_hash': 'a'*64,
                    'graph_hash_verified': True, 'depth': 1, 'fully_replayed_final_rows': 16384,
                    'unique_final_states': 16384, 'top_score_mismatches': 0}, f)
            return {'kind': 'returned', 'exit_code': 0}
        if command[1].endswith('tpu_v5e4_cube555_ensemble_search.py'):
            transformer = {'manifest.json': 'a'*64, 'parameters.npz': 'b'*64, 'layout.json': 'c'*64}
            mlp = {'manifest.json': 'd'*64, 'parameters.npz': 'e'*64}
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'passed', 'runtime': {'devices': [
                    {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
                    'state_len': 150, 'storage_len': 256, 'num_classes': 150, 'move_count': 30,
                    'parents_per_rank': 4096, 'candidate_slots': 491520,
                    'unique_candidate_states': 491520, 'beam': 16384, 'inference_batch': 128,
                    'parent_batch': 4, 'bank_capacity': 16384,
                    'model_type': 'cube555_transformer_resmlp_ensemble', 'trained': False,
                    'coefficients': [.5, .5], 'artifact_families': ['cube555_transformer', 'cube555_mlp'],
                    'transformer_artifact_sha256': transformer, 'mlp_artifact_sha256': mlp,
                    'source_sha256': {**{f'validation/fixtures/cube555_native_transformer_stress/{k}': v for k,v in transformer.items()},
                                      **{f'validation/fixtures/cube555_native_stress/{k}': v for k,v in mlp.items()}},
                    'physical_probe_values_exact': 3840, 'resident_shards_per_rank': 2,
                    'graph_hash': 'a'*64, 'graph_hash_verified': True,
                    'depth': 1, 'fully_replayed_final_rows': 16384,
                    'unique_final_states': 16384, 'top_score_mismatches': 0}, f)
            return {'kind': 'returned', 'exit_code': 0}
        if command[1].endswith('tpu_v5e4_touch_search.py'):
            mode = command[command.index('--mode') + 1]
            with open(output, 'w', encoding='utf-8') as f:
                json.dump({'status': 'passed', 'runtime': {'devices': [
                    {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
                    'events': [{'case': mode, 'status': 'passed', 'parents_per_rank': 1024,
                    'candidate_slots': 8192, 'k2_radius': 3, 'k2_scan': 'loop_tiled',
                    'depth': 1, 'replay_verified': True, 'origin_rank': 2, 'origin_parent': 512,
                    'moves': [1, 1, 1] if mode == 'k1_k2' else [1, 1],
                    'oracle_immediate_hits': 0, 'oracle_additional_suffix_hits': 1}]}, f)
            return {'kind': 'returned', 'exit_code': 0}
        mode = command[command.index('--mode') + 1]
        from pathlib import Path
        Path(output).mkdir(parents=True, exist_ok=True)
        (Path(output) / 'probe.json').write_text(json.dumps({'mode': mode,
            'status': 'executed', 'exact': mode != 'compose'}), encoding='utf-8')
        (Path(output) / 'lowered.mlir').write_text(mode, encoding='utf-8')
        return {'kind': 'returned', 'exit_code': -6 if mode == 'compose' else 0}

    report = run_suite(tmp_path / 'results', executor=execute)
    assert len(calls) == 19
    assert report['status'] == 'finished' and not report['all_passed']
    assert [case['passed'] for case in report['cases']] == [True, False, True, True, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True]
    assert report['cases'][4]['exit_code'] == -6
    assert (tmp_path / 'results' / 'k2-compose-probe.json').is_file()
    assert (tmp_path / 'results' / 'k2-compose-lowered.mlir').read_text() == 'compose'
    saved = json.loads((tmp_path / 'results' / 'suite.json').read_text(encoding='utf-8'))
    assert saved == report


def test_suite_marks_missing_evidence_as_failed_even_with_success_exit(tmp_path):
    from validation.tpu_v5e4_suite import run_suite
    def execute(command, log, timeout):
        log.write_text('no evidence', encoding='utf-8')
        return {'kind': 'returned', 'exit_code': 0}
    report = run_suite(tmp_path / 'results', executor=execute, selected=('scalar',))
    assert report['status'] == 'finished' and not report['all_passed']
    assert report['cases'][0]['passed'] is False


def test_suite_rejects_scalar_pass_without_four_chips_and_replay_evidence(tmp_path):
    from validation.tpu_v5e4_suite import run_suite
    def execute(command, log, timeout):
        log.write_text('incomplete evidence', encoding='utf-8')
        output = command[command.index('--output') + 1]
        with open(output, 'w', encoding='utf-8') as f:
            json.dump({'status': 'passed', 'model_source_dtype': 'bf16'}, f)
        return {'kind': 'returned', 'exit_code': 0}
    report = run_suite(tmp_path / 'results', executor=execute, selected=('scalar',))
    assert report['cases'][0]['passed'] is False


def test_scalar_fixture_roundtrips_native_bf16():
    from validation.tpu_v5e4_scalar_search import fixture, roundtrip_native_bf16
    arch, _, _, _, weights, _, expected = fixture(16, 64)
    loaded, provenance = roundtrip_native_bf16(arch, weights)
    assert provenance['source_dtype'] == 'bf16'
    assert loaded.output.weight.shape == (128, 1)
    assert len(expected) == 64


def test_suite_rejects_leftover_artifacts_instead_of_accepting_stale_results(tmp_path):
    import pytest
    from validation.tpu_v5e4_suite import run_suite
    output = tmp_path / 'results'
    output.mkdir()
    (output / 'suite-scalar.json').write_text('{"status": "passed"}', encoding='utf-8')
    with pytest.raises(FileExistsError, match='artifacts already exist'):
        run_suite(output, selected=('scalar',))


def test_external_case_timeout_stops_the_child_process(tmp_path):
    import sys
    from validation.tpu_v5e4_suite import _execute
    result = _execute([sys.executable, '-c', 'import time; time.sleep(60)'],
                      tmp_path / 'timeout.log', 0.2)
    assert result['kind'] == 'timeout' and result['exit_code'] is not None
    assert result['seconds'] < 10


def test_frozen_suite_includes_and_hashes_tiled_k2_probe(tmp_path):
    from validation.package_v5e4_suite import build
    from validation.tpu_v5e4_suite import CASES, _source_hashes
    from validation.verify_v5e4_suite_package import verify
    import tarfile

    result = build(tmp_path / 'suite.tar.gz', tmp_path / 'manifest.json')
    name = 'validation/tpu_v5e4_k2_projection_tiled.py'
    assert 'k2_projection_tiled' in CASES
    assert 'k2_k2_loop_tiled_r3' in CASES and 'k2_k1_k2_loop_tiled_r3' in CASES
    assert name in result['source_sha256']
    assert 'validation/tpu_v5e4_reflection_search.py' in result['source_sha256']
    assert 'validation/tpu_v5e4_native_layernorm.py' in result['source_sha256']
    assert 'validation/tpu_v5e4_hamming_search.py' in result['source_sha256']
    assert 'validation/tpu_v5e4_wide_state_search.py' in result['source_sha256']
    assert 'validation/tpu_v5e4_cube555_mlp_search.py' in result['source_sha256']
    assert 'validation/tpu_v5e4_cube555_ensemble_search.py' in result['source_sha256']
    for fixture_name in ('validation/cube555_stress_model.py',
                 'validation/fixtures/cube555_native_stress/manifest.json',
                 'validation/fixtures/cube555_native_stress/parameters.npz',
                 'validation/fixtures/cube555_native_transformer_stress/manifest.json',
                 'validation/fixtures/cube555_native_transformer_stress/parameters.npz',
                 'validation/fixtures/cube555_native_transformer_stress/layout.json'):
        assert _source_hashes()[fixture_name] == result['source_sha256'][fixture_name]
    assert _source_hashes()[name] == result['source_sha256'][name]
    with tarfile.open(tmp_path / 'suite.tar.gz', 'r:gz') as archive:
        assert name in archive.getnames()
        assert 'validation/tpu_v5e4_touch_search.py' in archive.getnames()
    checked = verify(tmp_path / 'suite.tar.gz', tmp_path / 'manifest.json')
    assert checked['worktree_matches'] and checked['source_file_count'] == result['source_file_count']
