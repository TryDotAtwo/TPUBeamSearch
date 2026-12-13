"""Admission of exported MultiGPU model and graph files."""
import json

import ml_dtypes
import numpy as np
import pytest


def write_model(root, dtype='fp16'):
    root.mkdir()
    manifest = dict(state_len=3, num_classes=3, hd1=2, hd2=2, nrd=1,
                    output_dim=2, dtype=dtype, batchnorm='folded into preceding linear weights')
    (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    arrays = {'input_weight_hxk': np.arange(18).reshape(9, 2), 'input_bias': [1, 2],
              'hidden_weight_hxk': np.eye(2), 'hidden_bias': [3, 4],
              'residual0_fc1_weight_hxk': np.eye(2), 'residual0_fc1_bias': [5, 6],
              'residual0_fc2_weight_hxk': np.eye(2), 'residual0_fc2_bias': [7, 8],
              'output_weight_hxk': np.eye(2), 'output_bias': [9, 10]}
    for name, data in arrays.items():
        if dtype == 'bf16':
            np.asarray(data, dtype=ml_dtypes.bfloat16).view(np.uint16).astype('<u2').tofile(root / f'{name}.bf16')
        else:
            np.asarray(data, dtype='<f2').tofile(root / f'{name}.fp16')
    return manifest


def test_native_fp16_export_loads_as_bf16_without_transposing(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export
    folder = tmp_path / 'weights'
    write_model(folder)
    architecture, weights, provenance = load_native_export(folder, storage_len=128)
    assert architecture.STATE_LEN == 3 and architecture.RESIDUAL_COUNT == 1
    assert architecture.MOVE_COUNT == 2 and architecture.STATE_STORAGE_LEN == 128
    assert weights.input.weight.dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(weights.input.weight.astype(np.float32), np.arange(18).reshape(9, 2))
    np.testing.assert_array_equal(weights.residuals[0].second.bias.astype(np.float32), [7, 8])
    assert len(provenance['files']) == 11


def test_native_bf16_export_preserves_weights_and_records_source(tmp_path):
    from hashlib import sha256
    from tpu_beam_search.native_artifacts import load_native_export
    folder = tmp_path / 'weights'
    write_model(folder, dtype='bf16')
    # Include signed and fractional bit patterns written by the native exporter.
    expected = np.array([-1.5, 0.1], dtype=ml_dtypes.bfloat16)
    expected.view(np.uint16).astype('<u2').tofile(folder / 'output_bias.bf16')
    architecture, weights, provenance = load_native_export(folder)
    assert architecture.MOVE_COUNT == 2
    np.testing.assert_array_equal(weights.output.bias.view(np.uint16), expected.view(np.uint16))
    np.testing.assert_array_equal(weights.input.weight.astype(np.float32), np.arange(18).reshape(9, 2))
    assert provenance['source_dtype'] == 'bf16' and provenance['target_dtype'] == 'bfloat16'
    assert provenance['files']['output_bias.bf16'] == sha256((folder / 'output_bias.bf16').read_bytes()).hexdigest()


def test_native_bf16_rejects_truncation_and_nonfinite_values(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export
    folder = tmp_path / 'weights'
    write_model(folder, dtype='bf16')
    (folder / 'output_bias.bf16').write_bytes(b'\x00')
    with pytest.raises(ValueError, match='size'):
        load_native_export(folder)
    np.array([0x7f80, 0], dtype='<u2').tofile(folder / 'output_bias.bf16')
    with pytest.raises(ValueError, match='finite'):
        load_native_export(folder)


def test_native_export_rejects_truncation_and_nonfinite_values(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export
    folder = tmp_path / 'weights'
    write_model(folder)
    (folder / 'output_bias.fp16').write_bytes(b'')
    with pytest.raises(ValueError, match='size'):
        load_native_export(folder, storage_len=128)
    np.asarray([np.nan, 0], '<f2').tofile(folder / 'output_bias.fp16')
    with pytest.raises(ValueError, match='finite'):
        load_native_export(folder, storage_len=128)


def test_graph_padding_scramble_and_bad_permutation(tmp_path):
    from tpu_beam_search.native_artifacts import load_puzzle_graph, make_zobrist_words
    graph = {'central_state': [0, 1, 2],
             'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps(graph), encoding='utf-8')
    puzzle = load_puzzle_graph(path, classes=3, storage_len=128)
    assert puzzle.names == ('turn', 'inverse')
    np.testing.assert_array_equal(puzzle.generators[0, :3], [2, 0, 1])
    np.testing.assert_array_equal(puzzle.generators[0, 3:], np.arange(3, 128))
    np.testing.assert_array_equal(puzzle.central[puzzle.generators[0]][puzzle.generators[1]], puzzle.central)
    table = make_zobrist_words(3, 3, 128, seed=100)
    assert table.shape == (4, 384) and np.all(table[:, 9:] == 0)
    graph['generators']['turn'] = [0, 0, 1]
    path.write_text(json.dumps(graph), encoding='utf-8')
    with pytest.raises(ValueError, match='permutation'):
        load_puzzle_graph(path, classes=3, storage_len=128)


def test_search_cli_prepares_a_pinned_depth_zero_run_without_device(tmp_path, capsys):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_model(folder)
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    result_path = tmp_path / 'result.json'
    main(['--weights', str(folder), '--puzzle-info', str(path), '--scramble', 'turn',
          '--max-depth', '0', '--beam', '4', '--output', str(result_path)])
    report = json.loads(result_path.read_text(encoding='utf-8'))
    assert report['status'] == 'depth_limit' and report['depth'] == 0
    assert report['weights_conversion'] == 'fp16_to_bfloat16'
    assert len(report['graph_sha256']) == 64 and len(report['initial_state_sha256']) == 64
    assert json.loads(capsys.readouterr().out)['status'] == 'depth_limit'


def test_search_cli_rejects_impossible_start_before_device_access(tmp_path, monkeypatch):
    import tpu_beam_search.beam_search_api as api
    from tpu_beam_search.cli import main

    folder = tmp_path / 'weights'
    write_model(folder)
    puzzle = tmp_path / 'puzzle.json'
    puzzle.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    start = tmp_path / 'start.json'
    start.write_text(json.dumps([0, 0, 2]), encoding='utf-8')
    def forbidden_device_access(*args, **kwargs):
        pytest.fail('invalid input must be rejected before looking up a TPU')
    monkeypatch.setattr(api.jax, 'local_devices', forbidden_device_access)
    with pytest.raises(ValueError, match='multiset'):
        main(['--weights', str(folder), '--puzzle-info', str(puzzle), '--start-json', str(start),
              '--max-depth', '1', '--beam', '4', '--output', str(tmp_path / 'result.json')])


@pytest.mark.parametrize('scheme', ['native', 'numpy'])
def test_search_cli_selects_and_reports_the_actual_zobrist_scheme(tmp_path, monkeypatch, scheme):
    import tpu_beam_search.cli as cli
    from tpu_beam_search.beam_search_api import BeamSearchResult
    from tpu_beam_search.native_artifacts import make_native_zobrist_words, make_zobrist_words

    folder = tmp_path / 'weights'
    write_model(folder)
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    seen = {}
    def search(**options):
        seen['zobrist'] = options['zobrist']
        return BeamSearchResult('depth_limit', 0, None, (1, 0, 0, 0), None)
    monkeypatch.setattr(cli, 'search_model_frontiers', search)
    report = cli.main(['--weights', str(folder), '--puzzle-info', str(path), '--scramble', 'turn',
        '--max-depth', '0', '--beam', '4', '--zobrist-scheme', scheme, '--seed', '42',
        '--output', str(tmp_path / 'result.json')])
    make = make_native_zobrist_words if scheme == 'native' else make_zobrist_words
    np.testing.assert_array_equal(seen['zobrist'], make(3, 3, seed=42))
    assert report['zobrist_scheme'] == scheme and report['zobrist_seed'] == 42


def test_search_cli_records_native_bf16_without_conversion(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_model(folder, dtype='bf16')
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    result_path = tmp_path / 'result.json'
    report = main(['--weights', str(folder), '--puzzle-info', str(path), '--scramble', 'turn',
                   '--max-depth', '0', '--beam', '4', '--output', str(result_path)])
    assert report['weights_conversion'] == 'none'
    assert report['weights_source_dtype'] == 'bf16'
    assert 'output_bias.bf16' in report['weights_sha256']


def test_cli_accepts_single_output_model_for_a_multimove_puzzle(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'scalar-weights'
    manifest = write_model(folder)
    manifest['output_dim'] = 1
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    np.asarray([[1], [2]], '<f2').tofile(folder / 'output_weight_hxk.fp16')
    np.asarray([0], '<f2').tofile(folder / 'output_bias.fp16')
    graph = tmp_path / 'puzzle.json'
    graph.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    report = main(['--weights', str(folder), '--puzzle-info', str(graph), '--scramble', 'turn',
                   '--max-depth', '0', '--beam', '4', '--output', str(tmp_path / 'out.json')])
    assert report['status'] == 'depth_limit' and report['depth'] == 0
    assert report['model_output_dim'] == 1 and report['scoring_mode'] == 'per_child_scalar'


def test_search_cli_records_bounded_touch_configuration(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_model(folder)
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    result_path = tmp_path / 'result.json'
    main(['--weights', str(folder), '--puzzle-info', str(path), '--scramble', 'turn',
          '--max-depth', '0', '--beam', '4', '--k1-radius', '1', '--k2-radius', '1',
          '--k1-buckets', '8', '--k1-max-entries', '16', '--k2-max-count', '3',
          '--k2-scan', 'loop_tiled',
          '--output', str(result_path)])
    report = json.loads(result_path.read_text(encoding='utf-8'))
    assert report['status'] == 'depth_limit'
    assert report['touch'] == {'k1_radius': 1, 'k2_radius': 1, 'k1_bucket_count': 8,
                               'k1_max_entries': 16, 'k2_max_count': 3, 'k2_scan': 'loop_tiled'}
    assert report['effective_touch'] == {'k1_radius': 0, 'k2_radius': 0}
    assert report['forward_depth_limit'] == 0


def test_search_cli_collects_the_initial_goal_without_device(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_model(folder)
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    report = main(['--weights', str(folder), '--puzzle-info', str(path), '--scramble=',
        '--beam', '4', '--solution-mode', 'collect', '--collect-extra-depths', '2',
        '--max-collected-solutions', '7', '--output', str(tmp_path / 'out.json')])
    assert report['status'] == 'solved' and report['depth'] == 0
    assert report['collection_status'] == 'initial_goal'
    assert report['solution_mode'] == 'collect'
    assert report['collected_solutions'] == [{'indices': [], 'moves': [], 'origin_rank': 0, 'origin_parent': 0}]


def test_search_cli_records_streaming_inference_batch(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_model(folder)
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    common = ['--weights', str(folder), '--puzzle-info', str(path), '--scramble', 'turn',
              '--beam', '4', '--max-depth', '0', '--parent-batch', '4',
              '--output', str(tmp_path / 'out.json')]
    report = main([*common, '--inference-batch', '16'])
    assert report['inference_batch'] == 16
    with pytest.raises(ValueError, match='inference batch'):
        main([*common, '--inference-batch', '3'])


def test_cli_reflection_only_replays_empty_solution_without_a_device(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_model(folder)
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    result = main(['--weights', str(folder), '--puzzle-info', str(path), '--scramble=',
        '--beam', '4', '--max-depth', '0', '--reflect-mode', 'only', '--reflection-source=',
        '--output', str(tmp_path / 'reflected.json')])
    assert result['status'] == 'solved' and result['solution_indices'] == []
    assert result['reflect_mode'] == 'only' and result['solution_orientation'] == 'reflected'
    assert result['reflection_source_indices'] == [] and result['replay_verified'] is True
