"""Native no-normalization artifact and its graph-bound Hamming semantics."""
from dataclasses import replace
from itertools import permutations
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest


GRAPH_HASH = 'f1db39bfb8d963ec5b10ae96f4b6fe49feeb8ab412ed862aaa61a51ef1354fba'


def write_hamming(root):
    root.mkdir()
    manifest = dict(state_len=4, num_classes=4, hidden1=8, hidden2=8,
                    residual_count=1, output_dim=1, dtype='fp16',
                    normalization='none', graph_hash=GRAPH_HASH, heuristic='hamming', trained=False)
    (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    input_weight = np.zeros((16, 8), dtype='<f2')
    input_weight[np.arange(4) * 4 + np.arange(4), 0] = -1
    hidden_weight = np.zeros((8, 8), dtype='<f2')
    hidden_weight[0, 0] = 1
    output_weight = np.zeros((8, 1), dtype='<f2')
    output_weight[0, 0] = 1
    arrays = {'input_weight_hxk': input_weight, 'input_bias': [4, 0, 0, 0, 0, 0, 0, 0],
              'hidden_weight_hxk': hidden_weight, 'hidden_bias': np.zeros(8),
              'residual0_fc1_weight_hxk': np.zeros((8, 8)), 'residual0_fc1_bias': np.zeros(8),
              'residual0_fc2_weight_hxk': np.zeros((8, 8)), 'residual0_fc2_bias': np.zeros(8),
              'output_weight_hxk': output_weight, 'output_bias': [0]}
    for name, values in arrays.items():
        np.asarray(values, dtype='<f2').tofile(root / (name + '.fp16'))
    return manifest


def write_puzzle(path, *, reverse=False):
    generators = {'swap': [1, 0, 2, 3], 'rotate': [1, 2, 3, 0]}
    if reverse:
        generators = dict(reversed(list(generators.items())))
    path.write_text(json.dumps({'central_state': [0, 1, 2, 3], 'generators': generators}),
                    encoding='utf-8')


def test_native_hamming_scalar_scores_exact_child_distances_on_cpu(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export, load_puzzle_graph
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches

    folder = tmp_path / 'weights'
    write_hamming(folder)
    graph_path = tmp_path / 'puzzle.json'
    write_puzzle(graph_path)
    arch, weights, provenance = load_native_export(folder)
    graph = load_puzzle_graph(graph_path, classes=arch.NUM_CLASSES)
    assert graph.graph_hash == provenance['graph_hash'] == GRAPH_HASH
    arch = replace(arch, MOVE_COUNT=2)
    parents = np.zeros((16, 128), np.uint8)
    parents[:, :4] = np.array(list(permutations(range(4)))[:16], dtype=np.uint8)
    score = prepare_model_score_batches(jnp.asarray(parents), jax.tree.map(jnp.asarray, weights), arch,
        parent_batch=16, generators=jnp.asarray(graph.generators), backend='reference')
    children = parents[:, None, :4][:, :, graph.generators[:, :4]]
    expected = (np.count_nonzero(children != graph.central[:4], axis=-1).reshape(-1) + 3) * 1024
    np.testing.assert_array_equal(np.asarray(score[0, 0, :32]), expected.astype(np.uint32))


def test_native_hamming_pallas_interpreter_matches_reference(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export, load_puzzle_graph
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches

    folder = tmp_path / 'weights'
    write_hamming(folder)
    graph_path = tmp_path / 'puzzle.json'
    write_puzzle(graph_path)
    arch, weights, _ = load_native_export(folder)
    graph = load_puzzle_graph(graph_path, classes=arch.NUM_CLASSES)
    arch = replace(arch, MOVE_COUNT=2)
    parents = np.zeros((16, 128), np.uint8)
    parents[:, :4] = np.array(list(permutations(range(4)))[:16], dtype=np.uint8)
    weights = jax.tree.map(jnp.asarray, weights)
    options = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                   bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)
    common = dict(parent_batch=16, generators=jnp.asarray(graph.generators))
    expected = prepare_model_score_batches(jnp.asarray(parents), weights, arch, backend='reference', **common)
    actual = prepare_model_score_batches(jnp.asarray(parents), weights, arch, backend='pallas',
                                         interpret=True, pallas_options=options, **common)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_cli_rejects_artifact_bound_to_a_different_ordered_graph(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_hamming(folder)
    graph_path = tmp_path / 'puzzle.json'
    write_puzzle(graph_path, reverse=True)
    with pytest.raises(ValueError, match='graph_hash'):
        main(['--weights', str(folder), '--puzzle-info', str(graph_path), '--scramble=',
              '--beam', '4', '--max-depth', '0', '--output', str(tmp_path / 'out.json')])


def test_cli_accepts_matching_native_graph_hash_without_device(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_hamming(folder)
    graph_path = tmp_path / 'puzzle.json'
    write_puzzle(graph_path)
    report = main(['--weights', str(folder), '--puzzle-info', str(graph_path), '--scramble=swap',
                   '--beam', '4', '--max-depth', '0', '--output', str(tmp_path / 'out.json')])
    assert report['status'] == 'depth_limit'
    assert report['graph_contract_hash'] == report['model_graph_hash'] == GRAPH_HASH
    assert report['model_normalization'] == 'none' and report['scoring_mode'] == 'per_child_scalar'


def test_no_normalization_artifact_rejects_conflicting_native_aliases(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export
    folder = tmp_path / 'weights'
    manifest = write_hamming(folder)
    manifest['hd1'] = 16
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='conflict'):
        load_native_export(folder)


def test_no_normalization_rejects_contradictory_batchnorm_metadata(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export
    folder = tmp_path / 'weights'
    manifest = write_hamming(folder)
    manifest['batchnorm'] = 'folded into preceding linear weights'
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='normalization'):
        load_native_export(folder)


@pytest.mark.parametrize('field', ['normalization', 'graph_hash'])
def test_explicit_null_native_metadata_is_not_treated_as_absent(tmp_path, field):
    from tpu_beam_search.native_artifacts import load_native_export
    folder = tmp_path / 'weights'
    manifest = write_hamming(folder)
    manifest[field] = None
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match=field):
        load_native_export(folder)
