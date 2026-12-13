"""FP16-preserving scoring stays explicit through loading and search admission."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_beam_search_api import default_geometry_fixture
from test_native_artifacts import write_model
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights


def test_native_loader_preserves_fp16_bits_only_when_explicit(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export
    folder = tmp_path / 'fp16'
    write_model(folder)
    np.array([1.00390625, -2], dtype='<f2').tofile(folder / 'output_bias.fp16')
    _, original, info = load_native_export(folder, preserve_fp16=True)
    _, default, default_info = load_native_export(folder)
    assert original.output.bias.dtype == np.float32
    assert original.output.bias[0] == 1.00390625
    assert float(default.output.bias[0]) == 1.0
    assert info['target_dtype'] == 'float32_preserving_fp16'
    assert default_info['target_dtype'] == 'bfloat16'
    bf16 = tmp_path / 'bf16'
    write_model(bf16, dtype='bf16')
    with pytest.raises(ValueError, match='FP16'):
        load_native_export(bf16, preserve_fp16=True)


def test_precise_score_batches_keep_parent_move_order_and_rounding():
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    arch = Stream1Architecture(STATE_LEN=1, STATE_STORAGE_LEN=128, NUM_CLASSES=2,
                               HIDDEN1=1, HIDDEN2=1, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    weights = Stream1Weights(
        DenseWeights(jnp.array([[1.00390625], [2.00390625]], jnp.float32), jnp.zeros(1, jnp.float32)),
        DenseWeights(jnp.ones((1, 1), jnp.float32), jnp.zeros(1, jnp.float32)), (),
        DenseWeights(jnp.array([[1, 2]], jnp.float32), jnp.zeros(2, jnp.float32)))
    parents = jnp.zeros((2, 128), jnp.uint8).at[1, 0].set(1)
    scores = prepare_model_score_batches(parents, weights, arch, parent_batch=2,
                                         scoring_precision='fp16_precise')
    np.testing.assert_array_equal(np.asarray(scores)[0, 0, :4], [1028, 2056, 2052, 4104])
    assert not np.asarray(scores)[0, 0, 4:].any()


def test_precise_search_rejects_ambiguous_or_unsupported_weights_before_device():
    from tpu_beam_search.beam_search_api import search_model_frontiers
    options = default_geometry_fixture(24)
    with pytest.raises(ValueError, match='float32'):
        search_model_frontiers(**options, scoring_precision='fp16_precise')
    precise = dict(options, weights=jax.tree.map(lambda x: x.astype(jnp.float32), options['weights']))
    assert search_model_frontiers(**precise, scoring_precision='fp16_precise').status == 'exhausted'
    with pytest.raises(ValueError, match='BF16'):
        search_model_frontiers(**precise)
    with pytest.raises(ValueError, match='scoring precision'):
        search_model_frontiers(**options, scoring_precision='unknown')


@pytest.mark.parametrize('bad_value', [1.0001, float('nan'), float('inf'), 65536.0])
def test_precise_search_rejects_values_not_representable_as_finite_fp16(bad_value):
    from tpu_beam_search.beam_search_api import search_model_frontiers
    options = default_geometry_fixture(24)
    weights = jax.tree.map(lambda x: x.astype(jnp.float32), options['weights'])
    weights = weights._replace(output=weights.output._replace(
        bias=weights.output.bias.at[0].set(bad_value)))
    with pytest.raises(ValueError, match='finite, exactly representable FP16'):
        search_model_frontiers(**dict(options, weights=weights), scoring_precision='fp16_precise')


def test_cli_records_precise_weight_conversion(tmp_path):
    from tpu_beam_search.cli import main
    folder = tmp_path / 'weights'
    write_model(folder)
    puzzle = tmp_path / 'puzzle.json'
    puzzle.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    report = main(['--weights', str(folder), '--puzzle-info', str(puzzle), '--scramble', 'turn',
                   '--max-depth', '0', '--beam', '4', '--scoring-precision', 'fp16_precise',
                   '--output', str(tmp_path / 'result.json')])
    assert report['status'] == 'depth_limit'
    assert report['scoring_precision'] == 'fp16_precise'
    assert report['weights_conversion'] == 'fp16_to_float32_preserving_values'
