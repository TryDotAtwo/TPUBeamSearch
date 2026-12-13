"""Native ResMLP LayerNorm export, scoring and bounded-search boundaries."""
import json

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest


def write_native_layernorm(root, *, dtype='bf16', output_dim=2):
    root.mkdir()
    manifest = dict(state_len=3, num_classes=3, hd1=16, hd2=8, nrd=1,
                    output_dim=output_dim, dtype=dtype, normalization='layernorm',
                    embedding='folded into position-class input table')
    (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    rng = np.random.default_rng(20261120)
    arrays = {}
    for name, rows, cols in (('input', 9, 16), ('hidden', 16, 8),
                             ('residual0_fc1', 8, 8), ('residual0_fc2', 8, 8)):
        arrays[name + '_weight_hxk'] = rng.normal(0, .2, (rows, cols))
        arrays[name + '_bias'] = rng.normal(0, .1, cols)
        arrays[name + '_ln_gamma'] = rng.uniform(.8, 1.2, cols)
        arrays[name + '_ln_beta'] = rng.normal(0, .1, cols)
    arrays['output_weight_hxk'] = rng.normal(0, .2, (8, output_dim))
    arrays['output_bias'] = rng.normal(0, .1, output_dim)
    for name, data in arrays.items():
        if dtype == 'bf16':
            np.asarray(data, dtype=ml_dtypes.bfloat16).view(np.uint16).astype('<u2').tofile(root / f'{name}.bf16')
        else:
            np.asarray(data, dtype='<f2').tofile(root / f'{name}.fp16')
    return manifest


def numpy_native_logits(states, weights, architecture):
    """Independent staged CPU oracle for the source's explicit BF16 boundaries."""
    def f32(value):
        return np.asarray(value, dtype=np.float32)
    def bf16(value):
        return np.asarray(value, dtype=ml_dtypes.bfloat16).astype(np.float32)
    def activate(value, layer, skip=None):
        value = f32(value) + f32(layer.dense.bias)
        centered = value - np.mean(value, axis=1, keepdims=True, dtype=np.float32)
        variance = np.mean(centered * centered, axis=1, keepdims=True, dtype=np.float32)
        normalized = centered / np.sqrt(variance + np.float32(1e-5))
        value = normalized * f32(layer.normalization.scale) + f32(layer.normalization.bias)
        if skip is not None:
            value = value + skip
        return bf16(np.maximum(value, 0))
    rows = np.arange(architecture.STATE_LEN)[None, :] * architecture.NUM_CLASSES + states[:, :architecture.STATE_LEN]
    hidden = bf16(f32(weights.input.dense.weight)[rows].sum(axis=1, dtype=np.float32))
    hidden = activate(hidden, weights.input)
    hidden = bf16(hidden @ f32(weights.hidden.dense.weight))
    hidden = activate(hidden, weights.hidden)
    for block in weights.residuals:
        branch = bf16(hidden @ f32(block.first.dense.weight))
        branch = activate(branch, block.first)
        branch = bf16(branch @ f32(block.second.dense.weight))
        hidden = activate(branch, block.second, skip=hidden)
    output = hidden @ f32(weights.output.weight)
    if weights.output.bias.shape[0] != 1:
        output = bf16(output)
    return output + f32(weights.output.bias)


@pytest.mark.parametrize('dtype', ['fp16', 'bf16'])
def test_native_layernorm_export_loads_both_formats(tmp_path, dtype):
    from tpu_beam_search.native_artifacts import load_native_export
    from tpu_beam_search.stream1_architecture import NormalizationKind
    folder = tmp_path / 'ln'
    write_native_layernorm(folder, dtype=dtype)
    arch, weights, provenance = load_native_export(folder)
    assert arch.NORMALIZATION is NormalizationKind.LAYER_NORM
    assert (arch.HIDDEN1, arch.HIDDEN2, arch.RESIDUAL_COUNT, arch.MOVE_COUNT) == (16, 8, 1, 2)
    assert weights.input.dense.weight.shape == (9, 16)
    assert weights.hidden.normalization.scale.shape == (8,)
    assert weights.residuals[0].second.normalization.bias.shape == (8,)
    assert len(provenance['files']) == 19 and provenance['source_dtype'] == dtype
    assert all(x.dtype == ml_dtypes.bfloat16 for x in (
        weights.input.dense.weight, weights.hidden.normalization.scale, weights.output.weight))


@pytest.mark.parametrize('output_dim', [1, 2])
def test_native_layernorm_reference_and_interpreter_match_staged_numpy(tmp_path, output_dim):
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    from tpu_beam_search.native_artifacts import load_native_export
    from tpu_beam_search.stream1_native_layernorm import native_layernorm_logits
    folder = tmp_path / 'ln'
    write_native_layernorm(folder, output_dim=output_dim)
    arch, weights, _ = load_native_export(folder)
    if output_dim == 1:
        from dataclasses import replace
        search_arch = replace(arch, MOVE_COUNT=2)
    else:
        search_arch = arch
    states = np.zeros((2, 128), np.uint8)
    states[:, :3] = [[0, 1, 2], [2, 1, 0]]
    expected = numpy_native_logits(states, weights, arch)
    options = dict(bm=2, bk_input=4, bn_input=8, bk_hidden=8, bn_hidden=8,
                   bk_residual=8, bn_residual=8, bk_output=8, bn_output=8)
    outputs = []
    for backend in ('reference', 'pallas'):
        actual = native_layernorm_logits(jnp.asarray(states), weights, arch,
            backend=backend, interpret=True, scalar_head=output_dim == 1,
            **(options if backend == 'pallas' else {}))
        outputs.append(np.asarray(actual))
        np.testing.assert_allclose(actual, expected, atol=.025, rtol=.01)
    np.testing.assert_allclose(outputs[0], outputs[1], atol=.025, rtol=.01)

    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[1, :2] = [1, 0]
    inputs = (np.take_along_axis(states[:, None, :], generators[None, :, :], axis=2).reshape(-1, 128)
              if output_dim == 1 else states)
    expected_logits = numpy_native_logits(inputs, weights, arch).reshape(2, 2)
    if output_dim == 1:
        expected_logits += 3
    expected_keys = np.rint(np.clip(expected_logits, 0, 7) * 64).astype(np.uint32).reshape(-1)
    score_outputs = []
    for backend in ('reference', 'pallas'):
        keys = prepare_model_score_batches(jnp.asarray(states), weights, search_arch,
            parent_batch=2, generators=jnp.asarray(generators), score_scale=64, score_max_q=7,
            backend=backend, interpret=True, pallas_options=options if backend == 'pallas' else None)
        assert keys.shape == (1, 1, 128)
        score_outputs.append(np.asarray(keys[0, 0, :4], np.int32))
        np.testing.assert_allclose(score_outputs[-1], expected_keys, atol=2, rtol=0)
        assert not np.any(np.asarray(keys[0, 0, 4:]))
    np.testing.assert_allclose(score_outputs[0], score_outputs[1], atol=2, rtol=0)


def test_native_layernorm_depth_zero_and_bad_affine_shape(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export, make_zobrist_words
    from tpu_beam_search.beam_search_api import search_model_frontiers
    folder = tmp_path / 'ln'
    write_native_layernorm(folder)
    arch, weights, _ = load_native_export(folder)
    goal = np.zeros(128, np.uint8)
    goal[:3] = [0, 1, 2]
    parents = np.zeros((4, 4, 128), np.uint8)
    parents[2, 0] = goal
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    result = search_model_frontiers(parents=parents, counts=np.array([0, 0, 1, 0], np.uint32),
        generators=generators, central=goal, zobrist=make_zobrist_words(3, 3, seed=8),
        weights=weights, architecture=arch, beam_width=4, max_depth=1,
        parent_batch=1, bank_capacity=128)
    assert result.status == 'solved' and result.depth == 0 and result.solution.moves == ()
    (folder / 'hidden_ln_gamma.bf16').write_bytes(b'\x00')
    with pytest.raises(ValueError, match='size'):
        load_native_export(folder)


def test_native_layernorm_jit_accepts_loaded_numpy_weights_as_closed_constants(tmp_path):
    from tpu_beam_search.native_artifacts import load_native_export
    from tpu_beam_search.stream1_native_layernorm import native_layernorm_logits
    folder = tmp_path / 'ln'
    write_native_layernorm(folder)
    arch, weights, _ = load_native_export(folder)
    states = jnp.zeros((2, 128), jnp.uint8)
    eager = native_layernorm_logits(states, weights, arch, backend='reference')
    compiled = jax.jit(lambda x: native_layernorm_logits(x, weights, arch, backend='reference'))(states)
    np.testing.assert_allclose(compiled, eager, atol=.025, rtol=.01)


@pytest.mark.parametrize('outputs', [1, 2])
def test_native_layernorm_depth_abstractly_lowers_for_four_v5e(outputs):
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from test_beam_fixed_score_depth import fixed_score_inputs
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    from tpu_beam_search.stream1_architecture import (DenseWeights, LayerNormDenseWeights,
        LayerNormResidualWeights, LayerNormWeights, NativeLayerNormWeights,
        NormalizationKind, Stream1Architecture)

    arch = Stream1Architecture(STATE_LEN=120, STATE_STORAGE_LEN=128, NUM_CLASSES=5,
        HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=1, MOVE_COUNT=2,
        NORMALIZATION=NormalizationKind.LAYER_NORM, EMBED_DIM=16)
    def dense(rows, cols):
        return DenseWeights(jnp.zeros((rows, cols), jnp.bfloat16), jnp.zeros(cols, jnp.bfloat16))
    def layer(rows, cols):
        return LayerNormDenseWeights(dense(rows, cols),
            LayerNormWeights(jnp.ones(cols, jnp.bfloat16), jnp.zeros(cols, jnp.bfloat16)))
    weights = NativeLayerNormWeights(layer(600, 128), layer(128, 128),
        (LayerNormResidualWeights(layer(128, 128), layer(128, 128)),), dense(128, outputs))
    inputs = list(fixed_score_inputs())
    values = (*inputs[:5], weights, *inputs[6:])
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, values[0])
    weight_specs = jax.tree.map(lambda _: part, weights)
    final_specs = jax.tree.map(lambda _: part, values[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    tiles = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                 bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)
    with jax.sharding.use_abstract_mesh(mesh):
        depth = make_model_score_depth_call(mesh, arch, parent_batch=1, bins=8, period=1,
            clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=2,
            recv_slot_capacity=6, score_scale=1, score_max_q=7, pallas_options=tiles)
        def local(*args):
            args = jax.tree.map(lambda value: value[0], args)
            return jax.tree.map(lambda value: value[None], depth(*args))
        specs = (state_specs, *(part,) * 4, weight_specs, *(part,) * 5, final_specs)
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=specs,
                                       out_specs=result_specs, check_vma=False))
        structs = jax.tree.map(lambda value: jax.ShapeDtypeStruct((4, *value.shape), value.dtype,
            sharding=NamedSharding(mesh, part)), values)
        ir = mapped.trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir
