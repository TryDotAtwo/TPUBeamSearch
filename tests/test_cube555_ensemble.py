"""Explicit ordered FP32 blending before one beam-score quantization."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_cube555_native_artifacts import upstream_fixture


@pytest.fixture
def converted(upstream_fixture, tmp_path):
    from tpu_beam_search.cube555_artifacts import convert_native_cube555, load_portable_cube555
    from tpu_beam_search.cube555_transformer_artifacts import (
        convert_native_cube555_transformer, load_portable_cube555_transformer)
    a, b = tmp_path/'transformer', tmp_path/'mlp'
    convert_native_cube555_transformer(upstream_fixture/'export'/'cube555_transformer', a)
    convert_native_cube555(upstream_fixture/'export'/'cube555_mlp', b)
    return a, b, load_portable_cube555_transformer(a), load_portable_cube555(b)


def test_ensemble_matches_upstream_source_bf16_and_head_blend(upstream_fixture, converted):
    torch = pytest.importorskip('torch')
    from tpu_beam_search.cube555_ensemble import Cube555EnsembleWeights, cube555_ensemble_logits

    _, _, (arch, transformer, _), (_, mlp, _) = converted
    ensemble = Cube555EnsembleWeights((transformer, mlp), (.8, .2))
    rng = np.random.default_rng(20261202)
    states = np.full((8, 256), 255, np.uint8)
    states[:, :150] = np.stack([rng.permutation(150) for _ in range(len(states))])
    torch.set_num_threads(1)
    source_logits = []
    for name in ('cube555_transformer', 'cube555_mlp'):
        source = upstream_fixture/'export'/name
        with (source/'features.ts').open('rb') as stream:
            model = torch.jit.load(stream, map_location='cpu').to(dtype=torch.bfloat16).eval()
        width = model.model.q_head.weight.shape[1]
        head = torch.from_numpy(np.fromfile(source/'output_weight.fp16', '<f2').reshape(width, 30))
        bias = torch.from_numpy(np.fromfile(source/'output_bias.fp32', '<f4'))
        with torch.no_grad():
            source_logits.append((model(torch.from_numpy(states[:, :150].copy())).float()
                                  @ head.to(torch.bfloat16).float() + bias).numpy())
    expected = np.float32(.8)*source_logits[0] + np.float32(.2)*source_logits[1]
    actual = jax.jit(lambda value: cube555_ensemble_logits(value, ensemble, arch))(jnp.asarray(states))
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=.04, atol=.015)


def test_ensemble_combines_unclamped_logits_and_guards_each_member(converted, monkeypatch):
    import tpu_beam_search.cube555_ensemble as module
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches

    _, _, (arch, transformer, _), (_, mlp, _) = converted
    ensemble = module.Cube555EnsembleWeights((transformer, mlp), (.8, .2))
    monkeypatch.setattr(module, 'cube555_transformer_logits',
                        lambda states, weights, arch: jnp.full((len(states), 30), 5., jnp.float32))
    monkeypatch.setattr(module, 'cube555_mlp_logits',
                        lambda states, weights, arch: jnp.full((len(states), 30), -12., jnp.float32))
    parents = jnp.zeros((1, 256), jnp.uint8)
    result = prepare_model_score_batches(parents, ensemble, arch, parent_batch=1, backend='reference')
    # 5*.8 + (-12)*.2 = 1.6, whereas clamping members first would yield 4.
    assert int(result[0, 0, 0]) == 1638
    monkeypatch.setattr(module, 'cube555_mlp_logits',
                        lambda states, weights, arch: jnp.full((len(states), 30), jnp.nan))
    invalid = prepare_model_score_batches(parents, ensemble, arch, parent_batch=1, backend='reference')
    assert int(invalid[0, 0, 0]) == 0xffffffff


def test_ensemble_coefficients_are_explicit_finite_and_unnormalized(converted):
    from tpu_beam_search.cube555_ensemble import Cube555EnsembleWeights
    _, _, (_, transformer, _), (_, mlp, _) = converted
    ensemble = Cube555EnsembleWeights((transformer, mlp), (2., -.5))
    assert ensemble.coefficients == (2., -.5)
    for coefficients in ((1.,), (float('nan'), 1.), (True, 1.), (1e40, 1.)):
        with pytest.raises(ValueError):
            Cube555EnsembleWeights((transformer, mlp), coefficients)


def test_cli_ensemble_requires_matching_graph_and_explicit_coefficients(converted, upstream_fixture, tmp_path):
    from tpu_beam_search.cli import main
    transformer, mlp, _, _ = converted
    common = ['--weights', str(transformer), '--ensemble-member', str(mlp),
        '--puzzle-info', str(upstream_fixture/'puzzle_info.json'), '--scramble', 'm0',
        '--max-depth', '0', '--beam', '4', '--output', str(tmp_path/'run.json')]
    with pytest.raises(ValueError, match='coefficients'):
        main(common)
    report = main([*common, '--ensemble-coefficients', '.8', '.2'])
    assert report['status'] == 'depth_limit' and report['model_family'] == 'cube555_ensemble'
    assert [entry['family'] for entry in report['ensemble_members']] == ['cube555_transformer', 'cube555_mlp']
    assert [entry['coefficient'] for entry in report['ensemble_members']] == [float(np.float32(.8)), float(np.float32(.2))]
    manifest_path = mlp/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['move_names'][0] = 'wrong'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='move names'):
        main([*common, '--ensemble-coefficients', '.8', '.2'])


def test_ensemble_scorer_abstractly_lowers_for_four_v5e(converted):
    """Scorer lowering only; no Mosaic compilation or physical execution."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.cube555_ensemble import Cube555EnsembleWeights, cube555_ensemble_logits
    _, _, (arch, transformer, _), (_, mlp, _) = converted
    weights = Cube555EnsembleWeights((transformer, mlp), (.8, .2))
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    weight_specs = jax.tree.map(lambda _: part, weights)
    with jax.sharding.use_abstract_mesh(mesh):
        def local(states, distributed):
            model = jax.tree.map(lambda value: value[0], distributed)
            return cube555_ensemble_logits(states[0], model, arch)[None]
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, weight_specs),
                                       out_specs=part, check_vma=False))
        sharding = NamedSharding(mesh, part)
        states = jax.ShapeDtypeStruct((4, 2, 256), jnp.uint8, sharding=sharding)
        structs = jax.tree.map(lambda value: jax.ShapeDtypeStruct((4, *value.shape), value.dtype,
                                                                  sharding=sharding), weights)
        ir = mapped.trace(states, structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'stablehlo.dot_general' in ir and 'stablehlo.optimization_barrier' in ir
