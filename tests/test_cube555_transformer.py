"""Source-exported Cube555 Transformer scoring and artifact admission."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_cube555_native_artifacts import upstream_fixture


def test_source_transformer_portable_matches_upstream_bf16(upstream_fixture, tmp_path):
    torch = pytest.importorskip('torch')
    from tpu_beam_search.cube555_transformer import cube555_transformer_logits
    from tpu_beam_search.cube555_transformer_artifacts import (
        convert_native_cube555_transformer, load_portable_cube555_transformer)

    source = upstream_fixture/'export'/'cube555_transformer'
    output = tmp_path/'portable'
    convert_native_cube555_transformer(source, output)
    arch, weights, provenance = load_portable_cube555_transformer(output)
    assert (arch.STATE_LEN, arch.STATE_STORAGE_LEN, arch.MOVE_COUNT, weights.heads) == (150, 256, 30, 2)
    assert provenance['family'] == 'cube555_transformer'
    assert provenance['graph_hash'] == '34ea3c69e27060a033f6dde9a596d00cf89d8c3cc64102319a3012de681f8275'

    with (source/'features.ts').open('rb') as stream:
        reference = torch.jit.load(stream, map_location='cpu').to(dtype=torch.bfloat16).eval()
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261201)
    states = np.full((8, 256), 255, np.uint8)
    states[:, :150] = np.stack([rng.permutation(150) for _ in range(len(states))])
    head = np.fromfile(source/'output_weight.fp16', '<f2').reshape(8, 30)
    bias = np.fromfile(source/'output_bias.fp32', '<f4')
    with torch.no_grad():
        features = reference(torch.from_numpy(states[:, :150].copy()))
        expected = features.float() @ torch.from_numpy(head).to(torch.bfloat16).float() + torch.from_numpy(bias)
    actual = jax.jit(lambda x: cube555_transformer_logits(x, weights, arch))(jnp.asarray(states))
    np.testing.assert_allclose(np.asarray(actual), expected.numpy(), rtol=.03, atol=.01)
    assert np.isfinite(actual).all()


def test_transformer_loader_checks_source_and_output_graph(upstream_fixture, tmp_path):
    from tpu_beam_search.cube555_transformer_artifacts import (
        convert_native_cube555_transformer, load_portable_cube555_transformer)
    from tpu_beam_search.cli import main

    source = upstream_fixture/'export'/'cube555_transformer'
    portable = tmp_path/'portable'
    convert_native_cube555_transformer(source, portable)
    report = main(['--weights', str(portable), '--puzzle-info', str(upstream_fixture/'puzzle_info.json'),
                   '--scramble', 'm0', '--max-depth', '0', '--beam', '4', '--output', str(tmp_path/'run.json')])
    assert report['status'] == 'depth_limit' and report['model_family'] == 'cube555_transformer'
    info = json.loads((source/'puzzle_info.json').read_text(encoding='utf-8'))
    names = list(info['generators'])
    names[0] = 'renamed'
    info['generators'] = dict(zip(names, info['generators'].values()))
    graph = tmp_path/'renamed.json'
    graph.write_text(json.dumps(info), encoding='utf-8')
    with pytest.raises(ValueError, match='move names'):
        main(['--weights', str(portable), '--puzzle-info', str(graph), '--scramble=', '--max-depth', '0',
              '--beam', '4', '--output', str(tmp_path/'rejected.json')])
    with (portable/'parameters.npz').open('ab') as stream:
        stream.write(b'tampering')
    with pytest.raises(ValueError, match='checksum'):
        load_portable_cube555_transformer(portable)


def test_transformer_rejects_invalid_head_count_and_source_hash(upstream_fixture, tmp_path):
    from tpu_beam_search.cube555_transformer_artifacts import (
        convert_native_cube555_transformer, load_portable_cube555_transformer)

    source = tmp_path/'source'
    shutil.copytree(upstream_fixture/'export'/'cube555_transformer', source)
    with (source/'features.ts').open('ab') as stream:
        stream.write(b'tampering')
    with pytest.raises(ValueError, match='checksum'):
        convert_native_cube555_transformer(source, tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()
    convert_native_cube555_transformer(upstream_fixture/'export'/'cube555_transformer', tmp_path/'good')
    manifest_path = tmp_path/'good'/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['heads'] = 3
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='head'):
        load_portable_cube555_transformer(tmp_path/'good')


def test_rejects_script_layout_inconsistent_with_hashed_layout(upstream_fixture, tmp_path):
    torch = pytest.importorskip('torch')
    from tpu_beam_search.cube555_transformer_artifacts import convert_native_cube555_transformer
    source = tmp_path/'source'
    shutil.copytree(upstream_fixture/'export'/'cube555_transformer', source)
    with (source/'features.ts').open('rb') as stream:
        script = torch.jit.load(stream, map_location='cpu')
    script.model.heads[0] = (script.model.heads[0] + 1) % 150
    with (source/'features.ts').open('wb') as stream:
        torch.jit.save(script, stream)
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    manifest['files']['features.ts'] = hashlib.sha256((source/'features.ts').read_bytes()).hexdigest()
    (source/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='layout buffer'):
        convert_native_cube555_transformer(source, tmp_path/'portable')


def test_transformer_portable_loader_needs_no_torch(upstream_fixture, tmp_path):
    from tpu_beam_search.cube555_transformer_artifacts import convert_native_cube555_transformer
    convert_native_cube555_transformer(upstream_fixture/'export'/'cube555_transformer', tmp_path/'portable')
    root = Path(__file__).resolve().parents[1]
    code = '''
import builtins, sys
orig = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise AssertionError('portable loader imported Torch')
    return orig(name, *args, **kwargs)
builtins.__import__ = guarded
from tpu_beam_search.cube555_transformer_artifacts import load_portable_cube555_transformer
arch, weights, p = load_portable_cube555_transformer(sys.argv[1])
assert arch.MOVE_COUNT == 30 and weights.heads == 2
'''
    env = dict(os.environ, PYTHONPATH=str(root/'src'), PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, '-c', code, str(tmp_path/'portable')],
                   cwd=root, env=env, capture_output=True, check=True)


def test_transformer_score_batches_preserve_order_and_nonfinite_guard(upstream_fixture, tmp_path, monkeypatch):
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    from tpu_beam_search.cube555_transformer import cube555_transformer_logits
    from tpu_beam_search.cube555_transformer_artifacts import (
        convert_native_cube555_transformer, load_portable_cube555_transformer)

    output = tmp_path/'portable'
    convert_native_cube555_transformer(upstream_fixture/'export'/'cube555_transformer', output)
    arch, weights, _ = load_portable_cube555_transformer(output)
    parents = jnp.asarray(np.pad(np.stack([np.arange(150), np.arange(149, -1, -1)]).astype(np.uint8),
                                 ((0, 0), (0, 106)), constant_values=255))
    expected = np.rint(np.clip(np.asarray(cube555_transformer_logits(parents, weights, arch)), 0, 300)*1024)
    actual = np.asarray(prepare_model_score_batches(parents, weights, arch, parent_batch=2, backend='reference'))
    np.testing.assert_array_equal(actual[0, 0, :60], expected.reshape(-1).astype(np.uint32))
    assert np.all(actual[0, 0, 60:] == 0)
    def bad_logits(states, weights, architecture):
        del weights, architecture
        return jnp.zeros((states.shape[0], 30), jnp.float32).at[0, :2].set(jnp.array([jnp.nan, jnp.inf]))
    monkeypatch.setattr('tpu_beam_search.beam_model_depth.cube555_transformer_logits', bad_logits)
    invalid = np.asarray(prepare_model_score_batches(parents, weights, arch, parent_batch=2, backend='reference'))
    np.testing.assert_array_equal(invalid[0, 0, :3], [0xffffffff, 0xffffffff, 0])


def test_transformer_full_search_abstractly_lowers_for_four_v5e(upstream_fixture, tmp_path):
    """JAX lowering only: this does not compile Mosaic or execute on TPU."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from test_beam_fixed_score_depth import fixed_score_inputs
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    from tpu_beam_search.cube555_transformer_artifacts import (
        convert_native_cube555_transformer, load_portable_cube555_transformer)

    output = tmp_path/'portable'
    convert_native_cube555_transformer(upstream_fixture/'export'/'cube555_transformer', output)
    arch, weights, _ = load_portable_cube555_transformer(output)
    inputs = list(fixed_score_inputs())
    inputs[1:5] = [jnp.zeros((2, 256), jnp.uint8),
        jnp.tile(jnp.arange(256, dtype=jnp.int32), (30, 1)),
        jnp.zeros(256, jnp.uint8), jnp.zeros((4, 256 * 150), jnp.uint32)]
    inputs[5] = weights
    inputs[-1] = inputs[-1]._replace(frontier=jnp.zeros((128, 256), jnp.uint8))
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs, weight_specs, final_specs = (jax.tree.map(lambda _: part, inputs[i]) for i in (0, 5, -1))
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    with jax.sharding.use_abstract_mesh(mesh):
        depth = make_model_score_depth_call(mesh, arch, parent_batch=1, bins=32, period=1,
            clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=30,
            recv_slot_capacity=90, score_scale=1, score_max_q=31, inference_batch=2)
        def local(*args):
            args = jax.tree.map(lambda value: value[0], args)
            return jax.tree.map(lambda value: value[None], depth(*args))
        specs = (state_specs, *(part,) * 4, weight_specs, *(part,) * 5, final_specs)
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=specs,
                                       out_specs=result_specs, check_vma=False))
        structs = jax.tree.map(lambda value: jax.ShapeDtypeStruct((4, *value.shape), value.dtype,
            sharding=NamedSharding(mesh, part)), tuple(inputs))
        ir = mapped.trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir and 'stablehlo.dot_general' in ir
