"""Round-trip real upstream synthetic exports, without requiring Torch on TPU."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture(scope='module')
def upstream_fixture(tmp_path_factory):
    if importlib.util.find_spec('torch') is None:
        pytest.skip('offline conversion fixture requires Torch')
    root = Path(__file__).resolve().parents[1]
    upstream = root / '.local' / 'MultiGPUBeamSearch-upstream'
    if not (upstream / 'tools' / 'cube555' / 'export.py').is_file():
        pytest.skip('local upstream Cube555 source checkout unavailable')
    out = tmp_path_factory.mktemp('cube555-source') / 'fixture'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, str(root / 'validation/generate_cube555_native_fixture.py'),
                    '--upstream', str(upstream), '--output', str(out), '--rich-layout'],
                   cwd=root, env=env, capture_output=True, check=True)
    return out


def test_upstream_bundle_to_portable_and_cli(upstream_fixture, tmp_path):
    import jax
    import jax.numpy as jnp
    import torch
    from tpu_beam_search.cube555_artifacts import convert_native_cube555, load_portable_cube555
    from tpu_beam_search.cube555_mlp import cube555_mlp_logits
    from tpu_beam_search.cli import main

    source = upstream_fixture / 'export' / 'cube555_mlp'
    portable = tmp_path / 'portable'
    convert_native_cube555(source, portable)
    arch, weights, provenance = load_portable_cube555(portable)
    assert (arch.STATE_LEN, arch.STATE_STORAGE_LEN, arch.MOVE_COUNT, arch.RESIDUAL_COUNT) == (150, 256, 30, 1)
    assert provenance['graph_hash'] == '34ea3c69e27060a033f6dde9a596d00cf89d8c3cc64102319a3012de681f8275'
    assert provenance['move_names'] == [f'm{i}' for i in range(30)]
    bias = np.fromfile(source / 'output_bias.fp32', '<f4')
    np.testing.assert_array_equal(weights.output.bias, bias)
    with (source / 'features.ts').open('rb') as stream:
        features = torch.jit.load(stream, map_location='cpu').to(dtype=torch.bfloat16).eval()
    torch.set_num_threads(1)
    rng = np.random.default_rng(911)
    states = np.zeros((16, 256), np.uint8)
    states[:, :150] = np.stack([rng.permutation(150) for _ in range(16)])
    with torch.no_grad():
        hidden = features(torch.from_numpy(states[:, :150].copy()))
        head = torch.from_numpy(np.fromfile(source / 'output_weight.fp16', '<f2').reshape(8, 30))
        expected = hidden.float() @ head.to(torch.bfloat16).float() + torch.from_numpy(bias)
    actual = jax.jit(lambda x: cube555_mlp_logits(x, weights, arch))(jnp.asarray(states))
    np.testing.assert_allclose(np.asarray(actual), expected.numpy(), rtol=.03, atol=.025)
    report = main(['--weights', str(portable), '--puzzle-info', str(upstream_fixture/'puzzle_info.json'),
                   '--scramble', 'm0', '--max-depth', '0', '--beam', '4', '--output', str(tmp_path/'run.json')])
    assert report['status'] == 'depth_limit'
    assert report['model_family'] == 'cube555_mlp'
    assert report['model_graph_hash'] == provenance['graph_hash']
    assert report['weights_source_dtype'] == 'fp16'
    assert report['weights_conversion'] == 'fp16_to_bfloat16'


def test_native_readout_files_are_authoritative(upstream_fixture, tmp_path):
    from tpu_beam_search.cube555_artifacts import convert_native_cube555, load_portable_cube555

    source = tmp_path / 'source'
    shutil.copytree(upstream_fixture/'export'/'cube555_mlp', source)
    raw = np.fromfile(source/'output_weight.fp16', '<f2')
    raw[0] = np.float16(.5)
    raw.tofile(source/'output_weight.fp16')
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    manifest['files']['output_weight.fp16'] = hashlib.sha256((source/'output_weight.fp16').read_bytes()).hexdigest()
    (source/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    convert_native_cube555(source, tmp_path/'portable')
    _, weights, _ = load_portable_cube555(tmp_path/'portable')
    assert float(weights.output.weight[0, 0]) == .5


@pytest.mark.parametrize('corruption', ['hash', 'semantics', 'layout', 'nonhalf_bias'])
def test_source_contract_corruption_is_rejected(upstream_fixture, tmp_path, corruption):
    from tpu_beam_search.cube555_artifacts import convert_native_cube555

    source = tmp_path/'source'
    shutil.copytree(upstream_fixture/'export'/'cube555_mlp', source)
    manifest_path = source/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if corruption == 'hash':
        (source/'output_weight.fp16').write_bytes(b'bad')
    elif corruption == 'semantics':
        manifest['readout_semantics'] = 'legacy_fp16_head'
    elif corruption == 'layout':
        layout = json.loads((source/'layout.json').read_text(encoding='utf-8'))
        layout['_move_names'].reverse()
        (source/'layout.json').write_text(json.dumps(layout), encoding='utf-8')
        h = hashlib.sha256((source/'layout.json').read_bytes()).hexdigest()
        manifest['files']['layout.json'] = manifest['layout_sha256'] = h
    else:
        bias = np.fromfile(source/'output_bias.fp32', '<f4')
        bias[0] = .1234567
        bias.tofile(source/'output_bias.fp32')
        manifest['files']['output_bias.fp32'] = hashlib.sha256((source/'output_bias.fp32').read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError):
        convert_native_cube555(source, tmp_path/'portable')
    assert not (tmp_path/'portable').exists()


def test_portable_archive_tampering_and_move_renaming_are_rejected(upstream_fixture, tmp_path):
    from tpu_beam_search.cube555_artifacts import convert_native_cube555, load_portable_cube555
    from tpu_beam_search.cli import main

    source = upstream_fixture/'export'/'cube555_mlp'
    portable = tmp_path/'portable'
    convert_native_cube555(source, portable)
    info = json.loads((source/'puzzle_info.json').read_text(encoding='utf-8'))
    names = list(info['generators'])
    names[0] = 'renamed'
    info['generators'] = dict(zip(names, info['generators'].values()))
    renamed = tmp_path/'renamed.json'
    renamed.write_text(json.dumps(info), encoding='utf-8')
    with pytest.raises(ValueError, match='move names'):
        main(['--weights', str(portable), '--puzzle-info', str(renamed), '--scramble=',
              '--max-depth', '0', '--beam', '4', '--output', str(tmp_path/'run.json')])
    with (portable/'parameters.npz').open('ab') as stream:
        stream.write(b'tampering')
    with pytest.raises(ValueError, match='checksum'):
        load_portable_cube555(portable)


def test_portable_loader_does_not_import_torch():
    root = Path(__file__).resolve().parents[1]
    fixture = root/'validation/fixtures/cube555_native_stress'
    code = '''
import builtins
import sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise AssertionError('portable loader imported Torch')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from tpu_beam_search.cube555_artifacts import load_portable_cube555
arch, weights, source = load_portable_cube555(sys.argv[1])
assert arch.STATE_LEN == 150 and arch.MOVE_COUNT == 30
assert source['family'] == 'cube555_mlp'
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(root/'src'))
    subprocess.run([sys.executable, '-c', code, str(fixture)], cwd=root, env=env,
                   capture_output=True, check=True)


@pytest.mark.skipif(os.environ.get('TPUBEAM_RUN_SLOW_INTERPRETER') != '1',
                    reason='opt-in: full Pallas CPU interpreter compilation is resource intensive')
def test_upstream_export_drives_one_interpreted_search_depth(upstream_fixture, tmp_path):
    """A synthetic exported model reaches publication; this is not TPU evidence."""
    from tpu_beam_search.cube555_artifacts import load_portable_cube555

    portable = tmp_path/'portable'
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(root/'src'))
    subprocess.run([sys.executable, '-m', 'tpu_beam_search.cube555_artifacts', '--source',
                    str(upstream_fixture/'export'/'cube555_mlp'), '--output', str(portable)],
                   cwd=root, env=env, capture_output=True, check=True)
    from test_cube555_mlp_search import _check_single_rank_interpreter_depth
    arch, weights, _ = load_portable_cube555(portable)
    _check_single_rank_interpreter_depth(arch, weights)
