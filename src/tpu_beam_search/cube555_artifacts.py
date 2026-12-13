"""Convert an upstream Cube555 ResMLP export to a graph-bound TPU artifact.

Conversion reads TorchScript parameters, not arbitrary TorchScript execution
semantics.  It is intended for bundles made by the MultiGPU Cube555 exporter;
hashes bind the bytes but cannot prove model training provenance.  Torch is
only required by the offline converter; the portable loader uses NumPy/JAX.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from .cube555_mlp import cube555_mlp_from_state_dict
from .native_artifacts import _unique_dict, load_puzzle_graph


_NATIVE_FILES = {'features.ts', 'output_weight.fp16', 'output_bias.fp32',
                 'layout.json', 'puzzle_info.json'}
_PORTABLE_FAMILY = 'tpu_cube555_resmlp'
_HEX = re.compile(r'[0-9a-f]{64}\Z')


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    value = json.loads(Path(path).read_bytes(), object_pairs_hook=_unique_dict)
    if not isinstance(value, dict):
        raise ValueError('Cube555 JSON must be an object')
    return value


def _sha(value):
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _validate_layout(layout, names):
    def integers(values, count, upper):
        return (isinstance(values, list) and len(values) == count
                and all(type(x) is int and 0 <= x < upper for x in values))

    if (layout.get('state_size') != 150 or layout.get('num_pieces') != 98
            or layout.get('n_actions') != 30 or layout.get('_move_names') != names):
        raise ValueError('Cube555 feature layout / move order mismatch')
    vocab, types, orbits = layout.get('sticker_vocab'), layout.get('num_piece_types'), layout.get('orbit_sizes')
    if (type(vocab) is not int or not 1 <= vocab <= 150
            or type(types) is not int or not 1 <= types <= 98
            or not isinstance(orbits, list) or not orbits
            or any(type(x) is not int or x <= 0 for x in orbits)
            or not integers(layout.get('head_facelet'), 98, 150)
            or len(set(layout['head_facelet'])) != 98
            or not integers(layout.get('sticker_local'), 150, vocab)
            or not integers(layout.get('sticker_orbit'), 150, len(orbits))
            or not integers(layout.get('piece_types'), 98, types)):
        raise ValueError('invalid Cube555 feature layout indices')


def _parameter_names(residual_count):
    names = {'embedding.weight', 'input_stack.0.weight', 'input_stack.0.bias',
             'input_stack.1.weight', 'input_stack.1.bias', 'q_head.weight', 'q_head.bias'}
    names.update(f'res_blocks.{index}.{layer}.{kind}'
                 for index in range(residual_count)
                 for layer in ('lin1', 'lin2', 'ln1', 'ln2')
                 for kind in ('weight', 'bias'))
    return names


def _native_manifest(root, *, family='cube555_mlp'):
    if family not in ('cube555_mlp', 'cube555_transformer'):
        raise ValueError('unsupported Cube555 native family')
    manifest = _json(root / 'manifest.json')
    width = manifest.get('feature_dim')
    required = {'schema_version': 1, 'family': family, 'dtype': 'fp16',
        'state_len': 150, 'num_classes': 150, 'output_dim': 30, 'layernorm_eps': 1e-5,
        'residual_count': 1, 'normalization': 'none', 'planning_descriptor_only': True,
        'score_semantics': 'distance_q', 'readout_semantics': 'fp16_features_fp32_accumulation',
        'feature_input_dtype': 'uint8', 'feature_output_dtype': 'fp16',
        'output_weight_layout': 'hidden_by_output'}
    if (any(manifest.get(key) != value for key, value in required.items())
            or type(manifest.get('schema_version')) is not int
            or type(manifest.get('residual_count')) is not int
            or manifest.get('planning_descriptor_only') is not True
            or type(width) is not int or not 8 <= width <= 65536 or width % 8
            or type(manifest.get('hidden1')) is not int or manifest['hidden1'] != width
            or type(manifest.get('hidden2')) is not int or manifest['hidden2'] != width
            or not _sha(manifest.get('graph_hash'))
            or any(not _sha(manifest.get(key)) for key in
                   ('checkpoint_sha256', 'layout_sha256', 'puzzle_info_sha256'))):
        raise ValueError('Cube555 native execution contract mismatch')
    bindings = manifest.get('files')
    if not isinstance(bindings, dict) or set(bindings) != _NATIVE_FILES or any(not _sha(x) for x in bindings.values()):
        raise ValueError('Cube555 native bundle requires exact file hashes')
    for name in sorted(_NATIVE_FILES):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or _hash(path) != bindings[name]:
            raise ValueError('Cube555 native checksum mismatch: ' + name)
    if (bindings['layout.json'] != manifest['layout_sha256']
            or bindings['puzzle_info.json'] != manifest['puzzle_info_sha256']):
        raise ValueError('Cube555 source hash mismatch')
    graph = load_puzzle_graph(root/'puzzle_info.json', classes=150, storage_len=256)
    if (graph.state_len != 150 or len(graph.names) != 30
            or not np.array_equal(graph.central[:150], np.arange(150))
            or graph.graph_hash != manifest['graph_hash']
            or list(graph.names) != manifest.get('move_names')):
        raise ValueError('Cube555 ordered graph / move names mismatch')
    _validate_layout(_json(root/'layout.json'), list(graph.names))
    return manifest


def convert_native_cube555(source, output):
    """Convert a source exporter bundle to a new portable directory."""
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('portable output already exists')
    manifest = _native_manifest(source)
    width = manifest['feature_dim']
    weight_path, bias_path = source/'output_weight.fp16', source/'output_bias.fp32'
    if weight_path.stat().st_size != width*30*2 or bias_path.stat().st_size != 30*4:
        raise ValueError('Cube555 native readout size mismatch')
    head = np.fromfile(weight_path, dtype='<f2').reshape(width, 30)
    bias = np.fromfile(bias_path, dtype='<f4')
    if not np.isfinite(head).all() or not np.isfinite(bias).all():
        raise ValueError('Cube555 native readout must be finite')
    with np.errstate(over='ignore', invalid='ignore'):
        half_bias = bias.astype(np.float16)
    if not np.isfinite(half_bias).all() or not np.array_equal(half_bias.astype(np.float32), bias):
        raise ValueError('Cube555 native FP32 bias must be FP16-rounded')

    try:
        import torch
    except ImportError as error:
        raise ValueError('Torch is required for offline Cube555 conversion') from error
    with (source/'features.ts').open('rb') as stream:
        script = torch.jit.load(stream, map_location='cpu')
    if (getattr(script, 'original_name', None) != 'Features'
            or getattr(getattr(script, 'model', None), 'original_name', None) != 'ResMLPQ'):
        raise ValueError('expected MultiGPU Cube555 ResMLPQ Features script')
    state = {}
    for name, value in script.state_dict().items():
        if not name.startswith('model.') or value.dtype != torch.float16:
            raise ValueError('unsupported Cube555 native TorchScript parameters')
        key = name.removeprefix('model.')
        if key.startswith('v_head.'):
            continue
        state[key] = value.detach().cpu().numpy().copy()
    # The native executor uses these separate files, not the heads in features.ts.
    state['q_head.weight'] = head.T.copy()
    state['q_head.bias'] = bias.copy()
    arch, _ = cube555_mlp_from_state_dict(state)
    if set(state) != _parameter_names(arch.RESIDUAL_COUNT) or arch.HIDDEN1 != width:
        raise ValueError('Cube555 native model parameter contract mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cube555-convert-', dir=output.parent) as tmp:
        tmp = Path(tmp)
        with (tmp/'parameters.npz').open('wb') as stream:
            np.savez(stream, **state)
        portable = {'schema_version': 1, 'family': _PORTABLE_FAMILY, 'source_family': 'cube555_mlp',
            'source_dtype': 'fp16', 'graph_hash': manifest['graph_hash'], 'move_names': manifest['move_names'],
            'feature_dim': width, 'embed_dim': arch.EMBED_DIM, 'residual_count': arch.RESIDUAL_COUNT,
            'source_checkpoint_sha256': manifest['checkpoint_sha256'],
            'source_files': {'manifest.json': _hash(source/'manifest.json'), **manifest['files']},
            'files': {'parameters.npz': _hash(tmp/'parameters.npz')}}
        (tmp/'manifest.json').write_text(json.dumps(portable, indent=2)+'\n', encoding='utf-8')
        tmp.rename(output)
    return portable


def load_portable_cube555(folder):
    """Load the portable graph-bound ResMLP without importing Torch."""
    root = Path(folder).resolve()
    manifest = _json(root/'manifest.json')
    names = manifest.get('move_names')
    files = manifest.get('files')
    if (type(manifest.get('schema_version')) is not int or manifest['schema_version'] != 1
            or manifest.get('family') != _PORTABLE_FAMILY or manifest.get('source_family') != 'cube555_mlp'
            or manifest.get('source_dtype') != 'fp16' or not _sha(manifest.get('graph_hash'))
            or not _sha(manifest.get('source_checkpoint_sha256'))
            or not isinstance(names, list) or len(names) != 30
            or any(not isinstance(x, str) or not x for x in names) or len(set(names)) != 30
            or not isinstance(files, dict) or set(files) != {'parameters.npz'}
            or not _sha(files['parameters.npz'])
            or not isinstance(manifest.get('source_files'), dict)
            or set(manifest['source_files']) != (_NATIVE_FILES | {'manifest.json'})
            or any(not _sha(x) for x in manifest['source_files'].values())):
        raise ValueError('invalid portable Cube555 manifest')
    archive = (root/'parameters.npz').resolve()
    if not archive.is_relative_to(root) or _hash(archive) != files['parameters.npz']:
        raise ValueError('portable Cube555 checksum mismatch')
    with np.load(archive, allow_pickle=False) as data:
        if len(data.files) != len(set(data.files)):
            raise ValueError('duplicate portable Cube555 parameters')
        state = {name: data[name] for name in data.files}
    if ('q_head.bias' not in state or state['q_head.bias'].dtype != np.dtype('<f4')
            or any(value.dtype != np.dtype('<f2') for name, value in state.items() if name != 'q_head.bias')):
        raise ValueError('portable Cube555 parameter dtype mismatch')
    bias = state['q_head.bias']
    with np.errstate(over='ignore', invalid='ignore'):
        half_bias = bias.astype(np.float16)
    if not np.isfinite(half_bias).all() or not np.array_equal(half_bias.astype(np.float32), bias):
        raise ValueError('portable Cube555 FP32 bias must be FP16-rounded')
    arch, weights = cube555_mlp_from_state_dict(state)
    if (set(state) != _parameter_names(arch.RESIDUAL_COUNT)
            or manifest.get('feature_dim') != arch.HIDDEN1
            or manifest.get('embed_dim') != arch.EMBED_DIM
            or manifest.get('residual_count') != arch.RESIDUAL_COUNT):
        raise ValueError('portable Cube555 model parameter contract mismatch')
    provenance = {'source_dtype': 'fp16', 'target_dtype': 'bfloat16',
        'normalization': 'layernorm_cube555_resmlp', 'family': 'cube555_mlp',
        'graph_hash': manifest['graph_hash'], 'move_names': names,
        'source_checkpoint_sha256': manifest['source_checkpoint_sha256'],
        'source_files': manifest['source_files'],
        'files': {'manifest.json': _hash(root/'manifest.json'), 'parameters.npz': files['parameters.npz']}}
    return arch, weights, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='upstream cube555_mlp native export')
    parser.add_argument('--output', type=Path, required=True, help='new portable output directory')
    args = parser.parse_args(argv)
    print(json.dumps(convert_native_cube555(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
