"""Convert a pinned-style MultiGPU Cube555 Transformer feature bundle.

Torch is required only for offline extraction.  The converter validates the
serialized feature-layout buffers against layout.json, but does not establish
that arbitrary TorchScript behaves like the upstream Transformer source.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from .cube555_artifacts import _NATIVE_FILES, _hash, _json, _native_manifest, _sha
from .cube555_transformer import cube555_transformer_from_state_dict


_PORTABLE_FAMILY = 'tpu_cube555_transformer'
_BUFFERS = {'heads', 'sticker_local', 'orbit_offset', 'piece_types'}


def convert_native_cube555_transformer(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('portable output already exists')
    manifest = _native_manifest(source, family='cube555_transformer')
    layout = _json(source/'layout.json')
    width = manifest['feature_dim']
    weight_path, bias_path = source/'output_weight.fp16', source/'output_bias.fp32'
    if weight_path.stat().st_size != width*30*2 or bias_path.stat().st_size != 30*4:
        raise ValueError('Cube555 Transformer readout size mismatch')
    head = np.fromfile(weight_path, dtype='<f2').reshape(width, 30)
    bias = np.fromfile(bias_path, dtype='<f4')
    if not np.isfinite(head).all() or not np.isfinite(bias).all():
        raise ValueError('Cube555 Transformer readout must be finite')
    with np.errstate(over='ignore', invalid='ignore'):
        half = bias.astype(np.float16)
    if not np.isfinite(half).all() or not np.array_equal(half.astype(np.float32), bias):
        raise ValueError('Cube555 Transformer FP32 bias must be FP16-rounded')
    try:
        import torch
    except ImportError as error:
        raise ValueError('Torch is required for offline Cube555 conversion') from error
    with (source/'features.ts').open('rb') as stream:
        script = torch.jit.load(stream, map_location='cpu')
    model = getattr(script, 'model', None)
    if getattr(script, 'original_name', None) != 'Features' or getattr(model, 'original_name', None) != 'PieceTransformerQ555':
        raise ValueError('expected MultiGPU Cube555 PieceTransformerQ555 Features script')
    block_names = list(model.blocks._modules.keys())
    if not block_names or block_names != [str(i) for i in range(len(block_names))]:
        raise ValueError('Cube555 Transformer requires contiguous nonempty blocks')
    block_heads = [getattr(model.blocks, name).attn.heads for name in block_names]
    block_widths = [getattr(model.blocks, name).attn.width for name in block_names]
    if len(set(block_heads)) != 1 or any(value != width for value in block_widths):
        raise ValueError('Cube555 Transformer inconsistent attention geometry')
    heads = block_heads[0]
    if type(heads) is not int or heads <= 0 or width % heads:
        raise ValueError('Cube555 Transformer invalid attention head count')
    facelets = np.asarray(layout['head_facelet'], np.int64)
    expected_buffers = {'heads': facelets, 'sticker_local': np.asarray(layout['sticker_local'], np.int64),
        'orbit_offset': np.asarray(layout['sticker_orbit'], np.int64)[facelets] * layout['sticker_vocab'],
        'piece_types': np.asarray(layout['piece_types'], np.int64)}
    state, seen_buffers = {}, set()
    for name, value in script.state_dict().items():
        if not name.startswith('model.'):
            raise ValueError('unsupported Cube555 Transformer script parameter')
        key = name.removeprefix('model.')
        if key in _BUFFERS:
            if value.dtype != torch.int64 or not np.array_equal(value.detach().cpu().numpy(), expected_buffers[key]):
                raise ValueError('Cube555 Transformer serialized layout buffer mismatch: '+key)
            seen_buffers.add(key)
            continue
        if value.dtype != torch.float16:
            raise ValueError('unsupported Cube555 Transformer script dtype')
        if not key.startswith('v_head.'):
            state[key] = value.detach().cpu().numpy().copy()
    if seen_buffers != _BUFFERS:
        raise ValueError('Cube555 Transformer serialized layout buffers missing')
    state['q_head.weight'], state['q_head.bias'] = head.T.copy(), bias.copy()
    arch, weights = cube555_transformer_from_state_dict(state, layout, heads=heads)
    if arch.HIDDEN1 != width or len(weights.blocks) != len(block_names):
        raise ValueError('Cube555 Transformer source geometry mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cube555-transformer-', dir=output.parent) as tmp:
        tmp = Path(tmp)
        with (tmp/'parameters.npz').open('wb') as stream:
            np.savez(stream, **state)
        (tmp/'layout.json').write_bytes((source/'layout.json').read_bytes())
        portable = {'schema_version': 1, 'family': _PORTABLE_FAMILY, 'source_family': 'cube555_transformer',
            'source_dtype': 'fp16', 'graph_hash': manifest['graph_hash'], 'move_names': manifest['move_names'],
            'feature_dim': width, 'heads': heads, 'block_count': len(weights.blocks),
            'source_checkpoint_sha256': manifest['checkpoint_sha256'],
            'source_files': {'manifest.json': _hash(source/'manifest.json'), **manifest['files']},
            'files': {name: _hash(tmp/name) for name in ('parameters.npz', 'layout.json')}}
        (tmp/'manifest.json').write_text(json.dumps(portable, indent=2)+'\n', encoding='utf-8')
        tmp.rename(output)
    return portable


def load_portable_cube555_transformer(folder):
    """Load an offline-converted Transformer without importing Torch."""
    root = Path(folder).resolve()
    manifest = _json(root/'manifest.json')
    names, files = manifest.get('move_names'), manifest.get('files')
    if (type(manifest.get('schema_version')) is not int or manifest['schema_version'] != 1
            or manifest.get('family') != _PORTABLE_FAMILY or manifest.get('source_family') != 'cube555_transformer'
            or manifest.get('source_dtype') != 'fp16' or not _sha(manifest.get('graph_hash'))
            or not _sha(manifest.get('source_checkpoint_sha256'))
            or not isinstance(names, list) or len(names) != 30
            or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != 30
            or not isinstance(files, dict) or set(files) != {'parameters.npz', 'layout.json'}
            or any(not _sha(value) for value in files.values())
            or not isinstance(manifest.get('source_files'), dict)
            or set(manifest['source_files']) != (_NATIVE_FILES | {'manifest.json'})
            or any(not _sha(value) for value in manifest['source_files'].values())):
        raise ValueError('invalid portable Cube555 Transformer manifest')
    for name, expected in files.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or _hash(path) != expected:
            raise ValueError('portable Cube555 Transformer checksum mismatch: '+name)
    layout = _json(root/'layout.json')
    if layout.get('_move_names') != names:
        raise ValueError('portable Cube555 Transformer layout move names mismatch')
    with np.load(root/'parameters.npz', allow_pickle=False) as data:
        if len(data.files) != len(set(data.files)):
            raise ValueError('duplicate Cube555 Transformer parameters')
        state = {name: data[name] for name in data.files}
    if ('q_head.bias' not in state or state['q_head.bias'].dtype != np.dtype('<f4')
            or any(value.dtype != np.dtype('<f2') for name, value in state.items() if name != 'q_head.bias')):
        raise ValueError('portable Cube555 Transformer parameter dtype mismatch')
    bias = state['q_head.bias']
    with np.errstate(over='ignore', invalid='ignore'):
        half = bias.astype(np.float16)
    if not np.isfinite(half).all() or not np.array_equal(half.astype(np.float32), bias):
        raise ValueError('portable Cube555 Transformer bias must be FP16-rounded')
    arch, weights = cube555_transformer_from_state_dict(state, layout, heads=manifest.get('heads'))
    if (type(manifest.get('feature_dim')) is not int or manifest['feature_dim'] != arch.HIDDEN1
            or type(manifest.get('block_count')) is not int or manifest['block_count'] != len(weights.blocks)):
        raise ValueError('portable Cube555 Transformer geometry mismatch')
    provenance = {'source_dtype': 'fp16', 'target_dtype': 'bfloat16',
        'normalization': 'layernorm_cube555_transformer', 'family': 'cube555_transformer',
        'graph_hash': manifest['graph_hash'], 'move_names': names,
        'source_checkpoint_sha256': manifest['source_checkpoint_sha256'],
        'source_files': manifest['source_files'],
        'files': {'manifest.json': _hash(root/'manifest.json'), **files}}
    return arch, weights, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(convert_native_cube555_transformer(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
