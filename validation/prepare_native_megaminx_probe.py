"""Prepare digest-checked native CUDA inference inputs for the Megaminx model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import ml_dtypes
import numpy as np

from cpu_native_precision_drift import read_bundle


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-manifest', type=Path, required=True)
    parser.add_argument('--cpu-report', type=Path, required=True)
    parser.add_argument('--cpu-arrays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.cpu_report.read_text(encoding='utf-8'))
    if (digest(args.bundle) != report['input_bundle_sha256']
            or digest(args.bundle_manifest) != report['input_manifest_sha256']
            or digest(args.cpu_arrays) != report['arrays_sha256']):
        raise ValueError('CPU diagnostic input digests do not match')
    model, central, generators, weights = read_bundle(args.bundle, args.bundle_manifest)
    expected = (120, 120, 2048, 1024, 3, 24)
    if tuple(model[k] for k in ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim')) != expected:
        raise ValueError('unexpected model')
    with np.load(args.cpu_arrays) as data:
        states, paths, lengths = data['states'], data['scramble_moves'], data['scramble_lengths']
        if states.shape != (report['reachable_unique_parents'], 120) or states.dtype != np.uint8:
            raise ValueError('unexpected states')
        if len({row.tobytes() for row in states}) != len(states):
            raise ValueError('parents are not unique')
        for state, path, length in zip(states, paths, lengths, strict=True):
            if not 0 <= length <= len(path) or np.any(path[:length] < 0) or np.any(path[:length] >= 24):
                raise ValueError('invalid path')
            if np.any(path[length:] != -1):
                raise ValueError('invalid path padding')
            replay = central.copy()
            for move in path[:length]:
                replay = replay[generators[int(move)]]
            if not np.array_equal(state, replay):
                raise ValueError('parent does not replay')
        parents = np.pad(states, ((0, 0), (0, 8)))

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    def save(name, array):
        path = args.output / name
        path.write_bytes(array.tobytes(order='C'))
        manifest[name] = {'sha256': digest(path), 'bytes': path.stat().st_size}

    save('parents.bin', parents)
    inp, hidden, blocks, output = weights
    named = [('input', inp), ('hidden', hidden), ('output', output)]
    for index, (first, second) in enumerate(blocks):
        named.extend([(f'residual{index}_fc1', first), (f'residual{index}_fc2', second)])
    for name, (weight, bias) in named:
        for part, value in [('weight_hxk', weight), ('bias', bias)]:
            save(f'{name}_{part}.fp16', np.asarray(value, dtype='<f2'))
            # Matches the CPU diagnostic: BF16 is rounded from the already-exported FP16 weights.
            save(f'{name}_{part}.bf16', np.asarray(value, dtype=ml_dtypes.bfloat16))
    result = {
        'source_bundle_sha256': digest(args.bundle),
        'source_bundle_manifest_sha256': digest(args.bundle_manifest),
        'cpu_arrays_sha256': digest(args.cpu_arrays),
        'preparation_sha256': digest(Path(__file__)),
        'parents': len(parents), 'model': model,
        'bf16_weight_origin': 'round-to-nearest-even from exported fp16',
        'files': manifest,
    }
    (args.output / 'input-manifest.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'parents': len(parents), 'files': len(manifest),
                      'input_manifest_sha256': digest(args.output / 'input-manifest.json')}, indent=2))


if __name__ == '__main__':
    main()
