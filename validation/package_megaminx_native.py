"""Package an already exported local Megaminx model and graph with SHA-256s."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.weights / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest['state_len'], manifest['num_classes'], manifest['output_dim'],
            manifest['dtype'], manifest['batchnorm']) != (120, 120, 24, 'fp16',
                                                           'folded into preceding linear weights'):
        raise ValueError('unexpected Megaminx model contract')
    names = ['input_weight_hxk.fp16', 'input_bias.fp16', 'hidden_weight_hxk.fp16',
             'hidden_bias.fp16', 'output_weight_hxk.fp16', 'output_bias.fp16']
    for block in range(manifest['nrd']):
        for layer in ('fc1', 'fc2'):
            names.extend((f'residual{block}_{layer}_weight_hxk.fp16',
                          f'residual{block}_{layer}_bias.fp16'))
    entries = [(args.weights / name, f'weights/{name}') for name in names + ['manifest.json']]
    entries.append((args.graph, 'puzzle_info.json'))
    report = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, 'w:gz', compresslevel=1) as archive:
        for path, name in entries:
            h = sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b''):
                    h.update(chunk)
            report[name] = {'sha256': h.hexdigest(), 'bytes': path.stat().st_size}
            archive.add(path, arcname=name, recursive=False)
    report['bundle_sha256'] = sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix('.manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'bundle': str(args.output), 'sha256': report['bundle_sha256'],
                      'bytes': args.output.stat().st_size}))


if __name__ == '__main__':
    main()
