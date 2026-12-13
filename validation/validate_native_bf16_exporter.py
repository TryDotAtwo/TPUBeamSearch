"""Exercise the pinned MultiGPU exporter and TPU loader on a synthetic model."""
import argparse
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.native_artifacts import load_native_export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exporter', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    source = args.exporter.read_bytes()
    blob = sha1(f'blob {len(source)}\0'.encode() + source).hexdigest()
    if blob != 'e6554a904914b7e27a120a34dae53f6257549bed':
        raise ValueError('exporter does not match the pinned reference commit')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261124)
    checkpoint = {}

    def layer(name, batchnorm, rows, cols):
        checkpoint[name + '.weight'] = torch.randn(rows, cols) * 0.25
        checkpoint[name + '.bias'] = torch.randn(rows) * 0.25
        checkpoint[batchnorm + '.weight'] = torch.randn(rows) * 0.3 + 1
        checkpoint[batchnorm + '.bias'] = torch.randn(rows) * 0.2
        checkpoint[batchnorm + '.running_mean'] = torch.randn(rows) * 0.2
        checkpoint[batchnorm + '.running_var'] = torch.rand(rows) + 0.3

    layer('input_layer', 'bn1', 8, 9)
    layer('hidden_layer', 'bn2', 8, 8)
    layer('residual_blocks.0.fc1', 'residual_blocks.0.bn1', 8, 8)
    layer('residual_blocks.0.fc2', 'residual_blocks.0.bn2', 8, 8)
    checkpoint['output_layer.weight'] = torch.randn(2, 8) * 0.25
    checkpoint['output_layer.bias'] = torch.randn(2) * 0.25
    checkpoint_path, export_dir = args.output_dir / 'synthetic.pth', args.output_dir / 'weights'
    torch.save(checkpoint, checkpoint_path)
    command = [sys.executable, str(args.exporter.resolve()), '--weights', str(checkpoint_path.resolve()),
               '--out', str(export_dir.resolve()), '--format', 'batchnorm-folded',
               '--dtype', 'bf16', '--num-classes', '3']
    process = subprocess.run(command, check=True, capture_output=True, text=True)
    architecture, loaded, provenance = load_native_export(export_dir)

    def folded(name, bn):
        weight, bias = checkpoint[name + '.weight'], checkpoint[name + '.bias']
        scale = checkpoint[bn + '.weight'] / torch.sqrt(checkpoint[bn + '.running_var'] + 1e-5)
        return weight * scale[:, None], (bias - checkpoint[bn + '.running_mean']) * scale + checkpoint[bn + '.bias']

    expected = [folded('input_layer', 'bn1'), folded('hidden_layer', 'bn2'),
        folded('residual_blocks.0.fc1', 'residual_blocks.0.bn1'),
        folded('residual_blocks.0.fc2', 'residual_blocks.0.bn2'),
        (checkpoint['output_layer.weight'], checkpoint['output_layer.bias'])]
    actual = [loaded.input, loaded.hidden, loaded.residuals[0].first,
              loaded.residuals[0].second, loaded.output]
    checks = []
    for index, ((weight, bias), result) in enumerate(zip(expected, actual)):
        for kind, ref, observed in (('weight', weight.t().contiguous(), result.weight),
                                    ('bias', bias.contiguous(), result.bias)):
            bits = ref.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            difference = int(np.count_nonzero(bits != observed.view(np.uint16)))
            checks.append({'layer': index, 'kind': kind, 'values': int(bits.size), 'bit_mismatches': difference})
    if any(check['bit_mismatches'] for check in checks) or provenance['source_dtype'] != 'bf16':
        raise AssertionError('exported BF16 differs from independently folded checkpoint')
    report = {
        'status': 'passed', 'scope': 'synthetic native BF16 export and CPU loader; no GPU or TPU',
        'reference_commit': 'c6d2d92b1f6c60ef75f0103e28271495be4c4c0c',
        'exporter_git_blob': blob, 'exporter_sha256': sha256(source).hexdigest(),
        'loader_sha256': sha256((ROOT / 'src/tpu_beam_search/native_artifacts.py').read_bytes()).hexdigest(),
        'validator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'checkpoint_sha256': sha256(checkpoint_path.read_bytes()).hexdigest(),
        'exporter_stdout': process.stdout.strip(), 'model_files_sha256': provenance['files'],
        'state_len': architecture.STATE_LEN, 'classes': architecture.NUM_CLASSES,
        'checks': checks,
    }
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'checks': len(checks), 'exporter_blob': blob}))


if __name__ == '__main__':
    main()
