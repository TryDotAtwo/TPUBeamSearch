"""Compare large native CUDA and JAX CPU Megaminx scoring artifacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import ml_dtypes
import numpy as np

from compare_native_megaminx_scores import metrics


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--baseline-report', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    args = parser.parse_args()
    weight_report = json.loads((args.weights / 'input-manifest.json').read_text(encoding='utf-8'))
    parent_report = json.loads((args.results / 'parents.json').read_text(encoding='utf-8'))
    jax_report = json.loads((args.results / 'jax-cpu-bf16.json').read_text(encoding='utf-8'))
    baseline = json.loads(args.baseline_report.read_text(encoding='utf-8'))
    if (weight_report['source_bundle_sha256'] != parent_report['source_bundle_sha256']
            or parent_report['parents_bin_sha256'] != digest(args.results / 'parents.bin')
            or parent_report['parents_npz_sha256'] != digest(args.results / 'parents.npz')
            or parent_report['parents_bin_sha256'] != jax_report['parents_bin_sha256']
            or weight_report['source_bundle_sha256'] != jax_report['weights_bundle_sha256']
            or jax_report['scores_sha256'] != digest(args.results / 'jax-cpu-bf16.npy')
            or baseline['native_probe_sha256'] != digest(args.probe)
            or baseline['input_manifest_sha256'] != digest(args.weights / 'input-manifest.json')):
        raise ValueError('input or baseline digest mismatch')
    for name, entry in weight_report['files'].items():
        p = args.weights / name
        if p.stat().st_size != entry['bytes'] or digest(p) != entry['sha256']:
            raise ValueError('weight input changed: ' + name)
    n = parent_report['parents']
    jax_scores = np.load(args.results / 'jax-cpu-bf16.npy')
    if jax_scores.shape != (n, 24) or not np.isfinite(jax_scores).all():
        raise ValueError('invalid JAX scores')
    arrays = {'jax_bf16_scores': jax_scores,
              'jax_bf16_keys': np.rint(np.clip(jax_scores, 0, 300) * 1024).astype(np.uint32)}
    raw_files = {}
    for kind, dtype in [('fp16', np.float16), ('bf16', ml_dtypes.bfloat16)]:
        keys_path, raw_path = (args.results / (kind + suffix) for suffix in ('.keys.bin', '.raw.bin'))
        keys = np.fromfile(keys_path, dtype='<u4')
        raw = np.fromfile(raw_path, dtype='<u2').view(dtype)
        bias = np.fromfile(args.weights / ('output_bias.' + kind), dtype='<u2').view(dtype)
        if keys.size != n * 24 or raw.size != n * 24 or bias.size != 24:
            raise ValueError('invalid CUDA output size')
        scores = raw.astype(np.float32).reshape(n, 24) + bias.astype(np.float32)
        if not np.isfinite(scores).all():
            raise ValueError('non-finite CUDA scores')
        derived = np.rint(np.clip(scores, 0, 300) * 1024).astype(np.uint32)
        if not np.array_equal(keys.reshape(n, 24), derived):
            raise ValueError('CUDA key mismatch')
        arrays['cuda_' + kind + '_scores'] = scores
        arrays['cuda_' + kind + '_keys'] = keys.reshape(n, 24)
        raw_files[kind] = {'keys_sha256': digest(keys_path), 'raw_sha256': digest(raw_path)}
    pairs = [('cuda_fp16_vs_jax_bf16', 'cuda_fp16', 'jax_bf16'),
             ('cuda_bf16_vs_jax_bf16', 'cuda_bf16', 'jax_bf16'),
             ('cuda_fp16_vs_cuda_bf16', 'cuda_fp16', 'cuda_bf16')]
    comparisons = {name: metrics(arrays[a + '_scores'], arrays[b + '_scores'],
                                 arrays[a + '_keys'], arrays[b + '_keys'], (80, 1024, 4096, 16384))
                   for name, a, b in pairs}
    output_arrays, output_report = args.results / 'scores.npz', args.results / 'report.json'
    if output_arrays.exists() or output_report.exists():
        raise FileExistsError('report already exists')
    np.savez_compressed(output_arrays, **arrays)
    report = {
        'status': 'measured', 'scope': 'native CUDA inference vs JAX CPU reference; no physical TPU execution',
        'limitations': ['BF16 is rounded from exported FP16 weights',
                        'stable-index top-k before inverse filtering, deduplication and distributed routing',
                        'no end-to-end solution quality or physical TPU result'],
        'parents': n, 'candidates': n * 24,
        'parent_report_sha256': digest(args.results / 'parents.json'),
        'jax_report_sha256': digest(args.results / 'jax-cpu-bf16.json'),
        'weight_manifest_sha256': digest(args.weights / 'input-manifest.json'),
        'baseline_cuda_report_sha256': digest(args.baseline_report),
        'native_probe_sha256': digest(args.probe), 'raw_result_files': raw_files,
        'score_arrays_sha256': digest(output_arrays), 'validator_sha256': digest(Path(__file__)),
        'comparisons': comparisons,
    }
    output_report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
