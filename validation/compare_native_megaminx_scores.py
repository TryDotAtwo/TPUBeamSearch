"""Compare real pinned CUDA Stream1 scores to the saved CPU diagnostics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import ml_dtypes
import numpy as np


COMMIT = 'c6d2d92b1f6c60ef75f0103e28271495be4c4c0c'
SOURCE_FILES = ('cuda/stream1.cu', 'cuda/stream1.hpp', 'src/config.hpp', 'src/types.hpp',
                'cuda/cuda_check.hpp', 'cuda/nvtx_ranges.hpp')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def verify_sources(repo):
    subprocess.run(['git', '-C', str(repo), 'diff', '--exit-code', COMMIT, '--', *SOURCE_FILES], check=True)
    result = {}
    for name in SOURCE_FILES:
        blob = command('git', '-C', str(repo), 'rev-parse', COMMIT + ':' + name)
        actual = command('git', '-C', str(repo), 'hash-object', '--', name)
        if blob != actual:
            raise ValueError('reference blob mismatch: ' + name)
        result[name] = {'git_blob': blob, 'worktree_sha256': digest(repo / name)}
    return result


def metrics(a, b, keys_a, keys_b, widths):
    if not (a.shape == b.shape == keys_a.shape == keys_b.shape):
        raise ValueError('shapes differ')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('non-finite scores')
    flat_a, flat_b = keys_a.ravel(), keys_b.ravel()
    idx = np.arange(len(flat_a))
    order_a, order_b = np.lexsort((idx, flat_a)), np.lexsort((idx, flat_b))
    topk = []
    for k in widths:
        if not 1 <= k <= len(idx):
            raise ValueError('invalid top-k width')
        cutoff_a, cutoff_b = int(flat_a[order_a[k - 1]]), int(flat_b[order_b[k - 1]])
        topk.append({'k': k, 'stable_index_overlap': int(np.intersect1d(order_a[:k], order_b[:k]).size),
                     'a_cutoff_key': cutoff_a, 'b_cutoff_key': cutoff_b,
                     'a_equal_cutoff': int(np.count_nonzero(flat_a == cutoff_a)),
                     'b_equal_cutoff': int(np.count_nonzero(flat_b == cutoff_b))})
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {'scores': int(a.size), 'key_mismatches': int(np.count_nonzero(keys_a != keys_b)),
            'row_argmin_mismatches': int(np.count_nonzero(np.argmin(keys_a, axis=1) != np.argmin(keys_b, axis=1))),
            'max_abs_score_difference': float(delta.max()), 'mean_abs_score_difference': float(delta.mean()),
            'rmse': float(np.sqrt(np.mean(delta * delta))), 'global_top_k': topk}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--cpu-report', type=Path, required=True)
    parser.add_argument('--cpu-arrays', type=Path, required=True)
    parser.add_argument('--result-dir', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--cutlass-wheel', type=Path, required=True)
    parser.add_argument('--build-log', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.input / 'input-manifest.json').read_text(encoding='utf-8'))
    for name, entry in manifest['files'].items():
        path = args.input / name
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('input file changed: ' + name)
    cpu_report = json.loads(args.cpu_report.read_text(encoding='utf-8'))
    if (digest(args.cpu_arrays) != cpu_report['arrays_sha256']
            or digest(args.cpu_arrays) != manifest['cpu_arrays_sha256']):
        raise ValueError('CPU diagnostic mismatch')
    n = manifest['parents']
    with np.load(args.cpu_arrays) as saved:
        arrays = {name: saved[name] for name in ('fp16_scores', 'fp16_keys', 'bf16_scores', 'bf16_keys')}
    result_files = {}
    for kind, dtype in [('fp16', np.float16), ('bf16', ml_dtypes.bfloat16)]:
        key_path, raw_path = (args.result_dir / (kind + suffix) for suffix in ('.keys.bin', '.raw.bin'))
        keys = np.fromfile(key_path, dtype='<u4')
        raw = np.fromfile(raw_path, dtype='<u2').view(dtype)
        bias = np.fromfile(args.input / ('output_bias.' + kind), dtype='<u2').view(dtype)
        if keys.size != n * 24 or raw.size != n * 24 or bias.size != 24:
            raise ValueError('unexpected GPU output size')
        scores = raw.astype(np.float32).reshape(n, 24) + bias.astype(np.float32)
        if not np.isfinite(scores).all():
            raise ValueError('GPU produced non-finite outputs')
        derived_keys = np.rint(np.clip(scores, 0, 300) * 1024).astype(np.uint32)
        if not np.array_equal(keys.reshape(n, 24), derived_keys):
            raise ValueError('GPU keys differ from independently quantized output')
        arrays['cuda_' + kind + '_scores'] = scores
        arrays['cuda_' + kind + '_keys'] = keys.reshape(n, 24)
        result_files[kind] = {'keys_sha256': digest(key_path), 'raw_sha256': digest(raw_path)}
    pairs = [('cpu_fp16_vs_cuda_fp16', 'fp16', 'cuda_fp16'),
             ('cpu_bf16_vs_cuda_bf16', 'bf16', 'cuda_bf16'),
             ('cuda_fp16_vs_cuda_bf16', 'cuda_fp16', 'cuda_bf16')]
    comparisons = {name: metrics(arrays[a + '_scores'], arrays[b + '_scores'],
                                 arrays[a + '_keys'], arrays[b + '_keys'], (80, 256, 1024))
                   for name, a, b in pairs}
    output_arrays = args.result_dir / 'scores.npz'
    output_report = args.result_dir / 'report.json'
    if output_arrays.exists() or output_report.exists():
        raise ValueError('result report already exists')
    np.savez_compressed(output_arrays, **arrays)
    result = {
        'status': 'measured', 'native_reference_commit': COMMIT, 'native_reference_sources': verify_sources(args.repo),
        'scope': 'actual CUDA Stream1 inference on RTX 3070 Laptop GPU; not TPU execution or beam-search acceptance',
        'limitations': ['BF16 weights rounded from exported FP16; not independently exported from the original checkpoint',
                        'candidate identities compared before inverse filtering, deduplication and distributed routing',
                        'top-k cutoff ties use stable flattened candidate index only for this diagnostic',
                        'does not measure solved instances, solution paths or TPU execution'],
        'parents': n, 'candidates': n * 24,
        'input_manifest_sha256': digest(args.input / 'input-manifest.json'),
        'cpu_arrays_sha256': digest(args.cpu_arrays), 'native_probe_sha256': digest(args.probe),
        'native_probe_source_sha256': digest(Path('validation/native_megaminx_score_probe.cu')),
        'native_probe_build_script_sha256': digest(Path('validation/build_native_megaminx_score_probe.cmd')),
        'build_log_sha256': digest(args.build_log), 'cutlass_wheel_sha256': digest(args.cutlass_wheel),
        'score_arrays_sha256': digest(output_arrays), 'raw_result_files': result_files,
        'device_query': command('nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'),
        'comparisons': comparisons,
    }
    output_report.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
