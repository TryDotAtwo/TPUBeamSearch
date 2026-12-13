"""Measure JAX CPU reference scores against saved native CUDA scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from compare_native_megaminx_scores import metrics


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jax-report', type=Path, required=True)
    parser.add_argument('--jax-scores', type=Path, required=True)
    parser.add_argument('--cuda-report', type=Path, required=True)
    parser.add_argument('--cuda-arrays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    jax_report = json.loads(args.jax_report.read_text(encoding='utf-8'))
    cuda_report = json.loads(args.cuda_report.read_text(encoding='utf-8'))
    if (digest(args.jax_scores) != jax_report['scores_sha256']
            or digest(args.cuda_arrays) != cuda_report['score_arrays_sha256']
            or jax_report['arrays_sha256'] != cuda_report['cpu_arrays_sha256']):
        raise ValueError('input artifact digest mismatch')
    jax_scores = np.load(args.jax_scores)
    jax_keys = np.rint(np.clip(jax_scores, 0, 300) * 1024).astype(np.uint32)
    with np.load(args.cuda_arrays) as cuda:
        output = {dtype: metrics(cuda['cuda_' + dtype + '_scores'], jax_scores,
                                 cuda['cuda_' + dtype + '_keys'], jax_keys, (80, 256, 1024))
                  for dtype in ('fp16', 'bf16')}
    result = {
        'status': 'measured',
        'scope': 'JAX CPU reference BF16 versus native CUDA Stream1; no physical TPU execution',
        'limitations': ['BF16 is rounded from exported FP16 weights',
                        'stable-index top-k before inverse filtering, deduplication and distributed routing',
                        'no end-to-end solution quality or physical TPU result'],
        'jax_scores_sha256': digest(args.jax_scores), 'jax_report_sha256': digest(args.jax_report),
        'cuda_arrays_sha256': digest(args.cuda_arrays), 'cuda_report_sha256': digest(args.cuda_report),
        'validator_sha256': digest(Path(__file__)), 'parents': jax_report['sampled_parents'],
        'native_cuda_fp16_vs_jax_cpu_bf16': output['fp16'],
        'native_cuda_bf16_vs_jax_cpu_bf16': output['bf16'],
    }
    if args.output.exists():
        raise FileExistsError('choose a new report output')
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
