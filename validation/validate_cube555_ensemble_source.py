"""Compare a synthetic exported Cube555 ensemble on CPU with source TorchScript.

This checks score and ranking drift, not a trained model, legal cube states,
physical TPU execution, or an end-to-end search.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.cube555_artifacts import convert_native_cube555, load_portable_cube555
from tpu_beam_search.cube555_ensemble import Cube555EnsembleWeights, cube555_ensemble_logits
from tpu_beam_search.cube555_transformer_artifacts import (
    convert_native_cube555_transformer, load_portable_cube555_transformer)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(left, right):
    a, b = np.asarray(left, np.float32), np.asarray(right, np.float32)
    if a.shape != b.shape or a.size <= 128 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('scores must be finite, identically shaped, and larger than top-128')
    x = np.rint(np.clip(a, 0, 300) * 1024).astype(np.uint32).ravel()
    y = np.rint(np.clip(b, 0, 300) * 1024).astype(np.uint32).ravel()
    indices = np.arange(len(x))
    xa, ya = np.lexsort((indices, x))[:129], np.lexsort((indices, y))[:129]
    return {'values': int(a.size), 'max_abs_difference': float(np.max(np.abs(a-b))),
        'mean_abs_difference': float(np.mean(np.abs(a-b))),
        'equal_score_keys': int(np.count_nonzero(x == y)),
        'top128_intersection': len(set(xa[:128]) & set(ya[:128])),
        'left_key_boundary_gap': int(x[xa[128]]) - int(x[xa[127]]),
        'right_key_boundary_gap': int(y[ya[128]]) - int(y[ya[127]])}


def source_scores(path, states, dtype):
    with (path/'features.ts').open('rb') as stream:
        model = torch.jit.load(stream, map_location='cpu').to(dtype=dtype).eval()
    width = model.model.q_head.weight.shape[1]
    weight = torch.from_numpy(np.fromfile(path/'output_weight.fp16', '<f2').reshape(width, 30))
    bias = torch.from_numpy(np.fromfile(path/'output_bias.fp32', '<f4'))
    with torch.inference_mode():
        feature = model(torch.from_numpy(states[:, :150].copy())).float()
        return (feature @ weight.to(dtype=dtype).float() + bias).numpy()


def blend(values):
    # Keep the declared order and FP32 multiply/add boundaries explicit.
    result = np.zeros_like(values[0], dtype=np.float32)
    for coefficient, value in zip((.8, .2), values):
        result = np.add(result, np.multiply(np.float32(coefficient), value, dtype=np.float32), dtype=np.float32)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parents', type=int, default=256)
    args = parser.parse_args()
    if args.parents < 32 or args.parents % 32:
        raise ValueError('parents must be a multiple of 32 and at least 32')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    sources = [args.source/'export'/'cube555_transformer', args.source/'export'/'cube555_mlp']
    target_transformer, target_mlp = args.output/'transformer', args.output/'mlp'
    convert_native_cube555_transformer(sources[0], target_transformer)
    convert_native_cube555(sources[1], target_mlp)
    arch, transformer, provenance_t = load_portable_cube555_transformer(target_transformer)
    _, mlp, provenance_m = load_portable_cube555(target_mlp)
    if (provenance_t['graph_hash'] != provenance_m['graph_hash']
            or provenance_t['move_names'] != provenance_m['move_names']):
        raise ValueError('source graph mismatch')
    rng = np.random.default_rng(20261204)
    states = np.full((args.parents, 256), 255, np.uint8)
    states[:, :150] = np.stack([rng.permutation(150) for _ in range(args.parents)]).astype(np.uint8)
    torch_fp16 = blend([source_scores(path, states, torch.float16) for path in sources])
    torch_bf16 = blend([source_scores(path, states, torch.bfloat16) for path in sources])
    ensemble = Cube555EnsembleWeights((transformer, mlp), (.8, .2))
    run = jax.jit(lambda values: cube555_ensemble_logits(values, ensemble, arch))
    jax_bf16 = np.concatenate([np.asarray(run(jnp.asarray(states[i:i+32])).block_until_ready())
                               for i in range(0, len(states), 32)])
    bf16_comparison = compare(torch_bf16, jax_bf16)
    if bf16_comparison['max_abs_difference'] > .005:
        raise AssertionError('JAX vs source TorchScript BF16 exceeds absolute tolerance .005')
    report = {
        'status': 'passed', 'scope': 'synthetic CPU scores only; no physical TPU or search',
        'parents': args.parents, 'moves': 30, 'batch_size': 32,
        'inputs': 'random 150-value permutations, not established as legal reachable cube states',
        'states_sha256': sha256(states.tobytes()).hexdigest(),
        'graph_hash': provenance_t['graph_hash'], 'coefficients_fp32': list(ensemble.coefficients),
        'sources': [{'family': provenance['family'], 'checkpoint_sha256': provenance['source_checkpoint_sha256'],
                     'source_files_sha256': provenance['source_files'],
                     'portable_files_sha256': provenance['files']}
                    for provenance in (provenance_t, provenance_m)],
        'validator_sha256': digest(Path(__file__)),
        'port_sha256': {name: digest(ROOT/'src'/'tpu_beam_search'/name) for name in
                        ('cube555_transformer.py', 'cube555_mlp.py', 'cube555_ensemble.py')},
        'versions': {'torch': torch.__version__, 'jax': jax.__version__},
        'jax_bf16_vs_torch_bf16': bf16_comparison,
        'jax_bf16_vs_torch_fp16': compare(torch_fp16, jax_bf16),
        'top128_scope': 'score-only flattened parent/move order with index tie-break before search filtering',
        'jax_bf16_torch_bf16_max_abs_tolerance': .005,
    }
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
