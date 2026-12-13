"""Check the BF16 CPU drift simulation against the JAX CPU reference scorer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.stream1_architecture import (
    DenseWeights, ResidualWeights, Stream1Architecture, Stream1Weights,
)
from tpu_beam_search.stream1_cutlass_bf16 import stream1_cutlass_bf16_logits
from validation.cpu_native_precision_drift import read_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-manifest', type=Path, required=True)
    parser.add_argument('--arrays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scores-out', type=Path)
    parser.add_argument('--samples', type=int, default=16)
    args = parser.parse_args()
    model, _, _, weights = read_bundle(args.bundle, args.bundle_manifest)
    with np.load(args.arrays) as data:
        if not 1 <= args.samples <= data['states'].shape[0]:
            raise ValueError('invalid sample count')
        states = np.pad(data['states'][:args.samples], ((0, 0), (0, 128 - model['state_len'])))
        expected = data['bf16_scores'][:args.samples].copy()
    n, classes, h1, h2, blocks, moves = (model[k] for k in
        ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim'))
    architecture = Stream1Architecture(STATE_LEN=n, STATE_STORAGE_LEN=128, NUM_CLASSES=classes,
        HIDDEN1=h1, HIDDEN2=h2, RESIDUAL_COUNT=blocks, MOVE_COUNT=moves)
    dense = lambda layer: DenseWeights(*(jnp.asarray(x, jnp.bfloat16) for x in layer))
    inp, hidden, residuals, output = weights
    model_weights = Stream1Weights(dense(inp), dense(hidden),
        tuple(ResidualWeights(dense(first), dense(second)) for first, second in residuals), dense(output))
    with jax.default_device(jax.devices('cpu')[0]):
        scores = np.asarray(stream1_cutlass_bf16_logits(jnp.asarray(states), model_weights,
                                                       architecture, backend='reference'))
    delta = np.abs(scores.astype(np.float64) - expected.astype(np.float64))
    result = {
        'status': 'measured', 'scope': 'JAX CPU reference versus NumPy BF16 simulation; no TPU or GPU',
        'sampled_parents': args.samples, 'scores': int(scores.size),
        'exact_score_mismatches': int(np.count_nonzero(scores != expected)),
        'max_abs_difference': float(delta.max()), 'mean_abs_difference': float(delta.mean()),
        'key_mismatches': int(np.count_nonzero(
            np.rint(np.clip(scores, 0, 300) * 1024) != np.rint(np.clip(expected, 0, 300) * 1024))),
        'arrays_sha256': sha256(args.arrays.read_bytes()).hexdigest(),
        'validator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'jax_version': jax.__version__, 'device': str(jax.devices('cpu')[0]),
    }
    if args.scores_out is not None:
        if args.scores_out.exists():
            raise FileExistsError('choose a new scores output')
        args.scores_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.scores_out, scores)
        result['scores_sha256'] = sha256(args.scores_out.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
