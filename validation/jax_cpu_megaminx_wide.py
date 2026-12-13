"""Evaluate the TPU port's JAX reference scorer on CPU in bounded batches."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.stream1_architecture import DenseWeights, ResidualWeights, Stream1Architecture, Stream1Weights
from tpu_beam_search.stream1_cutlass_bf16 import stream1_cutlass_bf16_logits
from cpu_native_precision_drift import read_bundle


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-manifest', type=Path, required=True)
    parser.add_argument('--parents-dir', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=128)
    args = parser.parse_args()
    parent_report = json.loads((args.parents_dir / 'parents.json').read_text(encoding='utf-8'))
    if (digest(args.bundle) != parent_report['source_bundle_sha256']
            or digest(args.bundle_manifest) != parent_report['source_manifest_sha256']
            or digest(args.parents_dir / 'parents.bin') != parent_report['parents_bin_sha256']
            or digest(args.parents_dir / 'parents.npz') != parent_report['parents_npz_sha256']):
        raise ValueError('input digest mismatch')
    if args.batch <= 0 or args.batch > 1024:
        raise ValueError('invalid batch size')
    out, report_path = args.parents_dir / 'jax-cpu-bf16.npy', args.parents_dir / 'jax-cpu-bf16.json'
    if out.exists() or report_path.exists():
        raise FileExistsError('result already exists')
    model, _, _, weights = read_bundle(args.bundle, args.bundle_manifest)
    n, classes, h1, h2, blocks, moves = (model[k] for k in
        ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim'))
    architecture = Stream1Architecture(STATE_LEN=n, STATE_STORAGE_LEN=128, NUM_CLASSES=classes,
        HIDDEN1=h1, HIDDEN2=h2, RESIDUAL_COUNT=blocks, MOVE_COUNT=moves)
    parents = np.fromfile(args.parents_dir / 'parents.bin', np.uint8).reshape(-1, 128)
    with np.load(args.parents_dir / 'parents.npz') as original:
        if not np.array_equal(parents[:, :120], original['states']) or np.any(parents[:, 120:]):
            raise ValueError('parents do not match saved logical states')
    with jax.default_device(jax.devices('cpu')[0]):
        dense = lambda layer: DenseWeights(*(jnp.asarray(x, jnp.bfloat16) for x in layer))
        inp, hidden, residuals, output = weights
        model_weights = Stream1Weights(dense(inp), dense(hidden),
            tuple(ResidualWeights(dense(first), dense(second)) for first, second in residuals), dense(output))
        scorer = jax.jit(lambda state, w: stream1_cutlass_bf16_logits(state, w, architecture, backend='reference'))
        scores = np.empty((len(parents), moves), np.float32)
        start = time.perf_counter()
        for first in range(0, len(parents), args.batch):
            batch = parents[first:first + args.batch]
            used = len(batch)
            if used != args.batch:
                batch = np.pad(batch, ((0, args.batch - used), (0, 0)))
            scores[first:first + used] = np.asarray(scorer(jnp.asarray(batch), model_weights))[:used]
        elapsed = time.perf_counter() - start
    if not np.isfinite(scores).all():
        raise ValueError('non-finite score')
    np.save(out, scores)
    result = {'status': 'measured', 'scope': 'JAX CPU reference BF16 only; no TPU execution',
              'parents': len(parents), 'scores': scores.size, 'batch': args.batch,
              'seconds_including_compile': elapsed, 'jax_version': jax.__version__,
              'cpu_device': str(jax.devices('cpu')[0]),
              'parents_bin_sha256': digest(args.parents_dir / 'parents.bin'),
              'weights_bundle_sha256': digest(args.bundle), 'scores_sha256': digest(out),
              'validator_sha256': digest(Path(__file__)),
              'port_source_sha256': digest(ROOT / 'src/tpu_beam_search/stream1_cutlass_bf16.py')}
    report_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
