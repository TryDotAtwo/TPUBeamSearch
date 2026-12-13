"""Compare an FP16-stage JAX scorer against saved CUDA and TPU model scores.

CPU mode is a numerical preflight. TPU mode requires four physical v5e chips.
Neither mode runs beam search; source bundles and saved arrays are hash checked.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from compare_native_megaminx_scores import metrics
from cpu_native_precision_drift import read_bundle
from tpu_beam_search.stream1_architecture import (
    DenseWeights, ResidualWeights, Stream1Architecture, Stream1Weights,
)
from tpu_beam_search.stream1_fp16_bitround import stream1_fp16_precise_logits
from tpu_beam_search.stream1_reference import quantize_score


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-manifest', type=Path, required=True)
    parser.add_argument('--parents-dir', type=Path, required=True)
    parser.add_argument('--tpu-baseline-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--platform', choices=('cpu', 'tpu'), required=True)
    parser.add_argument('--count', type=int, default=4096)
    parser.add_argument('--batch', type=int, default=128)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('choose a fresh output directory')
    if (args.count < 1 or args.count > 4096 or 4096 % args.count
            or args.batch < 1 or args.count % args.batch):
        raise ValueError('count must divide 4096 and be divisible by batch')
    parent_report = json.loads((args.parents_dir / 'parents.json').read_text())
    baseline = json.loads((args.parents_dir / 'report.json').read_text())
    tpu_report = json.loads((args.tpu_baseline_dir / 'trained-megaminx-precision.json').read_text())
    if (digest(args.bundle) != parent_report['source_bundle_sha256']
            or digest(args.bundle_manifest) != parent_report['source_manifest_sha256']
            or digest(args.parents_dir / 'parents.bin') != parent_report['parents_bin_sha256']
            or digest(args.parents_dir / 'parents.npz') != parent_report['parents_npz_sha256']
            or digest(args.parents_dir / 'scores.npz') != baseline['score_arrays_sha256']
            or digest(args.tpu_baseline_dir / 'trained-megaminx-precision.npz') != tpu_report['scores_sha256']):
        raise ValueError('fixture or baseline hash mismatch')
    model, _, _, layers = read_bundle(args.bundle, args.bundle_manifest)
    n, classes, h1, h2, blocks, moves = (model[k] for k in
        ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim'))
    if (n, classes, h1, h2, blocks, moves) != (120, 120, 2048, 1024, 3, 24):
        raise ValueError('unexpected model geometry')
    arch = Stream1Architecture(STATE_LEN=n, STATE_STORAGE_LEN=128, NUM_CLASSES=classes,
        HIDDEN1=h1, HIDDEN2=h2, RESIDUAL_COUNT=blocks, MOVE_COUNT=moves)
    dense = lambda layer: DenseWeights(*(np.asarray(value, dtype=np.float32) for value in layer))
    inp, hidden, residuals, output = layers
    weights = Stream1Weights(dense(inp), dense(hidden),
        tuple(ResidualWeights(dense(first), dense(second)) for first, second in residuals), dense(output))
    all_parents = np.fromfile(args.parents_dir / 'parents.bin', np.uint8).reshape(4096, 128)
    with np.load(args.parents_dir / 'parents.npz') as original:
        if not np.array_equal(all_parents[:, :120], original['states']) or np.any(all_parents[:, 120:]):
            raise ValueError('parents do not match the saved reachable-state fixture')
        lengths = original['scramble_lengths']
    # Keep all interleaved scramble-length groups when taking a subset.
    stride = 4096 // args.count
    ordinal = np.arange(args.count)
    indices = ordinal * stride + ordinal % min(4, stride)
    parents = all_parents[indices]
    with np.load(args.parents_dir / 'scores.npz') as saved:
        cuda_fp16, cuda_fp16_keys = saved['cuda_fp16_scores'][indices], saved['cuda_fp16_keys'][indices]
        cuda_bf16, cuda_bf16_keys = saved['cuda_bf16_scores'][indices], saved['cuda_bf16_keys'][indices]
    with np.load(args.tpu_baseline_dir / 'trained-megaminx-precision.npz') as saved:
        tpu_bf16, tpu_bf16_keys = saved['logits'][indices], saved['keys'][indices]
    devices = jax.local_devices(backend=args.platform)
    if args.platform == 'tpu' and (len(devices) != 4 or any(d.device_kind != 'TPU v5 lite' for d in devices)):
        raise ValueError('expected exactly four physical TPU v5 lite devices')
    args.output_dir.mkdir(parents=True)
    start = time.perf_counter()
    if args.platform == 'cpu':
        with jax.default_device(devices[0]):
            model_weights = jax.tree.map(lambda value: jnp.asarray(value, jnp.float32), weights)
            scorer = jax.jit(lambda state, w: stream1_fp16_precise_logits(state, w, arch))
            result = []
            for first in range(0, len(parents), args.batch):
                result.append(np.asarray(scorer(jnp.asarray(parents[first:first + args.batch]), model_weights)))
            scores = np.concatenate(result)
    else:
        if args.count != 4096 or args.batch % 4:
            raise ValueError('TPU comparison requires 4096 parents and batch divisible by four')
        mesh = Mesh(np.asarray(devices), ('core',))
        part, replicated = PartitionSpec('core'), PartitionSpec()
        weight_specs = jax.tree.map(lambda _: replicated, weights)
        def local(state, w):
            return stream1_fp16_precise_logits(state[0], w, arch)[None]
        scorer = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, weight_specs),
                                        out_specs=part, check_vma=False))
        model_weights = jax.tree.map(lambda value: jax.device_put(value, NamedSharding(mesh, replicated)), weights)
        per_rank = args.batch // 4
        sharded = parents.reshape(4, 1024, 128)
        chunks = []
        for first in range(0, 1024, per_rank):
            batch = jax.device_put(sharded[:, first:first + per_rank], NamedSharding(mesh, part))
            chunks.append(np.asarray(scorer(batch, model_weights)))
        scores = np.concatenate(chunks, axis=1).reshape(4096, 24)
    elapsed = time.perf_counter() - start
    if scores.shape != (args.count, 24) or not np.isfinite(scores).all():
        raise ValueError('candidate produced invalid scores')
    keys = np.asarray(quantize_score(jnp.asarray(scores), SCORE_SCALE=1024, SCORE_MAX_Q=300))
    widths = [k for k in (80, 1024, 4096, 16384) if k <= scores.size]
    comparisons = {
        'cuda_fp16_vs_candidate': metrics(cuda_fp16, scores, cuda_fp16_keys, keys, widths),
        'cuda_fp16_vs_tpu_bf16': metrics(cuda_fp16, tpu_bf16, cuda_fp16_keys, tpu_bf16_keys, widths),
        'cuda_bf16_vs_candidate': metrics(cuda_bf16, scores, cuda_bf16_keys, keys, widths),
    }
    result_file = args.output_dir / 'scores.npz'
    np.savez_compressed(result_file, indices=indices, scores=scores, keys=keys)
    report = {
        'status': 'measured', 'platform': args.platform,
        'scope': 'FP16-stage scoring on fixed reachable parents; no beam search or quality acceptance',
        'parents': args.count, 'candidates': int(scores.size), 'batch': args.batch,
        'scramble_length_counts': {str(int(length)): int(np.count_nonzero(lengths[indices] == length))
                                   for length in np.unique(lengths[indices])},
        'seconds_including_compile': elapsed,
        'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices],
        'jax_version': jax.__version__, 'libtpu_version': version('libtpu') if args.platform == 'tpu' else None,
        'input_hashes': {
            'bundle_sha256': digest(args.bundle), 'bundle_manifest_sha256': digest(args.bundle_manifest),
            'parents_sha256': digest(args.parents_dir / 'parents.bin'),
            'cuda_baseline_sha256': digest(args.parents_dir / 'scores.npz'),
            'prior_tpu_baseline_sha256': digest(args.tpu_baseline_dir / 'trained-megaminx-precision.npz'),
        },
        'source_hashes': {
            'candidate_sha256': digest(ROOT / 'src/tpu_beam_search/stream1_fp16_bitround.py'),
            'rounding_sha256': digest(ROOT / 'src/tpu_beam_search/fp16_rounding.py'),
            'driver_sha256': digest(Path(__file__)),
        },
        'result_sha256': digest(result_file), 'comparisons': comparisons,
        'limitations': [
            'Scores compared before filtering, deduplication and routing; ties use stable candidate index.',
            'Preserved FP16 values and stage boundaries do not guarantee bitwise CUDA accumulation.',
            'No first-solution, multi-depth search, HBM peak or throughput acceptance.',
        ],
    }
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
