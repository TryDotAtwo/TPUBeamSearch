"""Check many scalar child scores against a byte-level NumPy oracle on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_model_depth import prepare_model_score_batches
from tpu_beam_search.beam_fixed_score_depth import _scan_score_batches
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parents', type=int, default=4096)
    parser.add_argument('--inference-batch', type=int, default=None)
    parser.add_argument('--memory-analysis', action='store_true')
    args = parser.parse_args()
    if args.parents <= 0 or args.parents % 16:
        raise ValueError('parent count must be a positive multiple of 16')
    if args.inference_batch is not None and (args.inference_batch <= 0 or args.inference_batch % 16):
        raise ValueError('inference batch must be a positive multiple of 16')
    if args.memory_analysis and args.inference_batch is None:
        raise ValueError('memory comparison requires an inference batch')
    rng = np.random.default_rng(20261121)
    parents = np.zeros((args.parents, 128), np.uint8)
    parents[:, :16] = rng.integers(0, 16, (args.parents, 16), dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[1, :16] = np.arange(15, -1, -1)
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
                               HIDDEN1=1, HIDDEN2=1, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    input_weight = np.zeros((256, 1), np.float32)
    input_weight[:16, 0] = np.arange(16) / 4
    weights = Stream1Weights(DenseWeights(jnp.asarray(input_weight, jnp.bfloat16), jnp.zeros(1, jnp.bfloat16)),
        DenseWeights(jnp.ones((1, 1), jnp.bfloat16), jnp.zeros(1, jnp.bfloat16)), (),
        DenseWeights(jnp.ones((1, 1), jnp.bfloat16), jnp.zeros(1, jnp.bfloat16)))
    memory = None
    if args.inference_batch is None:
        scores = np.asarray(prepare_model_score_batches(jnp.asarray(parents), weights, arch,
            generators=jnp.asarray(generators), parent_batch=16, backend='reference'))
    else:
        def score_group(chunk, gen, model):
            return prepare_model_score_batches(chunk, model, arch, generators=gen,
                                               parent_batch=16, backend='reference')
        def store_score(result, item):
            index, score = item
            return result.at[index].set(score), None
        def run(frontier, gen, model):
            return _scan_score_batches(jnp.zeros((args.parents // 16, 1, 128), jnp.uint32),
                frontier, gen, model, parent_batch=16, inference_batch=args.inference_batch,
                score_batch_fn=score_group, run_batch=store_score)
        # This validation gathers scores for the oracle; the actual depth
        # consumes each group without accumulating a full score matrix.
        inputs = (jnp.asarray(parents), jnp.asarray(generators), weights)
        compiled = jax.jit(run).lower(*inputs).compile() if args.memory_analysis else jax.jit(run)
        scores = np.asarray(compiled(*inputs))
        if args.memory_analysis:
            def full(frontier, gen, model):
                return prepare_model_score_batches(frontier, model, arch, generators=gen,
                                                   parent_batch=16, backend='reference')
            whole = jax.jit(full).lower(*inputs).compile()
            np.testing.assert_array_equal(scores, np.asarray(whole(*inputs)))
            def stats(executable):
                value = executable.memory_analysis()
                return {name: int(getattr(value, name)) for name in (
                    'argument_size_in_bytes', 'output_size_in_bytes',
                    'alias_size_in_bytes', 'temp_size_in_bytes')}
            memory = {'scope': 'compiled CPU score-only comparison; not TPU HBM usage',
                      'full_frontier': stats(whole), 'bounded_inference': stats(compiled)}
    expected = (3072 + 256 * parents[:, generators[:, 0]].astype(np.uint32)).reshape(args.parents // 16, 32)
    mismatches = int(np.count_nonzero(scores[:, 0, :32] != expected))
    padding = int(np.count_nonzero(scores[:, 0, 32:]))
    tracked = [ROOT / 'src/tpu_beam_search' / name for name in
               ('beam_model_depth.py', 'beam_fixed_score_depth.py', 'stream1_cutlass_bf16.py', 'stream1_architecture.py',
                'stream1_inference.py', 'stream1_reference.py')] + [Path(__file__).resolve()]
    result = {'status': 'passed' if mismatches == padding == 0 else 'failed',
              'scope': 'CPU reference score evaluation, not TPU compilation or search',
              'parents': args.parents, 'candidate_scores': args.parents * 2,
              'inference_batch': args.inference_batch,
              'compiled_cpu_memory': memory,
              'mismatches': mismatches, 'nonzero_padding': padding, 'rng_seed': 20261121,
              'parents_sha256': sha256(parents.tobytes()).hexdigest(),
              'generators_sha256': sha256(generators.tobytes()).hexdigest(),
              'scores_sha256': sha256(scores.tobytes()).hexdigest(),
              'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)
    raise SystemExit(0 if result['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
