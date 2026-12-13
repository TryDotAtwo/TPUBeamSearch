"""Check the large planned TPU LN fixture with JAX CPU and NumPy scores."""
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
sys.path.insert(0, str(ROOT / 'validation'))
from tpu_v5e4_native_layernorm import fixture, oracle_keys
from tpu_beam_search.beam_model_depth import prepare_model_score_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--head', choices=('per_move', 'scalar'), default='per_move')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh receipt')
    arch, parents, counts, generators, _, weights, children = fixture(head=args.head)
    oracle = oracle_keys(parents[:, :1024], weights, arch, generators=generators).ravel()
    inputs = parents[:, :1024].reshape(-1, 128)
    run = jax.jit(lambda data, model: prepare_model_score_batches(
        data, model, arch, parent_batch=16, backend='reference', generators=jnp.asarray(generators)))
    values = np.asarray(run(jnp.asarray(inputs), weights).block_until_ready())
    actual = values[:, 0, :32].reshape(-1)
    difference = np.abs(actual.astype(np.int64) - oracle.astype(np.int64))
    ids = np.arange(len(actual))
    top_actual = set(np.lexsort((ids, actual))[:128])
    top_oracle = set(np.lexsort((ids, oracle))[:128])
    maximum, overlap = int(difference.max()), len(top_actual & top_oracle)
    if maximum > 128 or overlap < 96:
        raise AssertionError('CPU fixture exceeds the proposed synthetic acceptance thresholds')
    report = {'status': 'passed', 'scope': 'large synthetic fixture, JAX CPU vs NumPy; no TPU',
        'head': args.head,
        'live_per_rank': counts.tolist(), 'candidate_slots': len(children),
        'score_values': len(actual), 'exact_score_keys': int((actual == oracle).sum()),
        'max_abs_key_difference': maximum, 'top128_intersection': overlap,
        'oracle_keys_sha256': sha256(oracle.tobytes()).hexdigest(),
        'fixture_sha256': sha256((ROOT / 'validation/tpu_v5e4_native_layernorm.py').read_bytes()).hexdigest(),
        'port_sha256': sha256((ROOT / 'src/tpu_beam_search/stream1_native_layernorm.py').read_bytes()).hexdigest(),
        'validator_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
