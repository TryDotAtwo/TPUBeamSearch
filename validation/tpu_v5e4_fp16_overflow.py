"""Test FP16 intermediate overflow and CUDA-style ReLU on a physical v5e."""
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
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights
from tpu_beam_search.stream1_fp16_precise import stream1_fp16_precise_logits

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
devices = jax.local_devices(backend='tpu')
if len(devices) != 4 or any(device.device_kind != 'TPU v5 lite' for device in devices):
    raise ValueError('expected four local v5e chips')
arch = Stream1Architecture(STATE_LEN=2, STATE_STORAGE_LEN=128, NUM_CLASSES=1,
                           HIDDEN1=1, HIDDEN2=1, RESIDUAL_COUNT=0, MOVE_COUNT=2)
weights = Stream1Weights(
    DenseWeights(np.full((2, 1), 65504, np.float32), np.zeros(1, np.float32)),
    DenseWeights(np.zeros((1, 1), np.float32), np.zeros(1, np.float32)), (),
    DenseWeights(np.ones((1, 2), np.float32), np.array([1, 2], np.float32)))

def evaluate(states, w, scalar, zero):
    half = scalar.astype(jnp.float16).astype(jnp.float32)
    return half, half * zero, stream1_fp16_precise_logits(states, w, arch)

half, invalid, logits = jax.jit(evaluate)(jnp.zeros((1, 128), jnp.uint8),
    jax.tree.map(jnp.asarray, weights), jnp.float32(131008), jnp.float32(0))
half, invalid, logits = np.asarray(half), np.asarray(invalid), np.asarray(logits)
report = {'status': 'passed' if np.isinf(half) and np.isnan(invalid)
          and np.array_equal(logits, [[1, 2]]) else 'failed',
          'fp16_conversion_overflowed': bool(np.isinf(half)),
          'inf_times_zero_is_nan': bool(np.isnan(invalid)), 'output': logits.tolist(),
          'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices],
          'scope': 'one tiny inference overflow edge case, not large search acceptance',
          'source_sha256': sha256((ROOT / 'src/tpu_beam_search/stream1_fp16_precise.py').read_bytes()).hexdigest(),
          'driver_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2), flush=True)
if report['status'] != 'passed':
    raise SystemExit(1)
