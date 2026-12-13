"""Compare candidate FP16 rounding methods against an independent NumPy oracle."""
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
from tpu_beam_search.fp16_rounding import round_fp16_to_float32

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
devices = jax.local_devices(backend='tpu')
if len(devices) != 4 or any(d.device_kind != 'TPU v5 lite' for d in devices):
    raise ValueError('expected four local v5e chips')
rng = np.random.default_rng(20261115)
normal = rng.uniform(-65550, 65550, 50000).astype(np.float32)
small = rng.uniform(-0.000075, 0.000075, 50000).astype(np.float32)
half = np.array([0, 1, 2, 3, 511, 512, 1022, 1023, 1024, 15359, 31742], np.uint16)
lower = half.view(np.float16).astype(np.float32)
upper = (half + 1).view(np.float16).astype(np.float32)
ties = (lower + upper) / np.float32(2)
neighbors = np.concatenate([ties, np.nextafter(ties, np.float32(-np.inf)),
                            np.nextafter(ties, np.float32(np.inf)), -ties])
special = np.array([0., -0., np.inf, -np.inf, np.nan, 65504., 65519., 65520.,
                    -65520., 2**-24, 2**-25, 2**-14, 7.3226676], np.float32)
values = np.concatenate([normal, small, neighbors, special])
with np.errstate(over='ignore', invalid='ignore'):
    expected = values.astype(np.float16).astype(np.float32)

@jax.jit
def candidates(x):
    cast = x.astype(jnp.float16).astype(jnp.float32)
    reduced = jax.lax.reduce_precision(x, exponent_bits=5, mantissa_bits=10)
    return cast, reduced, round_fp16_to_float32(x)

actual = [np.asarray(x) for x in candidates(jnp.asarray(values))]
summary = {}
for name, out in zip(('cast', 'reduce_precision', 'bitround'), actual):
    nan_mismatch = np.isnan(out) != np.isnan(expected)
    bits_mismatch = (out.view(np.uint32) != expected.view(np.uint32)) & ~np.isnan(expected)
    mismatched = nan_mismatch | bits_mismatch
    indices = np.flatnonzero(mismatched)
    summary[name] = {'mismatches': int(len(indices)),
        'first_indices': indices[:10].tolist(),
        'normal_mismatches': int(mismatched[:len(normal)].sum()),
        'small_mismatches': int(mismatched[len(normal):len(normal) + len(small)].sum())}
archive = args.output.with_suffix('.npz')
np.savez_compressed(archive, inputs=values, expected=expected, cast=actual[0],
                    reduce_precision=actual[1], bitround=actual[2])
report = {'status': 'measured', 'scope': '100057 scalar rounding inputs on one v5e chip',
          'inputs': int(len(values)), 'methods': summary,
          'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices],
          'source_sha256': sha256((ROOT / 'src/tpu_beam_search/fp16_rounding.py').read_bytes()).hexdigest(),
          'driver_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
          'arrays_sha256': sha256(archive.read_bytes()).hexdigest()}
args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2), flush=True)
