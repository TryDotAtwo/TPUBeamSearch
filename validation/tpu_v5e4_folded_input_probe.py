"""Physical TPU regression for wide native folded-input kernels."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.stream1_pallas import pallas_folded_input_linear, pallas_fused_folded_hidden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'scope': 'physical folded-input kernels, not full search',
              'source_sha256': {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                                for path in (Path(__file__).resolve(),
                                             ROOT / 'src/tpu_beam_search/stream1_pallas.py')},
              'devices': [{'id': d.id, 'kind': d.device_kind} for d in jax.local_devices()], 'cases': []}

    def save():
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temp.replace(args.output)

    save()
    for length, width in ((120, 128), (150, 256)):
        for fused in (False, True):
            row = {'length': length, 'storage_width': width, 'fused': fused, 'status': 'running'}
            report['cases'].append(row)
            save()
            try:
                positions = np.arange(length)
                states = np.full((128, width), 255, np.uint8)
                states[:, :length] = (np.arange(128)[:, None] + positions) % 3
                weights = np.zeros((length * 3, 2), np.float32)
                weights[:, 0] = np.repeat((positions % 2 == 0).astype(np.float32), 3)
                weights[:, 1] = np.tile(np.arange(3) == 1, length)
                selected = positions[None, :] * 3 + states[:, :length]
                expected = weights[selected].sum(axis=1)
                common = dict(STATE_LEN=length, NUM_CLASSES=3, bm=128, interpret=False)
                values = jnp.asarray(states)
                weight = jnp.asarray(weights, dtype=jnp.bfloat16)
                bias = jnp.zeros(2, dtype=jnp.bfloat16)
                start = time.perf_counter()
                if fused:
                    actual = pallas_fused_folded_hidden(values, weight, bias,
                        jnp.eye(2, dtype=jnp.bfloat16), bias, bk_input=128, bn_input=128,
                        bk_hidden=128, bn_hidden=128, **common)
                else:
                    actual = pallas_folded_input_linear(values, weight, bias, bk=128, bn=128, **common)
                actual = np.asarray(actual, dtype=np.float32)
                np.testing.assert_array_equal(actual, expected)
                row.update(status='passed', seconds=time.perf_counter() - start,
                           checked_values=actual.size)
            except Exception:
                row.update(status='failed', traceback=traceback.format_exc())
            save()
    report['status'] = 'passed' if all(row['status'] == 'passed' for row in report['cases']) else 'failed'
    save()
    print(json.dumps(report), flush=True)
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
