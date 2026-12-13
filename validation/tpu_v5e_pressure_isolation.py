"""Isolate large physical pressure primitives on four TPU v5e ranks.

Each case is run in a separate process so a native compiler abort does not
hide results from other cases. This is not a full beam-search validation.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_pressure import _union_scores
from tpu_beam_search.beam_round_reservation import _round_capacity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=('union', 'credit'))
    parser.add_argument('--capacity', type=int, default=8192)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    n = args.capacity
    if n < 128 or n > 16384 or n & (n - 1):
        parser.error('capacity must be a power of two in [128, 16384]')
    report = {'case': args.case, 'capacity': n, 'status': 'starting',
              'script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'source_sha256': {
                  name: sha256((ROOT / 'src' / 'tpu_beam_search' / name).read_bytes()).hexdigest()
                  for name in ('beam_pressure.py', 'beam_round_reservation.py')
              }}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(args.output.name + '.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(args.output)
    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError(f'expected four v5e devices: {devices}')
        report.update(jax=jax.__version__, devices=[str(d) for d in devices])
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)
        control = np.zeros((4, 8, 128), dtype=np.uint32)
        if args.case == 'union':
            a = np.zeros((4, 8, n), dtype=np.uint32)
            b = np.zeros_like(a)
            left = np.arange(n, dtype=np.uint32)
            right = left + n // 2
            a[:, 0, :] = left
            b[:, 0, :] = right
            for rank in range(4):
                a[rank, 3, :] = b[rank, 3, :] = np.uint32(0x80000000 + rank)
            left_scores = np.where(left % 11 == 0, np.uint32(0x80000000) + left, left % 251)
            right_scores = np.where(right % 7 == 0, np.uint32(0x80000000) + right,
                                    (right * 7 + 11) % 251)
            a[:, 6, :] = left_scores
            b[:, 6, :] = right_scores
            control[:, :2, 0] = n
            def local(x, y, c):
                return (_union_scores(x[0], y[0], c[0], bank=0, interpret=False)[None],
                        _union_scores(y[0], x[0], c[0], bank=1, interpret=False)[None])
            inputs = (a, b, control)
            expected_a = left_scores.copy()
            expected_a[n // 2:] = np.minimum(expected_a[n // 2:], right_scores[:n // 2])
            expected_b = right_scores.copy()
            expected_b[:n // 2] = np.uint32(0xffffffff)
            expected = (np.tile(expected_a, (4, 1, 1)), np.tile(expected_b, (4, 1, 1)))
            report['case_details'] = 'full banks, half-overlap, unsigned scores across bit 31'
            out_specs = (part, part)
        else:
            required = 384
            control[:, :2, 0] = n
            control[1, 0, 0] = n - required
            control[2, 2, 0] = 1
            control[3, 0, 0] = n - required
            control[3, 4, 0] = 1
            counts = np.full((4, 1), 128, dtype=np.uint32)
            def local(c, count):
                return _round_capacity((c[0],), count[0], capacity=n, batch=128,
                                       required=required, interpret=False)[None]
            inputs = (control, counts)
            expected = np.zeros((4, 3, 128), dtype=np.uint32)
            expected[:, :, 0] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
            out_specs = part
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * len(inputs),
                                       out_specs=out_specs, check_vma=False))
        placed = jax.device_put(inputs, sharding)
        report['status'] = 'compiling'
        save()
        start = time.perf_counter()
        executable = mapped.lower(*placed).compile()
        report['compile_seconds'] = time.perf_counter() - start
        report['status'] = 'executing'
        save()
        start = time.perf_counter()
        actual = jax.device_get(executable(*placed))
        report['execute_seconds'] = time.perf_counter() - start
        jax.tree.map(np.testing.assert_array_equal, actual, expected)
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
