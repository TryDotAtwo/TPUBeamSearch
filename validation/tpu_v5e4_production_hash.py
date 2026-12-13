"""Execute the production 128-byte Stream2 hash on four physical v5e ranks.

This is a bounded kernel acceptance test, not an end-to-end search or a
performance benchmark. It includes a true goal, false goals and an empty rank.
"""
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_stream2 import pallas_hash_goal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {'status': 'initializing', 'events': []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(args.output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError(f'expected four distinct v5e devices: {devices}')
        rng = np.random.default_rng(20261114)
        parents = rng.integers(0, 5, size=(4, 16, 128), dtype=np.uint8)
        generators = np.broadcast_to(np.arange(128, dtype=np.int32), (4, 2, 128)).copy()
        generators[:, 1, :4] = [2, 3, 1, 0]
        central = parents[:, 0, :].copy()
        table = rng.integers(0, 2**32, size=(4, 4, 640), dtype=np.uint32)
        counts = np.array([[16], [7], [0], [16]], dtype=np.uint32)
        values = (parents, generators, central, table, counts)
        digest = sha256()
        for value in values:
            digest.update(str(value.shape).encode())
            digest.update(value.dtype.str.encode())
            digest.update(value.tobytes())
        report.update(runtime={'backend': 'tpu', 'jax': jax.__version__,
                               'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                               'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
                      input_sha256=digest.hexdigest(),
                      source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                     for p in (ROOT / 'src/tpu_beam_search/beam_stream2.py',
                                               Path(__file__).resolve())})
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)

        def local(*operands):
            result = pallas_hash_goal(*(value[0] for value in operands), interpret=False)
            return tuple(value[None] for value in result)

        f = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 5,
                                  out_specs=(part,) * 3, check_vma=False))
        report['status'] = 'compiling'
        save()
        start = time.perf_counter()
        executable = f.lower(*jax.device_put(values, sharding)).compile()
        report['compile_seconds'] = time.perf_counter() - start
        report['status'] = 'running'
        save()
        start = time.perf_counter()
        hashes, goals, valid = map(np.asarray, jax.device_get(executable(*jax.device_put(values, sharding))))
        report['execution_seconds'] = time.perf_counter() - start
        expected_hash = np.zeros((4, 4, 128), np.uint32)
        expected_goal = np.zeros((4, 1, 128), np.uint32)
        expected_valid = np.zeros((4, 1, 128), np.uint32)
        for rank in range(4):
            for parent in range(int(counts[rank, 0])):
                for move in range(2):
                    index = parent * 2 + move
                    child = parents[rank, parent, generators[rank, move]]
                    addresses = np.arange(128) * 5 + child.astype(np.int64)
                    expected_hash[rank, :, index] = np.bitwise_xor.reduce(table[rank][:, addresses], axis=1)
                    expected_goal[rank, 0, index] = np.array_equal(child, central[rank])
                    expected_valid[rank, 0, index] = 1
        np.testing.assert_array_equal(hashes, expected_hash)
        np.testing.assert_array_equal(goals, expected_goal)
        np.testing.assert_array_equal(valid, expected_valid)
        assert expected_goal[:, 0, 0].tolist() == [1, 1, 0, 1]
        report['events'].append({'case': 'production_hash_and_goal',
                                 'valid_per_rank': expected_valid.sum(axis=(1, 2)).tolist(),
                                 'true_goals_per_rank': expected_goal.sum(axis=(1, 2)).tolist(),
                                 'comparison': 'all four hash words, goal and validity incl. padding'})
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
