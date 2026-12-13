"""Four-device Megaminx-width Zobrist lookup against a host byte oracle."""
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_stream2 import pallas_hash_goal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    report = {'status': 'initializing'}

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(out)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if len(devices) != 4 or len({d.id for d in devices}) != 4:
            raise RuntimeError('expected four distinct TPU devices')
        rng = np.random.default_rng(261115)
        parents = rng.integers(0, 120, (4, 4, 128), dtype=np.uint8)
        parents[:, :, 120:] = 0
        generators = np.broadcast_to(np.arange(128, dtype=np.int32), (4, 2, 128)).copy()
        generators[:, 1, :4] = [3, 0, 1, 2]
        central = parents[:, 0, :].copy()
        table = rng.integers(0, 2**32, (4, 4, 128 * 120), dtype=np.uint32)
        table[:, :, 120 * 120:] = 0
        counts = np.asarray([[4], [3], [0], [2]], np.uint32)
        values = parents, generators, central, table, counts
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        spec = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, spec)

        def local(*args):
            return tuple(x[None] for x in pallas_hash_goal(*(v[0] for v in args)))

        call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(spec,) * 5,
                                     out_specs=(spec,) * 3, check_vma=False))
        report['status'] = 'compiling'
        save()
        begin = time.perf_counter()
        executable = call.lower(*jax.device_put(values, sharding)).compile()
        report['compile_seconds'] = time.perf_counter() - begin
        report['status'] = 'running'
        save()
        hashes, goals, valid = map(np.asarray, jax.device_get(executable(*jax.device_put(values, sharding))))
        expect_hash = np.zeros((4, 4, 128), np.uint32)
        expect_goal = np.zeros((4, 1, 128), np.uint32)
        expect_valid = np.zeros((4, 1, 128), np.uint32)
        for rank in range(4):
            for parent in range(int(counts[rank, 0])):
                for move in range(2):
                    index = parent * 2 + move
                    child = parents[rank, parent, generators[rank, move]]
                    addresses = np.arange(128) * 120 + child.astype(np.int64)
                    expect_hash[rank, :, index] = np.bitwise_xor.reduce(table[rank][:, addresses], axis=1)
                    expect_goal[rank, 0, index] = np.array_equal(child, central[rank])
                    expect_valid[rank, 0, index] = 1
        np.testing.assert_array_equal(hashes, expect_hash)
        np.testing.assert_array_equal(goals, expect_goal)
        np.testing.assert_array_equal(valid, expect_valid)
        report.update(status='passed', classes=120, counts=counts[:, 0].tolist(),
            runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
            source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__).resolve(), ROOT / 'src/tpu_beam_search/beam_stream2.py')})
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
