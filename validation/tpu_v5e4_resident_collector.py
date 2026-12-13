"""Four-chip bounded A/B DMA comparison, including an independent host oracle."""
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
from pathlib import Path
import time
import traceback

import jax
import numpy as np

from tpu_beam_search.beam_collector import pallas_collector_scatter
from tpu_beam_search.beam_collector_resident import pallas_collector_scatter_resident

ROOT = Path(__file__).resolve().parents[1]
RANKS, SHARDS, CAPACITY, WIDTH = 4, 2, 8192, 256


def make_inputs(overflow):
    size = RANKS * SHARDS * 8 * CAPACITY
    a = np.arange(size, dtype=np.uint32).reshape(RANKS, SHARDS, 8, CAPACITY) + 11
    b = a + np.uint32(10000000)
    grouped = np.arange(RANKS * 8 * WIDTH, dtype=np.uint32).reshape(RANKS, 8, WIDTH) + 20000000
    controls = np.zeros((RANKS, SHARDS, 8, 128), np.uint32)
    counts = np.zeros((RANKS, 1, 128), np.uint32)
    counts[:, 0, :2] = [[2, 4], [0, 0], [120, 16], [200, 40]]
    controls[:, 0, 2, 0] = [127, 0, 127, 30]
    controls[:, 1, 1, 0] = [125, 0, 125, 126]
    controls[:, 1, 4, 0] = [1, 0, 1, 1]
    controls[:, 1, 6, 0] = [1, 0, 1, 1]
    if overflow:
        controls[2, 0, 0, 0] = CAPACITY
        controls[2, 0, 1, 0] = CAPACITY
        controls[2, 0, 2, 0] = 0
    offsets = np.zeros_like(counts)
    offsets[:, 0, 1] = counts[:, 0, 0]
    offsets[:, 0, 2] = counts[:, 0, 0] + counts[:, 0, 1]
    return (a, b, grouped, controls, counts, offsets)


def host_oracle(inputs):
    a, b, grouped, controls, counts, offsets = (x.copy() for x in inputs)
    fatal = np.zeros((RANKS, 1, 128), np.uint32)
    for rank in range(RANKS):
        plans = []
        failed = False
        for shard in range(SHARDS):
            c = controls[rank, shard, :, 0]
            amount = int(counts[rank, 0, shard])
            ua, ub = int(c[0]) + int(c[2]), int(c[1]) + int(c[3])
            fits_a = int(c[4]) == 0 and ua <= CAPACITY and amount <= CAPACITY - ua
            fits_b = int(c[5]) == 0 and ub <= CAPACITY and amount <= CAPACITY - ub
            failed |= bool(c[7]) or bool(amount and not fits_a and not fits_b)
            choose_a = fits_a and (int(c[6]) == 0 or not fits_b)
            plans.append((0 if choose_a else 1, ua if choose_a else ub, amount))
        fatal[rank, 0, 0] = int(failed)
        if not failed:
            for shard, (sibling, dest, amount) in enumerate(plans):
                if amount:
                    start = int(offsets[rank, 0, shard])
                    (a if sibling == 0 else b)[rank, shard, :, dest:dest + amount] = \
                        grouped[rank, :, start:start + amount]
                    controls[rank, shard, 2 + sibling, 0] += amount
                    controls[rank, shard, 6, 0] = sibling
        controls[rank, :, 7, 0] = int(failed)
    return a, b, controls, fatal


def make_call(mesh, implementation):
    part = jax.sharding.PartitionSpec('core')

    def local(*values):
        result = implementation(*(value[0] for value in values), interpret=False)
        return jax.tree.map(lambda value: value[None], result)

    return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 6,
                                 out_specs=(part,) * 4, check_vma=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tracked = ('src/tpu_beam_search/beam_collector.py',
               'src/tpu_beam_search/beam_collector_resident.py',
               'validation/tpu_v5e4_resident_collector.py')
    report = {'status': 'preparing', 'scope': 'standalone append only; no overlapping S4 or full search',
              'ranks': RANKS, 'shards_per_rank': SHARDS, 'capacity': CAPACITY, 'events': [],
              'source_sha256': {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in tracked}}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(args.output.name + '.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(args.output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != RANKS or len({d.id for d in devices}) != RANKS
                or any(d.device_kind.lower() not in ('tpu v5 lite', 'tpu v5e') for d in devices)):
            raise RuntimeError('expected four local v5e chips')
        report['runtime'] = {'backend': 'tpu', 'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                             'libtpu': version('libtpu'),
                             'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
        inputs = make_inputs(False)
        executables = {}
        for label, implementation in (('reference', pallas_collector_scatter),
                                      ('resident', pallas_collector_scatter_resident)):
            report['status'] = 'compiling-' + label
            save()
            start = time.perf_counter()
            executables[label] = make_call(mesh, implementation).lower(*jax.device_put(inputs, sharding)).compile()
            report[label + '_compile_seconds'] = time.perf_counter() - start
        for case in ('cross_tile_and_empty', 'one_rank_overflow'):
            inputs = make_inputs(case == 'one_rank_overflow')
            expected = host_oracle(inputs)
            report['status'] = 'running-' + case
            save()
            for label in ('reference', 'resident'):
                placed = jax.device_put(inputs, sharding)
                actual = jax.device_get(executables[label](*placed))
                for wanted, received in zip(expected, actual, strict=True):
                    np.testing.assert_array_equal(received, wanted)
                # No donation: the caller's original device inputs stay intact.
                np.testing.assert_array_equal(jax.device_get(placed[0]), inputs[0])
                np.testing.assert_array_equal(jax.device_get(placed[1]), inputs[1])
                np.testing.assert_array_equal(jax.device_get(placed[3]), inputs[3])
                report['events'].append({'case': case, 'implementation': label, 'status': 'passed',
                                         'input_banks_preserved': True})
                save()
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
