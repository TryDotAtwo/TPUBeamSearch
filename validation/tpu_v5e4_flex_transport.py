"""Exercise whole and tiled peer transfers on four physical TPU v5e chips."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time
import traceback

import jax
import numpy as np

from tpu_beam_search.beam_remote_exchange import make_variable_exchange_call
from tpu_beam_search.beam_remote_exchange_tiled import make_tiled_variable_exchange_call


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capacity', type=int, default=512)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {'status': 'starting', 'capacity': args.capacity, 'events': []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(args.output.name + '.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n')
        tmp.replace(args.output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in ('tpu v5 lite', 'tpu v5e') for d in devices)):
            raise RuntimeError(f'expected four local TPU v5e chips: {devices}')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                             'libtpu': version('libtpu'),
                             'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)
        capacity = args.capacity
        counts = np.zeros((4, 3, 128), np.uint32)
        payload = np.arange(4 * 3 * 8 * capacity, dtype=np.uint32).reshape(4, 3, 8, capacity)
        neutral = np.zeros((4, 8, capacity), np.uint32)
        neutral[:, 6] = 0xffffffff
        edge = np.asarray([0, 1, 127, 128, 129, 255, 256, 257, capacity - 1, capacity], np.uint32)
        edge = edge[edge <= capacity]
        rng = np.random.default_rng(117)
        cases = [np.zeros((4, 3), np.uint32), np.full((4, 3), capacity, np.uint32)]
        cases.extend(rng.choice(edge, (4, 3)) for _ in range(10))
        for label, factory in [('whole', make_variable_exchange_call),
                               ('tiled', make_tiled_variable_exchange_call),
                               ('pipelined', make_tiled_variable_exchange_call)]:
            report['status'] = 'compiling-' + label
            save()
            exchange = factory(mesh, capacity=capacity, interpret=False,
                **({'experimental_pipeline_tiles': True} if label == 'pipelined' else {}))

            def local(*values):
                return jax.tree.map(lambda x: x[None], exchange(*jax.tree.map(lambda x: x[0], values)))

            call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 4,
                                         out_specs=(part, part), check_vma=False))
            placed = jax.device_put((counts, payload, counts, neutral), sharding)
            start = time.perf_counter()
            executable = call.lower(*placed).compile()
            report[label + '_compile_seconds'] = time.perf_counter() - start
            save()
            for index, sent in enumerate(cases):
                counts[:, :, 0] = sent
                start = time.perf_counter()
                snapshots, received = jax.device_get(executable(
                    *jax.device_put((counts, payload, counts, neutral), sharding)))
                for rank in range(4):
                    for epoch in range(3):
                        source = (rank - epoch - 1) % 4
                        count = int(sent[source, epoch])
                        assert int(received[rank, epoch, 0]) == count
                        np.testing.assert_array_equal(snapshots[rank, 2 + epoch, :, :count],
                                                      payload[source, epoch, :, :count])
                        if label in ('tiled', 'pipelined') or not count:
                            end = ((count + 127) // 128) * 128
                            np.testing.assert_array_equal(snapshots[rank, 2 + epoch, :, end:],
                                                          neutral[rank, :, end:])
                report['events'].append({'implementation': label, 'case': index,
                    'counts': sent.astype(int).tolist(), 'seconds': time.perf_counter() - start})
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
