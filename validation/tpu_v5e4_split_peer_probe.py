"""Compare count-bounded split-peer DMAs with existing exchange and NumPy."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tpu_beam_search.beam_remote_exchange import _make_count_exchange
from tpu_beam_search.beam_remote_exchange_tiled import make_tiled_variable_exchange_call
from tpu_beam_search.beam_split_peer_exchange_experimental import make_split_peer_exchange


def make_call(mesh, capacity, *, split):
    count_exchange = _make_count_exchange(mesh, False)
    baseline = make_tiled_variable_exchange_call(mesh, capacity=capacity,
                                                  experimental_pipeline_tiles=True)
    peers = [make_split_peer_exchange(mesh, capacity=capacity, peer_offset=offset,
                                      collective_id=100 + offset)
             for offset in range(1, mesh.size)]
    part = jax.sharding.PartitionSpec('core')

    def local(counts, wire, neutral, work):
        counts, wire, neutral, work = jax.tree.map(lambda x: x[0], (counts, wire, neutral, work))
        if split:
            received = count_exchange(counts)
            snapshots = []
            for epoch, (start, done) in enumerate(peers):
                future = start(counts[epoch][None], wire[epoch], neutral)
                work, future = lax.optimization_barrier((work, future))
                work = (work ^ jnp.uint32(epoch + 1)) * jnp.uint32(3)
                work, future = lax.optimization_barrier((work, future))
                snapshots.append(done(future, received[epoch][None]))
            snapshots = jnp.stack(snapshots)
        else:
            all_snapshots, received = baseline(counts, wire, counts, neutral)
            snapshots = all_snapshots[2:]
            for epoch in range(mesh.size - 1):
                work = (work ^ jnp.uint32(epoch + 1)) * jnp.uint32(3)
        return snapshots[None], received[None], work[None]

    return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 4,
                                 out_specs=(part,) * 3, check_vma=False))


def main():
    work_root = Path(__file__).resolve().parents[1]
    output = Path('/opt/tpu-beam-run/results/split-peer.json')
    if output.exists():
        raise FileExistsError(output)
    report = {'status': 'initializing', 'scope': 'isolated preflighted split-peer transfer; '
              'not S3 admission or a beam pipeline', 'cases': [], 'runs': {}}

    def save():
        temp = output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(output)

    try:
        devices = jax.local_devices(backend='tpu')
        assert jax.process_count() == 1 and len(devices) == 4
        assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
        ranks, epochs, capacity = 4, 3, 4096
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
        wire = np.arange(ranks * epochs * 8 * capacity, dtype=np.uint32).reshape(
            ranks, epochs, 8, capacity) + np.uint32(100000)
        neutral = np.full((ranks, 8, capacity), np.uint32(0xfedcba98), np.uint32)
        work = np.arange(ranks * 128, dtype=np.uint32).reshape(ranks, 128)
        counts = np.zeros((ranks, epochs, 128), np.uint32)
        args = (counts, wire, neutral, work)
        report.update(ranks=ranks, epochs=epochs, capacity=capacity,
            source_sha256={str(p.relative_to(work_root)): sha256(p.read_bytes()).hexdigest()
                           for p in sorted((work_root / 'src').rglob('*.py')) + [Path(__file__).resolve()]},
            runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]})
        save()
        executables = {}
        placed = jax.device_put(args, sharding)
        for label, split in (('existing_tiled', False), ('split_peer', True)):
            report['status'] = 'compiling-' + label
            save()
            began = time.perf_counter()
            executable = make_call(mesh, capacity, split=split).lower(*placed).compile()
            memory = executable.memory_analysis()
            report['runs'][label] = {'compile_seconds': time.perf_counter() - began,
                'compiler_memory_analysis': None if memory is None else {
                    key: int(getattr(memory, key)) for key in ('argument_size_in_bytes',
                    'output_size_in_bytes', 'alias_size_in_bytes', 'temp_size_in_bytes')
                    if getattr(memory, key, None) is not None}}
            executables[label] = executable
            save()

        scenarios = [
            ('all_empty', np.zeros((ranks, epochs), np.uint32)),
            ('all_full', np.full((ranks, epochs), capacity, np.uint32)),
            ('asymmetric_boundaries', np.array([[0, 1, 127], [128, 129, 4095],
                                                 [4096, 0, 257], [1, 4095, 128]], np.uint32)),
        ]
        rng = np.random.default_rng(2026111701)
        scenarios.extend((f'random_{i:02d}', rng.integers(0, capacity + 1,
                          (ranks, epochs), dtype=np.uint32)) for i in range(12))
        expected_work = work.copy()
        for epoch in range(epochs):
            expected_work = (expected_work ^ np.uint32(epoch + 1)) * np.uint32(3)
        for label, active in scenarios:
            counts = np.zeros((ranks, epochs, 128), np.uint32)
            counts[:, :, 0] = active
            inputs = jax.device_put((counts, wire, neutral, work), sharding)
            expected = jax.device_get(jax.block_until_ready(executables['existing_tiled'](*inputs)))
            actual = jax.device_get(jax.block_until_ready(executables['split_peer'](*inputs)))
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(a, b)
            snapshots, received, calculated_work = actual
            np.testing.assert_array_equal(calculated_work, expected_work)
            for rank in range(ranks):
                for epoch in range(epochs):
                    sender = (rank - epoch - 1) % ranks
                    amount = int(active[sender, epoch])
                    assert int(received[rank, epoch, 0]) == amount
                    padded = (amount + 127) // 128 * 128
                    np.testing.assert_array_equal(snapshots[rank, epoch, :, :padded],
                                                  wire[sender, epoch, :, :padded])
                    np.testing.assert_array_equal(snapshots[rank, epoch, :, padded:],
                                                  neutral[rank, :, padded:])
            report['cases'].append({'name': label, 'counts': active.tolist(),
                'wire_matches_numpy': True, 'matches_existing_tiled': True,
                'work_matches_numpy': True, 'snapshot_sha256': sha256(snapshots.tobytes()).hexdigest()})
            save()
        full = np.zeros((ranks, epochs, 128), np.uint32)
        full[:, :, 0] = capacity
        placed = jax.device_put((full, wire, neutral, work), sharding)
        for label, executable in executables.items():
            jax.block_until_ready(executable(*placed))
            times = []
            for _ in range(7):
                began = time.perf_counter()
                jax.block_until_ready(executable(*placed))
                times.append(time.perf_counter() - began)
            report['runs'][label].update(warmup_runs=1, timed_seconds=times,
                                         median_seconds=statistics.median(times))
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
