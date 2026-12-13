"""Compare grouped and current parent materialization on four physical v5e."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_final_materialize import pallas_materialize_final
from validation.tpu_v5e4_final_dma_grouped import pallas_grouped_final_dma


def oracle(parents, generators, requests, count, parent_count):
    n, width = requests.shape[1], parents.shape[1]
    bad = np.zeros(n, bool)
    if parent_count > parents.shape[0]:
        bad[0] = True
    if count > n:
        bad[0] = True
    for index in range(min(count, n)):
        low, high, target, route = map(int, requests[:, index])
        bad[index] |= high != 0 or low >= parent_count or target >= n or ((route >> 16) & 255) >= len(generators)
    wire = np.zeros((n, width), np.uint8)
    if not bad.any():
        for index in range(count):
            low, _, target, route = map(int, requests[:, index])
            move = (route >> 16) & 255
            wire[index, :120] = parents[low, generators[move, :120]]
            wire[index, 120:124] = [(target >> (8 * i)) & 255 for i in range(4)]
    return wire, int(bad.sum()), int(np.flatnonzero(bad)[0]) if bad.any() else 0xffffffff


def main():
    root = Path(__file__).resolve().parents[1]
    output = Path(sys.argv[1])
    if output.exists():
        raise FileExistsError(output)
    devices = jax.local_devices(backend='tpu')
    assert jax.process_count() == 1 and len(devices) == 4
    assert {d.id for d in devices} == {0, 1, 2, 3}
    assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    sharding = jax.sharding.NamedSharding(mesh, part)
    rng = np.random.default_rng(20261117)
    parents = rng.integers(0, 256, (4, 4096, 128), dtype=np.uint8)
    generators = np.empty((4, 24, 128), np.int32)
    for rank in range(4):
        for move in range(24):
            generators[rank, move] = rng.permutation(128)
    base = np.full((4, 4, 512), np.uint32(0xffffffff), np.uint32)
    for rank, parent_count in enumerate([4096, 2048, 513, 256]):
        base[rank, 0] = rng.integers(0, parent_count, 512, dtype=np.uint32)
        base[rank, 1] = 0
        base[rank, 2] = np.arange(512, dtype=np.uint32)
        base[rank, 3] = rng.integers(0, 24, 512, dtype=np.uint32) << np.uint32(16)
    cases = []
    for label, counts, limits, corrupt in (
            ('full', [512, 512, 512, 512], [4096, 2048, 513, 256], False),
            ('asymmetric', [512, 257, 129, 0], [4096, 2048, 513, 0], False),
            ('invalid', [512, 2, 1, 0], [4096, 2048, 513, 4097], True),
            ('boundaries', [1, 127, 128, 129], [4096, 2048, 513, 256], False)):
        requests = base.copy()
        for rank, count in enumerate(counts):
            if count <= 512:
                requests[rank, :, count:] = np.uint32(0xffffffff)
        if corrupt:
            requests[1, 0, 1] = np.uint32(limits[1])
            requests[2, 1, 0] = 1
        cases.append((label, requests, np.asarray(counts, np.uint32)[:, None],
                      np.asarray(limits, np.uint32)[:, None]))

    def factory(grouped):
        def local(p, g, r, n, pc):
            kwargs = dict(state_len=120, parent_count=pc[0])
            if grouped:
                wire, err = pallas_grouped_final_dma(p[0], g[0], r[0], n[0],
                    jnp.array([512], jnp.uint32), group_size=8, **kwargs)
            else:
                wire, err = pallas_materialize_final(p[0], g[0], r[0], n[0],
                    jnp.array([512], jnp.uint32), **kwargs)
            return wire[None], err[None]
        return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 5,
                                     out_specs=(part,) * 2, check_vma=False))

    placed = []
    for label, requests, counts, limits in cases:
        args = jax.device_put((parents, generators, requests, counts, limits), sharding)
        placed.append((label, args, requests, counts, limits))
    report = {'status': 'initializing', 'group_size': 8, 'request_capacity_per_rank': 512,
        'parent_capacity_per_rank': 4096, 'wire_width': 128, 'state_len': 120,
        'scope': 'four-rank local materialization component, not a search benchmark',
        'runtime': {'backend': 'tpu', 'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
        'source_sha256': {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / 'src').rglob('*.py')) +
                [Path(__file__).resolve(), root / 'validation/tpu_v5e4_final_dma_grouped.py']},
        'runs': {}}
    outputs = {}
    for name, grouped in (('current', False), ('grouped', True)):
        report['status'] = 'compiling-' + name
        output.write_text(json.dumps(report, indent=2) + '\n')
        started = time.perf_counter()
        executable = factory(grouped).lower(*placed[0][1]).compile()
        compile_seconds = time.perf_counter() - started
        observed = []
        for label, args, requests, counts, limits in placed:
            wire, errors = jax.device_get(jax.block_until_ready(executable(*args)))
            for rank in range(4):
                expected, number, first = oracle(parents[rank], generators[rank], requests[rank],
                                                  int(counts[rank, 0]), int(limits[rank, 0]))
                np.testing.assert_array_equal(wire[rank], expected)
                assert int(errors[rank, 0, 0]) == number and int(errors[rank, 1, 0]) == first
            observed.append({'case': label, 'wire_sha256': sha256(wire.tobytes()).hexdigest(),
                             'errors_sha256': sha256(errors.tobytes()).hexdigest()})
        full_args = placed[0][1]
        jax.block_until_ready(executable(*full_args))
        times = []
        for _ in range(7):
            started = time.perf_counter()
            jax.block_until_ready(executable(*full_args))
            times.append(time.perf_counter() - started)
        memory = executable.memory_analysis()
        report['runs'][name] = {'compile_seconds': compile_seconds, 'cases': observed,
            'warmup_runs': 1, 'timed_seconds': times, 'median_seconds': statistics.median(times),
            'compiler_memory_analysis': None if memory is None else {
                key: int(getattr(memory, key)) for key in ('argument_size_in_bytes', 'output_size_in_bytes',
                    'alias_size_in_bytes', 'temp_size_in_bytes') if getattr(memory, key, None) is not None}}
        outputs[name] = observed
        output.write_text(json.dumps(report, indent=2) + '\n')
    assert outputs['current'] == outputs['grouped']
    report['status'] = 'passed'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
