"""Compare independent and serial S4 pair services on four physical v5e chips."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_s4_parallel_experimental import make_parallel_s4_service_call
from tpu_beam_search.beam_s4_s5_service import make_s4_service_call


root = Path(__file__).resolve().parents[1]
output = Path(sys.argv[1])
if output.exists():
    raise FileExistsError(output)
report = {'status': 'initializing', 'cases': [],
          'scope': 'standalone S4 pair service, not integrated search or physical overlap'}


def save():
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    tmp.replace(output)


def inputs(case):
    ranks, shards = 4, 2
    pairs = []
    for shard in range(shards):
        a = np.zeros((ranks, 8, 128), np.uint32)
        b = np.zeros_like(a)
        for buffer in (a, b):
            buffer[:, 6] = np.uint32(0xffffffff)
        chosen = (a, b)[shard]
        chosen[:, 0, :3] = [7, 7, 9]
        chosen[:, 4, :3] = [8, 3, 5]
        chosen[:, 6, :3] = [2, 1, 2]
        control = np.zeros((ranks, 8, 128), np.uint32)
        control[:, 2 + shard, 0] = 3
        control[2, 2 + shard, 0] = 0  # an empty rank still joins all agreements
        if case == 'fatal' and shard == 1:
            control[1, 7, 0] = 1
        if case == 'all_empty':
            control[:, 2 + shard, 0] = 0
        hist_a = tuple(np.zeros((ranks, 1, 128), np.uint32) for _ in range(2))
        hist_b = tuple(np.full((ranks, 1, 128), 19, np.uint32) for _ in range(2))
        active = np.zeros((ranks, 1, 128), np.uint32)
        pairs.append((a, b, control, hist_a, hist_b, active))
    epoch = np.zeros((ranks, 4, 128), np.uint32)
    epoch[:, 0, 0] = 4
    if case == 'counter_overflow':
        epoch[1, 0, 0] = np.uint32(0xfffffffe)
    elif case == 'all_empty':
        epoch[:, 0, 0] = np.uint32(0xffffffff)
    slots = (np.zeros((ranks, 2, 128), np.uint32), np.zeros((ranks, 2, 128), np.uint32),
             np.zeros((ranks, 1, 128), np.uint32))
    return tuple(pairs), epoch, slots


def fingerprint(tree):
    return [{'shape': list(np.asarray(value).shape),
             'sha256': sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
            for value in jax.tree.leaves(tree)]


try:
    save()
    devices = jax.local_devices(backend='tpu')
    if (jax.process_count() != 1 or len(devices) != 4 or {d.id for d in devices} != {0, 1, 2, 3}
            or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
        raise RuntimeError('expected four distinct local v5e chips')
    report['runtime'] = {'backend': 'tpu', 'jax': jax.__version__, 'jaxlib': version('jaxlib'),
        'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
    report['source_sha256'] = {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
        for path in sorted((root / 'src').rglob('*.py')) + [Path(__file__).resolve()]}
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    sharding = jax.sharding.NamedSharding(mesh, part)
    initial = inputs('ready')
    specs = jax.tree.map(lambda _: part, initial)
    output_specs = (specs[0], part, part, (part, part))

    def build(factory):
        service = factory(mesh, bins=8, clean_ready_threshold=120, dirty_trigger=1)
        def local(*args):
            result = service(*jax.tree.map(lambda value: value[0], args))
            return jax.tree.map(lambda value: value[None], result)
        return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=specs,
                                     out_specs=output_specs, check_vma=False))

    placed = jax.device_put(initial, sharding)
    report['status'] = 'compiling'
    save()
    start = time.perf_counter()
    baseline = build(make_s4_service_call).lower(*placed).compile()
    independent = build(make_parallel_s4_service_call).lower(*placed).compile()
    report['compile_seconds'] = time.perf_counter() - start
    report['status'] = 'running'
    save()
    for case in ('ready', 'fatal', 'counter_overflow', 'all_empty'):
        values = inputs(case)
        placed = jax.device_put(values, sharding)
        expected = jax.device_get(jax.block_until_ready(baseline(*placed)))
        actual = jax.device_get(jax.block_until_ready(independent(*placed)))
        for index, (left, right) in enumerate(zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True)):
            np.testing.assert_array_equal(left, right, err_msg=f'{case}, leaf {index}')
        errors = np.asarray(actual[2])[:, 0, 0]
        if case in ('fatal', 'counter_overflow'):
            np.testing.assert_array_equal(errors, np.ones(4, np.uint32))
        else:
            np.testing.assert_array_equal(errors, np.zeros(4, np.uint32))
        report['cases'].append({'case': case, 'input_sha256': fingerprint(values),
                                'output_sha256': fingerprint(actual), 'errors': errors.tolist()})
        save()
    report['status'] = 'passed'
except BaseException:
    report['status'] = 'failed'
    report['traceback'] = traceback.format_exc()
    raise
finally:
    save()
    print(json.dumps({k: v for k, v in report.items() if k not in ('source_sha256', 'cases')}, indent=2), flush=True)
