"""Compare private local-append/peer-DMA boundaries on four physical v5e chips."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import tarfile
import time
import traceback

import jax
import numpy as np

from tpu_beam_search.beam_collector_resident import pallas_collector_scatter_resident
from tpu_beam_search.beam_overlap_local_transport import make_overlap_local_transport
from tpu_beam_search.beam_remote_exchange_tiled import make_tiled_variable_exchange_call


ROOT = Path('/opt/tpu-beam-run')
OUTPUT = ROOT / 'results/overlap-engine-trace.json'
if OUTPUT.exists():
    raise FileExistsError(OUTPUT)
report = {'status': 'initializing', 'scope': 'private local append and three peer exchanges; '
          'not complete beam search and not proof of hardware engine overlap', 'cases': [], 'runs': {}}


def save():
    temp = OUTPUT.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(OUTPUT)


try:
    devices = jax.local_devices(backend='tpu')
    assert jax.process_count() == 1 and len(devices) == len(set(devices)) == 4
    assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
    ranks, epochs, width = 4, 3, 4096
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    sharding = jax.sharding.NamedSharding(mesh, part)
    baseline_exchange = make_tiled_variable_exchange_call(
        mesh, capacity=width, experimental_pipeline_tiles=True)
    fused_exchange = make_overlap_local_transport(mesh, capacity=width)
    work = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), *(work / 'src/tpu_beam_search' / name for name in (
        'beam_collector.py', 'beam_collector_resident.py', 'beam_remote_exchange.py',
        'beam_remote_exchange_tiled.py', 'beam_overlap_local_transport.py'))]
    report.update(capacity=width, epochs=epochs, runtime={'jax': jax.__version__,
        'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
        'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
        source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in paths})
    save()

    def factory(fused):
        def local(*values):
            send, payload, neutral, a, b, grouped, control, counts, offsets = (
                jax.tree.map(lambda x: x[0], values))
            if fused:
                snapshots, received, a, b, control, fatal = fused_exchange(
                    send, payload, neutral, a, b, grouped, control, counts, offsets)
            else:
                a, b, control, fatal = pallas_collector_scatter_resident(
                    a, b, grouped, control, counts, offsets)
                snapshots, received = baseline_exchange(send, payload, send, neutral)
            return jax.tree.map(lambda x: x[None], (snapshots[2:], received, a, b, control, fatal))
        return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 9,
                                     out_specs=(part,) * 6, check_vma=False))

    payload = np.arange(ranks * epochs * 8 * width, dtype=np.uint32).reshape(ranks, epochs, 8, width)
    neutral = np.zeros((ranks, 8, width), np.uint32)
    neutral[:, 6] = 0xffffffff
    a = np.arange(ranks * 2 * 8 * width, dtype=np.uint32).reshape(ranks, 2, 8, width) + 100
    b = a + np.uint32(1000000)
    grouped = np.arange(ranks * 8 * width, dtype=np.uint32).reshape(ranks, 8, width) + 9000000
    control = np.zeros((ranks, 2, 8, 128), np.uint32)
    control[:, 0, 2, 0] = 127
    control[:, 1, 1, 0] = 125
    control[:, 1, 4, 0] = 1
    control[:, 1, 6, 0] = 1
    counts = np.zeros((ranks, 1, 128), np.uint32)
    counts[:, 0, :2] = [1400, 1000]
    offsets = np.zeros_like(counts)
    offsets[:, 0, 1:3] = [1400, 2400]
    send = np.zeros((ranks, epochs, 128), np.uint32)
    send[:, :, 0] = width
    args = (send, payload, neutral, a, b, grouped, control, counts, offsets)
    executables = {}
    for label, fused in (('separate', False), ('fused', True)):
        report['status'] = 'compiling-' + label
        save()
        started = time.perf_counter()
        executable = factory(fused).lower(*jax.device_put(args, sharding)).compile()
        memory = executable.memory_analysis()
        report['runs'][label] = {'compile_seconds': time.perf_counter() - started,
            'compiler_memory_analysis': None if memory is None else {
                key: int(getattr(memory, key)) for key in ('argument_size_in_bytes',
                'output_size_in_bytes', 'alias_size_in_bytes', 'temp_size_in_bytes')
                if getattr(memory, key, None) is not None}}
        executables[label] = executable
        save()

    for case in ('balanced', 'asymmetric_empty', 'overflow'):
        s, c, n, o = send.copy(), control.copy(), counts.copy(), offsets.copy()
        if case != 'balanced':
            s[:, :, 0] = np.array([[0, 1, 129], [4096, 257, 0],
                                   [128, 4095, 1], [257, 0, 4096]], np.uint32)
        if case == 'asymmetric_empty':
            n[0, 0, :2], o[0, 0, :3] = 0, 0
        if case == 'overflow':
            c[0, 0, 0, 0], c[0, 0, 1, 0], c[0, 0, 2, 0] = width, width, 0
        current = (s, payload, neutral, a, b, grouped, c, n, o)
        placed = jax.device_put(current, sharding)
        expected = jax.device_get(jax.block_until_ready(executables['separate'](*placed)))
        actual = jax.device_get(jax.block_until_ready(executables['fused'](*placed)))
        for x, y in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(x, y)
        snapshots, received, aa, bb, cc, fatal = actual
        want_a, want_b, want_c = a.copy(), b.copy(), c.copy()
        for rank in range(ranks):
            bad = case == 'overflow' and rank == 0
            if bad:
                want_c[rank, :, 7, 0] = 1
            else:
                x, y = map(int, n[rank, 0, :2])
                want_a[rank, 0, :, 127:127 + x] = grouped[rank, :, :x]
                want_b[rank, 1, :, 125:125 + y] = grouped[rank, :, x:x + y]
                want_c[rank, 0, 2, 0] += x
                want_c[rank, 1, 3, 0] += y
            assert int(fatal[rank, 0, 0]) == int(bad)
            for epoch in range(epochs):
                source = (rank - epoch - 1) % ranks
                amount = int(s[source, epoch, 0])
                assert int(received[rank, epoch, 0]) == amount
                padded = ((amount + 127) // 128) * 128
                np.testing.assert_array_equal(snapshots[rank, epoch, :, :padded],
                                              payload[source, epoch, :, :padded])
                np.testing.assert_array_equal(snapshots[rank, epoch, :, padded:],
                                              neutral[rank, :, padded:])
        np.testing.assert_array_equal(aa, want_a)
        np.testing.assert_array_equal(bb, want_b)
        np.testing.assert_array_equal(cc, want_c)
        report['cases'].append({'case': case, 'source_and_destination_arrays_match': True,
                                'wire_matches_numpy': True, 'banks_match_numpy': True})
        save()

    placed = jax.device_put(args, sharding)
    for label in ('separate', 'fused'):
        executable = executables[label]
        jax.block_until_ready(executable(*placed))
        times = []
        for _ in range(7):
            started = time.perf_counter()
            jax.block_until_ready(executable(*placed))
            times.append(time.perf_counter() - started)
        report['runs'][label].update(warmup_runs=1, timed_seconds=times,
                                     median_seconds=statistics.median(times))
        save()
        profile = ROOT / ('overlap-engine-trace-profile-' + label)
        try:
            options = jax.profiler.ProfileOptions()
            options.python_tracer_level = 0
            options.advanced_configuration = {'tpu_trace_mode': 'TRACE_COMPUTE_AND_SYNC',
                                              'tpu_num_chips_to_profile_per_task': 4}
            with jax.profiler.trace(profile, profiler_options=options):
                for _ in range(3):
                    jax.block_until_ready(executable(*placed))
            files = [p for p in sorted(profile.rglob('*')) if p.is_file()]
            if not files:
                raise RuntimeError('profile contains no files')
            archive = ROOT / 'results' / ('overlap-engine-trace-profile-' + label + '.tar.gz')
            with tarfile.open(archive, 'x:gz') as tar:
                for path in files:
                    tar.add(path, arcname=path.relative_to(profile).as_posix())
            report['runs'][label]['profile'] = {'status': 'captured',
                'sha256': sha256(archive.read_bytes()).hexdigest(), 'bytes': archive.stat().st_size}
        except Exception:
            report['runs'][label]['profile'] = {'status': 'failed', 'traceback': traceback.format_exc()}
        save()
    report['status'] = 'passed'
except BaseException:
    report['status'] = 'failed'
    report['traceback'] = traceback.format_exc()
    raise
finally:
    save()
    print(json.dumps(report, indent=2), flush=True)
