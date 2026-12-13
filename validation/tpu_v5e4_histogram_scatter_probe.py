"""Physical v5e comparison of experimental and existing exact histograms."""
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
from tpu_beam_search.beam_s4_histogram import pallas_score_histogram
from tpu_beam_search.beam_s4_histogram_scatter_experimental import score_histogram_scatter
from tpu_beam_search.config import BeamConfig

ROOT = Path('/opt/tpu-beam-run')
OUTPUT = ROOT / 'results/histogram-scatter-probe.json'
if OUTPUT.exists():
    raise FileExistsError(OUTPUT)
report = {'status': 'initializing', 'scope': 'isolated four-v5e histogram, not S4 publication or full search',
          'cases': [], 'runs': {}}


def save():
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temporary.replace(OUTPUT)


try:
    devices = jax.local_devices(backend='tpu')
    assert jax.process_count() == 1 and len(devices) == len(set(devices)) == 4
    assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
    bins = int(BeamConfig.SCORE_MAX_Q) * BeamConfig.SCORE_SCALE + 1
    width = (bins + 127) // 128 * 128
    n = 8192
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    sharding = jax.sharding.NamedSharding(mesh, part)
    rng = np.random.default_rng(20261116)
    cases = []
    random_words = np.zeros((4, 8, n), np.uint32)
    random_words[:, 6] = rng.integers(0, bins + 4, (4, n), dtype=np.uint32)
    random_words[1, 6] = 127
    random_words[2, 6] = 0xffffffff
    random_words[3, 6, :8] = [0, bins - 1, bins, 0xffffffff] * 2
    cases.append(('random_concentrated_empty_partial', random_words,
                  np.array([[n], [n], [0], [4093]], dtype=np.uint32)))
    edge_words = np.zeros((4, 8, n), np.uint32)
    edge_words[:, 6] = np.resize(np.array([0, 0, 127, 128, bins - 1, bins,
                                           0xffffffff], np.uint32), (4, n))
    cases.append(('boundaries_many_collisions', edge_words,
                  np.array([[n], [n - 1], [1], [n]], dtype=np.uint32)))
    source_paths = [Path(__file__), ROOT / 'work/src/tpu_beam_search/beam_s4_histogram.py',
                    ROOT / 'work/src/tpu_beam_search/beam_s4_histogram_scatter_experimental.py']
    report.update(bins=bins, padded_bins=width, capacity=n, seed=20261116,
                  runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                           'libtpu': version('libtpu'),
                           'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
                  source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in source_paths})
    save()

    def factory(scatter):
        def local(words, count):
            if scatter:
                out = score_histogram_scatter(words[0], count[0], bins=bins)
            else:
                out = pallas_score_histogram(words[0], count[0], bins=bins)
            return out[None, ...]
        return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, part),
                                     out_specs=part, check_vma=False))

    placed = [(name, jax.device_put(words, sharding), jax.device_put(count, sharding), words, count)
              for name, words, count in cases]
    executables = {}
    for label, scatter in (('baseline', False), ('scatter', True)):
        report['status'] = 'compiling-' + label
        save()
        started = time.perf_counter()
        executables[label] = factory(scatter).lower(placed[0][1], placed[0][2]).compile()
        elapsed = time.perf_counter() - started
        memory = executables[label].memory_analysis()
        memory = None if memory is None else {key: int(getattr(memory, key)) for key in (
            'argument_size_in_bytes', 'output_size_in_bytes', 'alias_size_in_bytes',
            'temp_size_in_bytes') if getattr(memory, key, None) is not None}
        report['runs'][label] = {'compile_seconds': elapsed, 'compiler_memory_analysis': memory}
        save()
    for name, words_device, count_device, words, counts in placed:
        expected = np.zeros((4, 1, width), np.uint32)
        for rank in range(4):
            scores = words[rank, 6, :counts[rank, 0]]
            scores = scores[scores < bins]
            expected[rank, 0] = np.bincount(scores.astype(np.int64), minlength=width).astype(np.uint32)
        for label in ('baseline', 'scatter'):
            actual = np.asarray(jax.device_get(jax.block_until_ready(
                executables[label](words_device, count_device))))
            np.testing.assert_array_equal(actual, expected)
        report['cases'].append({'name': name, 'counts': counts[:, 0].tolist(),
                                'expected_sha256': sha256(expected.tobytes()).hexdigest()})
        save()
    for label in ('baseline', 'scatter'):
        executable = executables[label]
        jax.block_until_ready(executable(placed[0][1], placed[0][2]))
        timings = []
        for _ in range(5):
            started = time.perf_counter()
            jax.block_until_ready(executable(placed[0][1], placed[0][2]))
            timings.append(time.perf_counter() - started)
        report['runs'][label].update(warmup_runs=1, timed_seconds=timings,
                                     median_seconds=statistics.median(timings))
        save()
    report['status'] = 'passed'
except BaseException:
    report['status'] = 'failed'
    report['traceback'] = traceback.format_exc()
    raise
finally:
    save()
    print(json.dumps(report, indent=2), flush=True)
