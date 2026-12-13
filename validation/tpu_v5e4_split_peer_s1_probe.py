"""Run real S1 between split-peer start/wait; this is not S3 admission."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import tarfile
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tpu_beam_search.beam_model_depth import prepare_model_score_batches
from tpu_beam_search.beam_remote_exchange import _make_count_exchange
from tpu_beam_search.beam_remote_exchange_tiled import make_tiled_variable_exchange_call
from tpu_beam_search.beam_split_peer_exchange_experimental import make_split_peer_exchange
from tpu_beam_search.cli import _load_export
from tpu_beam_search.config import BeamConfig
from tpu_beam_search.native_artifacts import load_puzzle_graph


def make_call(mesh, architecture, weight_specs, *, split):
    capacity = 4096
    count_exchange = _make_count_exchange(mesh, False)
    baseline = make_tiled_variable_exchange_call(mesh, capacity=capacity,
                                                  experimental_pipeline_tiles=True)
    peers = [make_split_peer_exchange(mesh, capacity=capacity, peer_offset=offset,
                                      collective_id=200 + offset)
             for offset in range(1, mesh.size)]
    part = jax.sharding.PartitionSpec('core')

    def local(counts, wire, neutral, parents, generators, weights):
        counts, wire, neutral, parents, generators, weights = jax.tree.map(
            lambda x: x[0], (counts, wire, neutral, parents, generators, weights))

        def score(parents, generators, weights):
            with jax.named_scope('trained_s1_score_group'):
                return prepare_model_score_batches(parents, weights, architecture,
                    generators=generators, parent_batch=4, score_scale=BeamConfig.SCORE_SCALE,
                    score_max_q=BeamConfig.SCORE_MAX_Q, backend='pallas',
                    interpret=False, scoring_precision='fp16_precise')

        if split:
            received = count_exchange(counts)
            snapshots = []
            for epoch, (start, done) in enumerate(peers):
                future = start(counts[epoch][None], wire[epoch], neutral)
                if epoch == 0:
                    parents, generators, weights, future = lax.optimization_barrier(
                        (parents, generators, weights, future))
                    scores = score(parents, generators, weights)
                    scores, future = lax.optimization_barrier((scores, future))
                snapshots.append(done(future, received[epoch][None]))
            snapshots = jnp.stack(snapshots)
        else:
            all_snapshots, received = baseline(counts, wire, counts, neutral)
            snapshots = all_snapshots[2:]
            parents, generators, weights, snapshots = lax.optimization_barrier(
                (parents, generators, weights, snapshots))
            scores = score(parents, generators, weights)
        return snapshots[None], received[None], scores[None]

    return jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(part, part, part, part, part, weight_specs), out_specs=(part,) * 3,
        check_vma=False))


def main():
    work_root = Path(__file__).resolve().parents[1]
    run_root = Path('/opt/tpu-beam-run')
    output = run_root / 'results/split-peer-s1.json'
    if output.exists():
        raise FileExistsError(output)
    report = {'status': 'initializing', 'scope': 'preflighted three-peer tile exchange '
              'with one independent trained S1 group; not S3 admission or a beam depth',
              'cases': [], 'runs': {}}

    def save():
        temp = output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(output)

    try:
        devices = jax.local_devices(backend='tpu')
        assert jax.process_count() == 1 and len(devices) == 4
        assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
        architecture, weights, provenance = _load_export(run_root / 'model/weights', preserve_fp16=True)
        graph_path = run_root / 'model/puzzle_info.json'
        puzzle = load_puzzle_graph(graph_path, classes=architecture.NUM_CLASSES,
                                   storage_len=architecture.STATE_STORAGE_LEN)
        assert architecture.MOVE_COUNT == 24
        ranks, epochs, capacity = 4, 3, 4096
        rng = np.random.default_rng(2026111601)
        parents = np.broadcast_to(puzzle.central, (4, 128, puzzle.central.shape[0])).copy()
        for _ in range(28):
            moves = rng.integers(0, architecture.MOVE_COUNT, (4, 128))
            parents = np.take_along_axis(parents, puzzle.generators[moves], axis=2)
        generators = np.broadcast_to(puzzle.generators, (4, *puzzle.generators.shape)).copy()
        weights = jax.tree.map(lambda x: np.broadcast_to(np.asarray(jax.device_get(x)),
                               (4, *x.shape)).copy(), weights)
        counts = np.zeros((ranks, epochs, 128), np.uint32)
        wire = np.arange(ranks * epochs * 8 * capacity, dtype=np.uint32).reshape(
            ranks, epochs, 8, capacity) + np.uint32(100000)
        neutral = np.full((ranks, 8, capacity), np.uint32(0xfedcba98), np.uint32)
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)
        weight_specs = jax.tree.map(lambda _: part, weights)
        placed = jax.device_put((counts, wire, neutral, parents, generators, weights), sharding)
        report.update(ranks=ranks, epochs=epochs, capacity=capacity, parent_count_per_rank=128,
            moves=architecture.MOVE_COUNT, weights_sha256=provenance['files'],
            graph_sha256=sha256(graph_path.read_bytes()).hexdigest(),
            parents_sha256=sha256(parents.tobytes()).hexdigest(),
            source_sha256={str(p.relative_to(work_root)): sha256(p.read_bytes()).hexdigest()
                           for p in sorted((work_root / 'src').rglob('*.py')) + [Path(__file__).resolve()]},
            runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]})
        save()
        executables = {}
        for label, split in (('existing_tiled', False), ('split_peer_s1', True)):
            report['status'] = 'compiling-' + label
            save()
            began = time.perf_counter()
            executable = make_call(mesh, architecture, weight_specs, split=split).lower(*placed).compile()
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
        rng = np.random.default_rng(2026111702)
        scenarios.extend((f'random_{i:02d}', rng.integers(0, capacity + 1,
                          (ranks, epochs), dtype=np.uint32)) for i in range(12))
        for label, active in scenarios:
            counts = np.zeros((ranks, epochs, 128), np.uint32)
            counts[:, :, 0] = active
            placed = jax.device_put((counts, wire, neutral, parents, generators, weights), sharding)
            expected = jax.device_get(jax.block_until_ready(executables['existing_tiled'](*placed)))
            actual = jax.device_get(jax.block_until_ready(executables['split_peer_s1'](*placed)))
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(a, b)
            snapshots, received, scores = actual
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
                'wire_matches_numpy': True, 'all_arrays_match_existing': True,
                'scores_sha256': sha256(scores.tobytes()).hexdigest(),
                'snapshot_sha256': sha256(snapshots.tobytes()).hexdigest()})
            save()
        counts = np.zeros((ranks, epochs, 128), np.uint32)
        counts[:, :, 0] = capacity
        placed = jax.device_put((counts, wire, neutral, parents, generators, weights), sharding)
        for label, executable in executables.items():
            jax.block_until_ready(executable(*placed))
            times = []
            for _ in range(7):
                began = time.perf_counter()
                jax.block_until_ready(executable(*placed))
                times.append(time.perf_counter() - began)
            data = report['runs'][label]
            data.update(warmup_runs=1, timed_seconds=times, median_seconds=statistics.median(times))
            profile = run_root / ('split-peer-s1-profile-' + label)
            options = jax.profiler.ProfileOptions()
            options.python_tracer_level = 0
            options.advanced_configuration = {'tpu_trace_mode': 'TRACE_COMPUTE_AND_SYNC',
                                              'tpu_num_chips_to_profile_per_task': 4}
            with jax.profiler.trace(profile, profiler_options=options):
                for _ in range(3):
                    jax.block_until_ready(executable(*placed))
            path = run_root / 'results' / ('split-peer-s1-profile-' + label + '.tar.gz')
            with tarfile.open(path, 'x:gz') as archive:
                for item in sorted(profile.rglob('*')):
                    if item.is_file():
                        archive.add(item, arcname=item.relative_to(profile).as_posix())
            data['profile'] = {'sha256': sha256(path.read_bytes()).hexdigest(),
                               'bytes': path.stat().st_size}
            save()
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
