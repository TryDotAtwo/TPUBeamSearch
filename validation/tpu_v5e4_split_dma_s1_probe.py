"""Isolated S3-sized peer DMA with a real trained S1 score group.

No S3 admission, pressure handling, ring reuse or beam-depth publication occurs
here. The transfer is a single complete fixed-size peer payload per rank.
"""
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
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_beam_search.beam_model_depth import prepare_model_score_batches
from tpu_beam_search.cli import _load_export
from tpu_beam_search.config import BeamConfig
from tpu_beam_search.native_artifacts import load_puzzle_graph


def make_call(mesh, architecture, weight_specs, *, overlapped):
    def start_kernel(source, send_sem, recv_sem, _retained, dest):
        rank = lax.axis_index('core')
        left, right = (rank + mesh.size - 1) % mesh.size, (rank + 1) % mesh.size
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(barrier, device_id=(left,), device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, 1)
        pltpu.make_async_remote_copy(source, dest, send_sem, recv_sem,
            device_id=(right,), device_id_type=pl.DeviceIdType.MESH).start()

    def done_kernel(_retained, dest, send_sem, recv_sem, _out):
        pltpu.make_async_copy(dest, dest, send_sem).wait()
        pltpu.make_async_copy(dest, dest, recv_sem).wait()

    def local(wire, parents, generators, weights):
        wire, parents, generators, weights = jax.tree.map(
            lambda x: x[0], (wire, parents, generators, weights))
        shape = jax.ShapeDtypeStruct(wire.shape, wire.dtype)
        any_space = pl.BlockSpec(memory_space=pl.ANY)
        sem_space = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
        with jax.named_scope('split_s1_dma_start'):
            send, recv, retained, dest = pl.pallas_call(start_kernel,
                out_shape=(pltpu.SemaphoreType.DMA(()), pltpu.SemaphoreType.DMA(()), shape, shape),
                in_specs=[any_space], out_specs=(sem_space, sem_space, any_space, any_space),
                input_output_aliases={0: 2}, compiler_params=pltpu.CompilerParams(collective_id=18),
                name='split_s1_dma_start')(wire)

        def done(retained, dest, send, recv):
            with jax.named_scope('split_s1_dma_done'):
                return pl.pallas_call(done_kernel, out_shape=shape,
                    in_specs=(any_space, any_space, sem_space, sem_space), out_specs=any_space,
                    input_output_aliases={1: 0}, name='split_s1_dma_done')(
                        retained, dest, send, recv)

        def score(parents, generators, weights):
            with jax.named_scope('trained_s1_score_group'):
                return prepare_model_score_batches(parents, weights, architecture, generators=generators,
                    parent_batch=4, score_scale=BeamConfig.SCORE_SCALE,
                    score_max_q=BeamConfig.SCORE_MAX_Q, backend='pallas',
                    interpret=False, scoring_precision='fp16_precise')

        if overlapped:
            parents, generators, weights, future = lax.optimization_barrier(
                (parents, generators, weights, (send, recv, retained, dest)))
            scores = score(parents, generators, weights)
            scores, future = lax.optimization_barrier((scores, future))
            received = done(future[2], future[3], future[0], future[1])
        else:
            received = done(retained, dest, send, recv)
            parents, generators, weights, received = lax.optimization_barrier(
                (parents, generators, weights, received))
            scores = score(parents, generators, weights)
        return received[None], scores[None]

    part = jax.sharding.PartitionSpec('core')
    return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, part, part, weight_specs),
                                 out_specs=(part, part), check_vma=False))


def main():
    work = Path(__file__).resolve().parents[1]
    root = Path('/opt/tpu-beam-run')
    output = root / 'results/split-dma-s1.json'
    if output.exists():
        raise FileExistsError(output)
    report = {'status': 'initializing', 'scope': 'one fixed S3-sized peer transfer and '
              'one trained S1 score group, not a beam-search pipeline', 'runs': {}}

    def save():
        temp = output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(output)

    try:
        devices = jax.local_devices(backend='tpu')
        assert jax.process_count() == 1 and len(devices) == 4
        assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
        architecture, weights, provenance = _load_export(root / 'model/weights', preserve_fp16=True)
        graph = root / 'model/puzzle_info.json'
        puzzle = load_puzzle_graph(graph, classes=architecture.NUM_CLASSES,
                                   storage_len=architecture.STATE_STORAGE_LEN)
        assert architecture.MOVE_COUNT == 24
        rng = np.random.default_rng(2026111601)
        parents = np.broadcast_to(puzzle.central, (4, 128, puzzle.central.shape[0])).copy()
        for _ in range(28):
            moves = rng.integers(0, architecture.MOVE_COUNT, (4, 128))
            parents = np.take_along_axis(parents, puzzle.generators[moves], axis=2)
        wire = np.arange(4 * 8 * 4096, dtype=np.uint32).reshape(4, 8, 4096)
        generators = np.broadcast_to(puzzle.generators, (4, *puzzle.generators.shape)).copy()
        weights = jax.tree.map(lambda x: np.broadcast_to(np.asarray(jax.device_get(x)),
                               (4, *x.shape)).copy(), weights)
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)
        placed = jax.device_put((wire, parents, generators, weights), sharding)
        weight_specs = jax.tree.map(lambda _: part, weights)
        report.update(wire_bytes_per_rank=int(wire[0].nbytes), parent_count_per_rank=128,
            moves=architecture.MOVE_COUNT, weights_sha256=provenance['files'],
            graph_sha256=sha256(graph.read_bytes()).hexdigest(),
            parents_sha256=sha256(parents.tobytes()).hexdigest(),
            source_sha256={str(p.relative_to(work)): sha256(p.read_bytes()).hexdigest()
                           for p in sorted((work / 'src').rglob('*.py')) + [Path(__file__).resolve()]},
            runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]})
        save()
        reference = None
        for label, overlapped in (('serialized', False), ('between_start_wait', True)):
            report['status'] = 'compiling-' + label
            save()
            began = time.perf_counter()
            executable = make_call(mesh, architecture, weight_specs, overlapped=overlapped).lower(*placed).compile()
            data = {'compile_seconds': time.perf_counter() - began}
            report['runs'][label] = data
            received, scores = jax.device_get(jax.block_until_ready(executable(*placed)))
            np.testing.assert_array_equal(received, np.roll(wire, 1, axis=0))
            if reference is None:
                reference = scores
            else:
                np.testing.assert_array_equal(scores, reference)
            data.update(wire_matches_numpy=True, scores_sha256=sha256(scores.tobytes()).hexdigest(),
                        wire_sha256=sha256(received.tobytes()).hexdigest(), score_shape=list(scores.shape))
            times = []
            for _ in range(7):
                began = time.perf_counter()
                jax.block_until_ready(executable(*placed))
                times.append(time.perf_counter() - began)
            data.update(warmup_runs=1, timed_seconds=times, median_seconds=statistics.median(times))
            memory = executable.memory_analysis()
            data['compiler_memory_analysis'] = None if memory is None else {
                key: int(getattr(memory, key)) for key in ('argument_size_in_bytes',
                'output_size_in_bytes', 'alias_size_in_bytes', 'temp_size_in_bytes')
                if getattr(memory, key, None) is not None}
            profile = root / ('split-dma-s1-profile-' + label)
            options = jax.profiler.ProfileOptions()
            options.python_tracer_level = 0
            options.advanced_configuration = {'tpu_trace_mode': 'TRACE_COMPUTE_AND_SYNC',
                                              'tpu_num_chips_to_profile_per_task': 4}
            with jax.profiler.trace(profile, profiler_options=options):
                for _ in range(3):
                    jax.block_until_ready(executable(*placed))
            archive_path = root / 'results' / ('split-dma-s1-profile-' + label + '.tar.gz')
            with tarfile.open(archive_path, 'x:gz') as archive:
                for path in sorted(profile.rglob('*')):
                    if path.is_file():
                        archive.add(path, arcname=path.relative_to(profile).as_posix())
            data['profile'] = {'sha256': sha256(archive_path.read_bytes()).hexdigest(),
                               'bytes': archive_path.stat().st_size}
            save()
        report['scores_identical'] = True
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
