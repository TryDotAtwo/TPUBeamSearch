"""Isolated split remote-DMA / MXU scheduling probe; not a beam pipeline.

The source payload remains live through the done call, the send and receive
buffers are private, and optimization barriers force the intended schedules.
Each executable has only one in-flight transaction, so no slot is reused.
"""
import argparse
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


def make_call(mesh, *, overlapped, interpret=False):
    def start_kernel(source, send_sem, recv_sem, _retained, dest):
        rank = lax.axis_index('core')
        left = lax.rem(rank + mesh.size - 1, mesh.size)
        right = lax.rem(rank + 1, mesh.size)
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(barrier, device_id=(left,), device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, 1)
        pltpu.make_async_remote_copy(source, dest, send_sem, recv_sem,
            device_id=(right,), device_id_type=pl.DeviceIdType.MESH).start()

    def done_kernel(_retained, dest, send_sem, recv_sem, _out):
        # Use the exact byte size of the in-flight transfer, as in the JAX
        # split-operation design. The destination is aliased through this call.
        pltpu.make_async_copy(dest, dest, send_sem).wait()
        pltpu.make_async_copy(dest, dest, recv_sem).wait()

    def local(x, lhs, rhs):
        x, lhs, rhs = x[0], lhs[0], rhs[0]
        data_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
        any_space = pl.BlockSpec(memory_space=pl.ANY)
        sem_space = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
        with jax.named_scope('split_dma_start'):
            send, recv, retained, dest = pl.pallas_call(start_kernel,
                out_shape=(pltpu.SemaphoreType.DMA(()), pltpu.SemaphoreType.DMA(()),
                           data_shape, data_shape),
                in_specs=[any_space], out_specs=(sem_space, sem_space, any_space, any_space),
                input_output_aliases={0: 2}, interpret=interpret,
                compiler_params=pltpu.CompilerParams(collective_id=17),
                name='split_dma_start')(x)

        def done(retained, dest, send, recv):
            with jax.named_scope('split_dma_done'):
                return pl.pallas_call(done_kernel, out_shape=data_shape,
                    in_specs=(any_space, any_space, sem_space, sem_space), out_specs=any_space,
                    input_output_aliases={1: 0}, interpret=interpret, name='split_dma_done')(
                        retained, dest, send, recv)

        if overlapped:
            lhs, rhs, (send, recv, retained, dest) = lax.optimization_barrier(
                (lhs, rhs, (send, recv, retained, dest)))
            with jax.named_scope('split_mxu_compute'):
                product = jnp.matmul(lhs, rhs, preferred_element_type=jnp.float32)
            product, (send, recv, retained, dest) = lax.optimization_barrier(
                (product, (send, recv, retained, dest)))
            received = done(retained, dest, send, recv)
        else:
            received = done(retained, dest, send, recv)
            lhs, rhs, received = lax.optimization_barrier((lhs, rhs, received))
            with jax.named_scope('split_mxu_compute'):
                product = jnp.matmul(lhs, rhs, preferred_element_type=jnp.float32)
        return received[None], product[None]

    part = jax.sharding.PartitionSpec('core')
    return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 3,
                                 out_specs=(part,) * 2, check_vma=False), donate_argnums=(0,))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--interpret', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profile-dir', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = {'status': 'initializing', 'cases': [], 'runs': {},
              'scope': 'isolated split remote DMA and matrix multiplication; not full beam search'}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(args.output)

    try:
        devices = jax.local_devices(backend='cpu' if args.interpret else 'tpu')
        assert jax.process_count() == 1 and len(devices) == 4
        if not args.interpret:
            assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
        # Use smaller CPU interpreter shapes; TPU validates a full 4 MiB/rank.
        width, n = (1024, 128) if args.interpret else (131072, 512)
        payload = np.arange(4 * 8 * width, dtype=np.uint32).reshape((4, 8, width))
        rng = np.random.default_rng(191201)
        lhs = rng.integers(-1, 2, (4, n, n), dtype=np.int8).astype(np.float32)
        rhs = rng.integers(-1, 2, (4, n, n), dtype=np.int8).astype(np.float32)
        expected_product = np.matmul(lhs, rhs)
        expected_wire = np.roll(payload, 1, axis=0)
        placed = (jax.device_put(payload, sharding),
                  jax.device_put(lhs, sharding).astype(jnp.bfloat16),
                  jax.device_put(rhs, sharding).astype(jnp.bfloat16))
        def fresh_placed():
            x = jax.block_until_ready(jax.device_put(payload, sharding))
            return (x, *placed[1:])

        report.update(runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': None if args.interpret else version('libtpu'),
            'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
            wire_bytes_per_rank=int(payload[0].nbytes), matrix_n=n,
            source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), interpret=args.interpret)
        save()
        # Returned semaphore dtypes cannot be NaN-initialized by the TPU
        # interpreter, so request zero initialization for this diagnostic.
        interpret = (pltpu.InterpretParams(detect_races=True, uninitialized_memory='zero')
                     if args.interpret else False)
        for label, overlapped in (('serialized', False), ('between_start_wait', True)):
            call = make_call(mesh, overlapped=overlapped, interpret=interpret)
            report['status'] = 'compiling-' + label
            save()
            began = time.perf_counter()
            executable = call.lower(*placed).compile()
            memory = executable.memory_analysis()
            data = {'compile_seconds': time.perf_counter() - began,
                    'compiler_memory_analysis': None if memory is None else {
                        key: int(getattr(memory, key)) for key in ('argument_size_in_bytes',
                        'output_size_in_bytes', 'alias_size_in_bytes', 'temp_size_in_bytes')
                        if getattr(memory, key, None) is not None}}
            report['runs'][label] = data
            report['status'] = 'running-' + label
            save()
            received, product = jax.device_get(jax.block_until_ready(executable(*fresh_placed())))
            np.testing.assert_array_equal(received, expected_wire)
            np.testing.assert_array_equal(product, expected_product)
            data.update(wire_matches_numpy=True, matrix_matches_numpy=True,
                        wire_sha256=sha256(received.tobytes()).hexdigest(),
                        matrix_sha256=sha256(product.tobytes()).hexdigest())
            if not args.interpret:
                times = []
                for _ in range(7):
                    fresh = fresh_placed()
                    began = time.perf_counter()
                    jax.block_until_ready(executable(*fresh))
                    times.append(time.perf_counter() - began)
                data.update(warmup_runs=1, timed_seconds=times, median_seconds=statistics.median(times))
                if args.profile_dir:
                    profile = args.profile_dir / label
                    options = jax.profiler.ProfileOptions()
                    options.python_tracer_level = 0
                    options.advanced_configuration = {'tpu_trace_mode': 'TRACE_COMPUTE_AND_SYNC',
                                                      'tpu_num_chips_to_profile_per_task': 4}
                    profile_inputs = [fresh_placed() for _ in range(3)]
                    with jax.profiler.trace(profile, profiler_options=options):
                        for fresh in profile_inputs:
                            jax.block_until_ready(executable(*fresh))
                    path = args.output.parent / f'split-dma-mxu-donate-profile-{label}.tar.gz'
                    with tarfile.open(path, 'x:gz') as archive:
                        for item in sorted(profile.rglob('*')):
                            if item.is_file():
                                archive.add(item, arcname=item.relative_to(profile).as_posix())
                    data['profile'] = {'sha256': sha256(path.read_bytes()).hexdigest(),
                                       'bytes': path.stat().st_size}
            report['cases'].append(label)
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
