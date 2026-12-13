"""Isolate production response stages or time the eight-rank response A/B."""
import jax
import jax.numpy as jnp
import numpy as np
from tpu_beam_search.beam_final_chunk import pallas_pack_final_chunk
from tpu_beam_search.beam_final_exchange import make_final_chunk_exchange
from tpu_beam_search.beam_final_receive import pallas_compact_final_received
from tpu_beam_search.beam_final_transport import pallas_planes_to_wire
from tpu_beam_search.beam_final_response_chunk import make_final_response_chunk_call


_AB_STAGE = 'warm-response-ab'
RESPONSE_RANKS, RESPONSE_CHUNK, RESPONSE_CAPACITY = 8, 4096, 8192


def response_chunk_fixture(*, balance_only=False):
    grouped = np.random.default_rng(42).integers(0, 2**32,
        (RESPONSE_RANKS, 35, RESPONSE_CAPACITY), dtype=np.uint32)
    amounts = np.zeros((RESPONSE_RANKS, RESPONSE_RANKS), np.uint32)
    if balance_only:
        # Surplus births 1/3/4 send only to deficit destinations 0/2/5/6/7.
        # The largest interval spans two epochs with a 129-row tail.
        amounts[1, [0, 2, 5, 7]] = [127, 4225, 128, 129]
        amounts[3, [0, 2, 5, 6]] = [129, 128, 127, 769]
        amounts[4, [0, 5, 6, 7]] = [128, 129, 257, 127]
        duplicate_source = 1
    else:
        # The CPU conformance fixture also checks the own-copy branch and
        # one entirely empty receiver.
        amounts[0, [0, 3, 7]] = [127, 129, 128]
        amounts[1, [0, 2, 7]] = [128, 4225, 1]
        amounts[3, [0, 2, 5]] = [129, 128, 127]
        amounts[7, [1, 3]] = [257, 129]
        duplicate_source = 0
    grouped[duplicate_source, :32, 1] = grouped[duplicate_source, :32, 0]
    intervals = np.zeros((RESPONSE_RANKS, 3, 128), np.uint32)
    starts = np.cumsum(amounts, axis=1, dtype=np.uint32) - amounts
    intervals[:, 0, :RESPONSE_RANKS], intervals[:, 1, :RESPONSE_RANKS] = starts, amounts
    return grouped, intervals, amounts


def expected_response_chunk(grouped, intervals, amounts, epoch, failed):
    wire = np.zeros((RESPONSE_RANKS, RESPONSE_RANKS * RESPONSE_CHUNK, 128), np.uint8)
    status = np.zeros((RESPONSE_RANKS, 2, 128), np.uint32)
    status[:, 1, 0] = failed
    if failed:
        return wire, status
    for dest in range(RESPONSE_RANKS):
        cursor = 0
        for source in range(RESPONSE_RANKS):
            available = int(amounts[source, dest]) - epoch * RESPONSE_CHUNK
            length = max(0, min(RESPONSE_CHUNK, available))
            if not length:
                continue
            start = int(intervals[source, 0, dest]) + epoch * RESPONSE_CHUNK
            words = grouped[source, :32, start:start + length].T
            wire[dest, cursor:cursor + length] = np.ascontiguousarray(words, dtype='<u4').view(np.uint8)
            cursor += length
        status[dest, 0, 0] = cursor
    return wire, status


def _response_ab_program(mesh, *, variable_tiles):
    p = jax.sharding.PartitionSpec
    response = make_final_response_chunk_call(mesh, wire_width=128,
        chunk_width=RESPONSE_CHUNK, variable_tiles=variable_tiles)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(p('core'), p('core'), p('core'), p()),
                   out_specs=(p('core'), p('core')), check_vma=False)
    def run(grouped, intervals, error, index):
        wire, status = response(grouped[0], intervals[0], error[0], index)
        return wire[None], status[None]

    return run


def warm_response_ab(output, *, preflight=False, samples=21, warmup=5):
    import importlib.metadata
    import json
    from statistics import median
    from time import perf_counter
    from traceback import format_exc
    from types import SimpleNamespace

    output.mkdir(parents=True, exist_ok=True)
    path = output / 'response-ab.json'
    grouped, intervals, amounts = fixture = response_chunk_fixture(balance_only=True)
    report = {'status': 'running', 'scope': 'one synchronized full production response epoch, '
              'including packing, DMA, compaction, conversion and dispatch; excludes compilation and D2H',
              'ranks': RESPONSE_RANKS, 'chunk': RESPONSE_CHUNK, 'planes': 32,
              'source_to_destination_counts': amounts.tolist(), 'samples': samples, 'warmup': warmup,
              'variants': {}}

    def save():
        path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    save()
    try:
        if preflight:
            shapes = tuple(jax.ShapeDtypeStruct(shape, jnp.uint32) for shape in
                ((35, RESPONSE_CAPACITY), (3, 128), (1, 128), (1,)))
            expected_wire, expected_status = expected_response_chunk(*fixture, 0, False)
            expected = [(value.shape[1:], value.dtype) for value in (expected_wire, expected_status)]
            for variable_tiles in (False, True):
                response = make_final_response_chunk_call(SimpleNamespace(size=RESPONSE_RANKS),
                    wire_width=128, chunk_width=RESPONSE_CHUNK, variable_tiles=variable_tiles)
                trace = jax.make_jaxpr(response, axis_env=[('core', RESPONSE_RANKS)])(*shapes)
                if [(aval.shape, aval.dtype) for aval in trace.out_avals] != expected:
                    raise ValueError(f'wrong response ABI for variable_tiles={variable_tiles}')
            report['status'] = 'preflight_passed'
            return report

        devices = jax.local_devices(backend='tpu')
        if len(devices) != RESPONSE_RANKS or any(d.device_kind not in ('TPU v5 lite', 'TPU v5e')
                                                for d in devices):
            raise RuntimeError(f'requires eight physical v5e TPU devices, found {devices}')
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        p = jax.sharding.PartitionSpec
        rank_sharding = jax.sharding.NamedSharding(mesh, p('core'))
        replica = jax.sharding.NamedSharding(mesh, p())
        shared = tuple(jax.device_put(x, rank_sharding) for x in (grouped, intervals))
        errors = np.zeros((RESPONSE_RANKS, 1, 128), np.uint32)
        accepted = jax.device_put(np.zeros_like(errors), rank_sharding)
        errors[4, 0, 0] = 1
        fatal = jax.device_put(errors, rank_sharding)
        indices = tuple(jax.device_put(np.array([epoch], np.uint32), replica) for epoch in (0, 1))
        jax.block_until_ready((shared, accepted, fatal, indices))
        report['devices'] = [{'id': d.id, 'kind': d.device_kind, 'coords': list(d.coords)} for d in devices]
        report['runtime'] = {name: importlib.metadata.version(name) for name in ('jax', 'jaxlib', 'libtpu')}
        fields = ('argument_size_in_bytes', 'output_size_in_bytes', 'alias_size_in_bytes',
                  'temp_size_in_bytes', 'generated_code_size_in_bytes')
        calls = {}
        for name, variable_tiles in (('stock', False), ('variable', True)):
            report['phase'] = f'compile_{name}'
            save()
            print(report['phase'], flush=True)
            before = perf_counter()
            lowered = _response_ab_program(mesh, variable_tiles=variable_tiles).lower(
                *shared, accepted, indices[0])
            lower_s = perf_counter() - before
            before = perf_counter()
            calls[name] = lowered.compile()
            compile_s = perf_counter() - before
            memory = calls[name].memory_analysis()
            report['variants'][name] = {'lower_seconds': lower_s, 'compile_seconds': compile_s,
                'compiled_memory_bytes': {field: getattr(memory, field, None) for field in fields},
                'seconds': []}

        report['phase'] = 'exact_oracle'
        save()
        for epoch, fail in ((0, False), (1, False), (0, True)):
            expected = expected_response_chunk(*fixture, epoch, fail)
            for name, call in calls.items():
                print(f'verify {name} epoch={epoch} fatal={int(fail)}', flush=True)
                actual = jax.device_get(call(*shared, fatal if fail else accepted, indices[epoch]))
                for observed, required in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(observed, required)
                report['variants'][name].setdefault('exact', []).append(
                    {'epoch': epoch, 'fatal': fail, 'count_by_rank': expected[1][:, 0, 0].tolist()})
            save()

        def run(call):
            jax.block_until_ready(call(*shared, accepted, indices[0]))

        report['phase'] = 'warm_timing'
        save()
        for _ in range(warmup):
            for call in calls.values():
                run(call)
        for sample in range(samples):
            names = tuple(calls) if sample % 2 == 0 else tuple(reversed(calls))
            for name in names:
                before = perf_counter()
                run(calls[name])
                report['variants'][name]['seconds'].append(perf_counter() - before)
        for variant in report['variants'].values():
            variant['median_seconds'] = median(variant['seconds'])
        report['speedup'] = (report['variants']['stock']['median_seconds']
                            / report['variants']['variable']['median_seconds'])
        report['status'] = 'passed'
    except Exception:
        report.update(status='failed', error=format_exc())
    finally:
        save()
        print(json.dumps({'status': report['status'], 'output': str(path),
                          **({'error': report['error']} if 'error' in report else {})}), flush=True)
    return report


def stage_call(stage, mesh, *, interpret=False):
    """Local argument shapes match V4; every input remains a runtime argument."""
    def shape(*dims):
        return jax.ShapeDtypeStruct(dims, jnp.uint32)
    ranks = mesh.size
    if stage in ('packing_control','packing_selection','packing_guard',
                 'packing_first_dma','packing_second_dma','packing_gather',
                 'packing_row_copy','packing_positions','packing_clipped_positions','packing_unmasked_gather',
                 'packing_bounded_gather','packing_rank2_gather','packing_split_gather'):
        from .beam_packing_control_probe import make_probe
        transfer={'packing_first_dma':'first','packing_second_dma':'second','packing_gather':'gather',
                  'packing_row_copy':'row_copy','packing_positions':'positions',
                  'packing_clipped_positions':'clipped_positions','packing_unmasked_gather':'unmasked_gather',
                  'packing_bounded_gather':'bounded_gather','packing_rank2_gather':'rank2_gather',
                  'packing_split_gather':'split_gather'}.get(stage)
        return make_probe(selection=stage!='packing_control',
            guard=stage not in ('packing_control','packing_selection'),transfer=transfer,
            world_size=ranks,interpret=interpret), (
            shape(32,2048),shape(3,128),shape(1,128),shape(1))
    if stage == 'packing':
        def call(payload, intervals, error, index):
            return pallas_pack_final_chunk(payload, intervals, index,
                world_size=ranks, prior_error=error, interpret=interpret)
        return call, (shape(32,2048), shape(3,128), shape(1,128), shape(1))
    if stage == 'exchange':
        return make_final_chunk_exchange(mesh, planes=32, interpret=interpret), (
            shape(ranks,32,128), shape(ranks,2,128))
    if stage == 'receive':
        def call(snapshots, counts, error):
            return pallas_compact_final_received(snapshots, counts, error, interpret=interpret)
        return call, (shape(ranks,32,128), shape(ranks,1,128), shape(1,128))
    if stage == 'planes_to_wire':
        def call(planes):
            return (pallas_planes_to_wire(planes, interpret=interpret),)
        return call, (shape(32, 1 << (ranks*128-1).bit_length()),)
    if stage == 'composition':
        return make_final_response_chunk_call(mesh, wire_width=128, interpret=interpret), (
            shape(35,2048), shape(3,128), shape(1,128), shape(1))
    raise ValueError('unknown response isolation stage')


def save_compilation(lowered, output, report):
    import json
    report.update(compiled=False, status='compiling')
    (output/'lowered.mlir').write_text(lowered.as_text())
    (output/'probe.json').write_text(json.dumps(report, indent=2))
    executable = lowered.compile()
    (output/'compiled.hlo.txt').write_text(executable.as_text())
    report.update(compiled=True, status='compiled')
    (output/'probe.json').write_text(json.dumps(report, indent=2))


def main():
    import argparse
    import importlib.metadata
    import json
    from pathlib import Path
    import subprocess
    from .beam_response_isolation_bundle import STAGES
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=(*STAGES, _AB_STAGE), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=21)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', False)
    if args.stage == _AB_STAGE:
        if args.samples < 1 or args.warmup < 1:
            parser.error('samples and warmup must be positive')
        report = warm_response_ab(args.output, preflight=args.preflight,
                                  samples=args.samples, warmup=args.warmup)
        return int(report['status'] == 'failed')
    if args.preflight:
        parser.error('preflight is only supported for warm-response-ab')
    devices = jax.devices()
    if len(devices) != 8 or any(d.platform != 'tpu' for d in devices):
        raise RuntimeError('requires eight physical TPU devices')
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    call, local_inputs = stage_call(args.stage, mesh)
    p = jax.sharding.PartitionSpec
    # The V4 epoch index is replicated, all other inputs are per-rank.
    replicated_index = args.stage == 'composition' or args.stage.startswith('packing')
    specs = tuple(p() if replicated_index and i == len(local_inputs)-1 else p('core')
                  for i in range(len(local_inputs)))
    global_inputs = tuple(jax.ShapeDtypeStruct(
        x.shape if spec == p() else (8,)+x.shape, x.dtype,
        sharding=jax.sharding.NamedSharding(mesh, spec))
        for x, spec in zip(local_inputs, specs))
    def local(*xs):
        values = tuple(x if spec == p() else x[0] for x,spec in zip(xs,specs))
        return tuple(x[None] for x in call(*values))
    fn = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=specs,
                             out_specs=p('core'), check_vma=False))
    report = dict(stage=args.stage, compiled=False, status='lowering',
        source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        runtime={k:importlib.metadata.version(k) for k in ('jax','jaxlib','libtpu')},
        devices=[dict(id=d.id,kind=d.device_kind) for d in devices],
        input_abi=[dict(shape=x.shape,dtype=str(x.dtype),sharding=str(s))
                   for x,s in zip(global_inputs,specs)],
        scope='compile only: no execution, correctness or timings')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'probe.json').write_text(json.dumps(report, indent=2))
    save_compilation(fn.lower(*global_inputs), args.output, report)


if __name__ == '__main__':
    raise SystemExit(main())
