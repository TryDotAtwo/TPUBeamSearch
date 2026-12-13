"""Compare production packed S3 peer waves on eight v5e ranks."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from traceback import format_exc

import numpy as np


RANKS, CAPACITY, TILE, WORDS = 8, 8192, 128, 8
PEERS = RANKS - 1
CASES = {
    'edge': (0, 1, 127, 128, 129, 769, 6145),
    'dense': (736, 830, 910, 964, 1033, 1090, 1157),
}


def rounded(count):
    return (count + TILE - 1) // TILE * TILE


def payload_words(case_tag, source, receiver, width):
    # Include independently distinguishable bytes in all eight planes, live
    # lanes and sender-side padding. Remote writes to a wrong interval differ.
    route = (case_tag << 30) | (receiver << 27) | (source << 24)
    planes = np.arange(1, WORDS + 1, dtype=np.uint32)[:, None] << 16
    return np.uint32(route) | planes | np.arange(width, dtype=np.uint32)


def count_row(source, epoch, count):
    words = (np.uint32(0xa0000000 | (source << 16) | (epoch << 8))
             | np.arange(TILE, dtype=np.uint32))
    words[0] = count
    return words


def build_case(name):
    case_tag = list(CASES).index(name) + 1
    values = np.asarray(CASES[name], np.uint32)
    amounts = np.stack([np.roll(values, 3 * rank) for rank in range(RANKS)])
    controls = np.zeros((RANKS, PEERS, TILE), np.uint32)
    counts = np.zeros_like(controls)
    neutral = np.zeros((RANKS, WORDS, CAPACITY), np.uint32)
    neutral[:, 6] = np.uint32(0xffffffff)
    payload = np.full((RANKS, WORDS, CAPACITY + PEERS * TILE), 0xdecafbad, np.uint32)
    for source in range(RANKS):
        cursor = 0
        for epoch, count in enumerate(amounts[source]):
            receiver = (source + epoch + 1) % RANKS
            width = rounded(int(count))
            controls[source, epoch, :2] = count, cursor
            counts[source, epoch] = count_row(source, epoch, int(count))
            payload[source, :, cursor:cursor + width] = payload_words(case_tag, source, receiver, width)
            cursor += width
        if cursor > payload.shape[-1] or int(amounts[source].sum()) > CAPACITY:
            raise ValueError(f'{name} does not fit the production packed-source ABI')
    return case_tag, amounts, (controls, payload, counts, neutral)


def expected_counts(amounts):
    expected = np.empty((RANKS, PEERS, TILE), np.uint32)
    for receiver in range(RANKS):
        sources = [source for source in range(RANKS) if source != receiver]
        for slot, source in enumerate(sources):
            epoch = (receiver - source - 1) % RANKS
            expected[receiver, slot] = count_row(source, epoch, int(amounts[source, epoch]))
    return expected


def check_snapshots(case_tag, amounts, snapshots, counts):
    expected = expected_counts(amounts)
    np.testing.assert_array_equal(counts, expected)
    for receiver in range(RANKS):
        sources = [source for source in range(RANKS) if source != receiver]
        for slot, source in enumerate(sources):
            width = rounded(int(expected[receiver, slot, 0]))
            np.testing.assert_array_equal(snapshots[receiver, slot, :, :width],
                                          payload_words(case_tag, source, receiver, width))


def expected_signatures(case_tag, amounts, repeats):
    counts = expected_counts(amounts)
    signatures = []
    for receiver in range(RANKS):
        sources = [source for source in range(RANKS) if source != receiver]
        signature = 0
        for iteration in range(repeats):
            slot = (iteration + receiver) % PEERS
            source = sources[slot]
            send_epoch = (receiver - source - 1) % RANKS
            count = int(counts[receiver, slot, 0])
            tag = int(counts[receiver, slot, 2]) + (iteration + 1 if send_epoch == 0 else 0)
            plane = (iteration + receiver) % WORDS
            last_word = (0 if count == 0 else
                         int(payload_words(case_tag, source, receiver, 1)[plane, 0]) | (count - 1))
            signature = (signature + tag + count + last_word) & 0xffffffff
        signatures.append(signature)
    return np.asarray(signatures, np.uint32)


def compile_call(call, *args):
    started = perf_counter()
    lowered = call.lower(*args)
    lowered_at = perf_counter()
    executable = lowered.compile()
    compiled_at = perf_counter()
    analysis = executable.memory_analysis()
    fields = ('argument_size_in_bytes', 'output_size_in_bytes', 'alias_size_in_bytes',
              'temp_size_in_bytes', 'generated_code_size_in_bytes')
    memory = {name: getattr(analysis, name, None) for name in fields}
    return executable, {'lower_s': lowered_at - started, 'compile_s': compiled_at - lowered_at,
                        'compiled_memory_bytes': memory}


def wave_programs(mesh, size, interpret):
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from tpu_beam_search.beam_remote_exchange import make_variable_exchange_call

    # Eight-rank production defaults to one peer. Keep that executable as
    # the control, including its legacy semaphore-slot selection.
    exchange = make_variable_exchange_call(
        mesh, capacity=CAPACITY, direct_snapshots=True, packed_source=True,
        clear_snapshot_tail=False, peer_batch_size=None if size == 1 else size,
        interpret=interpret)
    ranked = P('core')

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(ranked,) * 4,
                   out_specs=(ranked, ranked), check_vma=False)
    def once(control, payload, counts, neutral):
        snapshots, received = exchange(control[0], payload[0], counts[0], neutral[0])
        return snapshots[None], received[None]

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(ranked,) * 4 + (P(),), out_specs=ranked, check_vma=False)
    def repeat(control, payload, counts, neutral, repeats):
        rank = lax.axis_index('core')

        def epoch(iteration, signature):
            # A real, distinct control word makes each DMA iteration observable.
            tagged = counts[0].at[0, 2].add((iteration + 1).astype(jnp.uint32))
            snapshots, received = exchange(control[0], payload[0], tagged, neutral[0])
            slot = (iteration + rank) % PEERS
            live = received[slot, 0]
            word = lax.cond(live != 0,
                            lambda: snapshots[slot, (iteration + rank) % WORDS,
                                              live.astype(jnp.int32) - 1],
                            lambda: jnp.uint32(0))
            return signature + received[slot, 2] + live + word

        return lax.fori_loop(0, repeats, epoch, jnp.uint32(0))[None]

    return once, repeat


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def optional_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def run(args, report):
    cases = {name: build_case(name) for name in CASES}
    report['fixtures'] = {name: {'send_counts_by_source_and_peer_offset': amounts.tolist(),
        'aggregate_live_payload_bytes': int(amounts.sum()) * WORDS * 4,
        'aggregate_tile_rounded_payload_bytes': int(rounded(amounts).sum()) * WORDS * 4,
        'count_control_payload_bytes': RANKS * PEERS * TILE * 4,
        'expected_loop_signature': expected_signatures(tag, amounts, args.repeats).tolist(),
    } for name, (tag, amounts, _) in cases.items()}
    if args.preflight:
        report['status'] = 'fixture_preflight_passed'
        return

    import jax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devices = jax.local_devices(backend=args.backend)
    if len(devices) != RANKS or (args.backend == 'tpu' and any(
            d.device_kind not in ('TPU v5 lite', 'TPU v5e') for d in devices)):
        raise ValueError(f'expected eight local {args.backend} v5e ranks, found {devices}')
    mesh = Mesh(np.asarray(devices), ('core',))
    sharding = NamedSharding(mesh, P('core'))
    staged = {name: tuple(jax.device_put(x, sharding) for x in inputs)
              for name, (_, _, inputs) in cases.items()}
    repeats = jax.device_put(np.int32(args.repeats), NamedSharding(mesh, P()))
    jax.block_until_ready((staged, repeats))
    report.update(devices=[{'id': d.id, 'kind': d.device_kind, 'coords': getattr(d, 'coords', None)}
                           for d in devices], jax=jax.__version__,
                  jaxlib=version('jaxlib'), libtpu=optional_version('libtpu'))
    interpret = (pltpu.InterpretParams(detect_races=True, dma_execution_mode='eager')
                 if args.backend == 'cpu' else False)
    for size in args.peer_batch_size or (1, 2, 4):
        wave = {'peer_batch_size_option': None if size == 1 else size,
                'wave_count': (PEERS + size - 1) // size,
                'count_staging_vmem_bytes_per_rank': max(2, size) * TILE * 4,
                'cases': {}}
        report['waves'][str(size)] = wave
        print(json.dumps({'event': 'compile_wave', 'wave_size': size}), flush=True)
        save(args.output, report)
        once, repeat = wave_programs(mesh, size, interpret)
        template = staged['dense']
        exact, wave['correctness_compilation'] = compile_call(once, *template)
        loop, wave['timing_compilation'] = compile_call(repeat, *template, repeats)
        for name, (case_tag, amounts, _) in cases.items():
            inputs = staged[name]
            for _ in range(2):
                check_snapshots(case_tag, amounts, *jax.device_get(exact(*inputs)))
            expected = expected_signatures(case_tag, amounts, args.repeats)
            np.testing.assert_array_equal(np.asarray(loop(*inputs, repeats)), expected)
            samples = []
            for _ in range(args.samples):
                started = perf_counter()
                signature = loop(*inputs, repeats)
                signature.block_until_ready()
                samples.append((perf_counter() - started) / args.repeats)
                np.testing.assert_array_equal(np.asarray(signature), expected)
            wave['cases'][name] = {'seconds_per_exchange': samples,
                                   'median_seconds_per_exchange': median(samples),
                                   'exact_counts_and_rounded_snapshot_words': True,
                                   'verified_loop_signature': expected.tolist()}
        print(json.dumps({'wave_size': size, **wave}), flush=True)
        save(args.output, report)
    report['status'] = 'passed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('tpu', 'cpu'), default='tpu')
    parser.add_argument('--peer-batch-size', type=int, choices=(1, 2, 4), action='append')
    parser.add_argument('--repeats', type=int, default=128)
    parser.add_argument('--samples', type=int, default=7)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1 or args.samples < 1:
        parser.error('repeats and samples must be positive')
    report = {'status': 'running', 'backend': args.backend, 'capacity': CAPACITY,
              'repeats': args.repeats, 'waves': {},
              'scope': ('Production packed S3 exchange including count DMA and peer ready/ACK, '
                        'using prestaged inputs, two exact calls per wave and a checked repeat loop. '
                        'Snapshot bytes after the last rounded receive tile are undefined. '
                        'Payload sizes exclude semaphore traffic and interconnect hop multiplicity. '
                        'Timing includes loop/checksum overhead, excludes compilation and D2H.')}
    try:
        run(args, report)
    except Exception:
        report.update(status='failed', error=format_exc())
    save(args.output, report)
    print(json.dumps({'status': report['status'], 'output': str(args.output),
                      **({'error': report['error']} if 'error' in report else {})}), flush=True)
    return 0 if report['status'] in {'passed', 'fixture_preflight_passed'} else 1


if __name__ == '__main__':
    raise SystemExit(main())
