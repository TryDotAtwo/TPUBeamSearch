"""Run physical-TPU pressure components in separate crash-isolated processes."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
import tpu_v5e_pressure_stress as stress
from tpu_beam_search.beam_pressure import _make_physical_flush, make_pressure_service_call
from tpu_beam_search.beam_round_reservation import make_round_reservation_call
from tpu_beam_search.beam_runner import StreamRoundState, _bank_arrays, _resident_pairs
from tpu_beam_search.beam_s4_s5_service import _pack_histograms
from tpu_beam_search.beam_s4_histogram import pallas_score_histogram
from tpu_beam_search.beam_s5_request import make_s5_request_call


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=('request', 'histogram', 'flush', 'pressure', 'reservation'))
    parser.add_argument('--capacity', type=int, default=8192)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    n = args.capacity
    stress.RANKS, stress.PER_OWNER = 4, 32
    report = {'case': args.case, 'capacity': n, 'status': 'starting',
              'script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                for p in sorted((ROOT / 'src').rglob('*.py'))}}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_name(args.output.name + '.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temp.replace(args.output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if len(devices) != 4 or len({d.id for d in devices}) != 4:
            raise RuntimeError(f'expected four physical devices: {devices}')
        report['devices'] = [str(d) for d in devices]
        report['jax'] = jax.__version__
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)

        if args.case == 'request':
            request = np.zeros((4, 1, 128), np.uint32)
            request[:, 0, :4] = [[0, 1, 0, 0], [1, 0, 1, 0], [2, 0, 0, 0], [0, 0, 0, 1]]
            exchange = make_s5_request_call(mesh, lanes=4, interpret=False)
            def local(value):
                return exchange(value[0])[None]
            inputs = (request,)
        elif args.case == 'histogram':
            words = np.zeros((4, 8, n), np.uint32)
            for rank in range(4):
                words[rank, 6] = (np.arange(n, dtype=np.uint32) * 71 + rank * 29) % 400
                words[rank, 6, ::79] = np.uint32(0xffffffff)
            counts = np.asarray([[0], [n], [n - 3], [n // 2 + 1]], np.uint32)
            def local(value, count):
                return pallas_score_histogram(value[0], count[0], bins=259, interpret=False)[None]
            inputs = (words, counts)
        else:
            prepared, expected, cutoff, _ = stress.compressible_case(n)
            state, _, _, count, beam, force, _ = prepared
            count[:, 0] = 128
            flush = _make_physical_flush(bins=259, interpret=False)
            pressure = make_pressure_service_call(mesh, bins=259, interpret=False)
            reserve = make_round_reservation_call(mesh, bins=259, period=2**31,
                                                 batch=128, receive=256, interpret=False)
            def local(state, beam, force, count):
                state = jax.tree.map(lambda x: x[0], state)
                beam, force, count = beam[0], force[0], count[0]
                pairs = _resident_pairs(state, interpret=False)
                slots = (state.threshold_a, state.threshold_b, state.threshold_active)
                if args.case == 'flush':
                    pairs, epoch = flush(pairs, state.epoch, slots)
                    error = jnp.zeros((1, 128), jnp.uint32)
                elif args.case == 'pressure':
                    pairs, epoch, slots, error = pressure(pairs, state.epoch, slots, beam)
                else:
                    pairs, epoch, slots, error = reserve(pairs, state.epoch, slots, beam, force, count)
                ha, hb, active = _pack_histograms(pairs, interpret=False)
                out = StreamRoundState(*_bank_arrays(pairs, interpret=False),
                                       ha, hb, active, epoch, *slots)
                return jax.tree.map(lambda x: x[None], (out, error))
            inputs = (state, beam, force, count)

        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * len(inputs),
                                       out_specs=part, check_vma=False))
        placed = jax.device_put(inputs, sharding)
        report['status'] = 'compiling'
        save()
        started = time.perf_counter()
        executable = mapped.lower(*placed).compile()
        report['compile_seconds'] = time.perf_counter() - started
        report['status'] = 'executing'
        save()
        started = time.perf_counter()
        actual = jax.device_get(executable(*placed))
        report['execute_seconds'] = time.perf_counter() - started
        if args.case == 'request':
            want = np.zeros((4, 1, 128), np.uint32)
            want[:, 0, :4] = [2, 1, 1, 1]
            np.testing.assert_array_equal(actual, want)
        elif args.case == 'histogram':
            want = np.zeros((4, 1, 384), np.uint32)
            for rank in range(4):
                score = words[rank, 6, :int(counts[rank, 0])]
                want[rank, 0, :259] = np.bincount(score[score < 259], minlength=259)
            np.testing.assert_array_equal(actual, want)
            report['checked_counts'] = counts[:, 0].tolist()
        elif args.case == 'flush':
            out, error = actual
            np.testing.assert_array_equal(error, 0)
            for rank in range(4):
                control = out.controls[rank, 0, :, 0]
                np.testing.assert_array_equal(control[:4], [n // 4, n // 4, 0, 0])
                for bank_index, bank in enumerate((out.a, out.b)):
                    before = (state.a, state.b)[bank_index][rank, 0, :, :n // 4].T
                    after = bank[rank, 0, :, :n // 4].T
                    np.testing.assert_array_equal(stress.sorted_records(after), stress.sorted_records(before))
                    which = int(out.hist_active[rank, 0, bank_index])
                    hist = (out.hist_a, out.hist_b)[which][rank, bank_index]
                    np.testing.assert_array_equal(hist, np.bincount(after[:, 6], minlength=384))
        else:
            out, error = actual
            stress.check_round(out, error, expected, cutoff, n)
            report['checked_cutoff'] = cutoff
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
