"""Isolate transport and admission kernels on a real four-chip TPU mesh."""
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
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'validation')]
import tpu_v5e_pressure_stress as stress
from tpu_beam_search.beam_collector import pallas_collect
from tpu_beam_search.beam_external_sort import pallas_external_stream3
from tpu_beam_search.beam_receive_batch import pallas_compact_received
from tpu_beam_search.beam_remote_exchange import _make_collector_transport, _make_payload_exchange
from tpu_beam_search.beam_stream3 import pallas_stream3_send_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=('sendcheck', 'append', 'receive', 'preflight', 'payload'))
    parser.add_argument('--capacity', type=int, default=8192)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    stress.RANKS, stress.PER_OWNER = 4, 32
    report = {'case': args.case, 'capacity': args.capacity, 'status': 'starting',
              'script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                for p in sorted((ROOT / 'src').rglob('*.py'))}}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(args.output.name + '.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(args.output)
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
        prepared = stress.fresh_inputs(args.capacity, 1)
        arrivals = stress.round_words(prepared, 0)
        state, words, payload, count, beam, force, neutral = prepared
        threshold = np.full((4, 1), np.uint32(0xffffffff), dtype=np.uint32)
        counts = np.zeros((4, 3, 128), np.uint32)
        counts[:, :, 0] = 32
        if args.case == 'sendcheck':
            def local(words, payload, count, threshold):
                _, _, _, sc, so = pallas_external_stream3(words[0], payload[0], count[0], threshold[0],
                    local_rank=None, world_size=4, interpret=False)
                return pallas_stream3_send_error(sc, so, local_rank=None, world_size=4,
                                                capacity=128, interpret=False)[None]
            inputs = (words, payload, count, threshold)
        elif args.case == 'append':
            n = np.zeros((4, 1, 128), np.uint32)
            n[:, 0, 0] = 128
            def local(a, b, control, words, count):
                return jax.tree.map(lambda x: x[None],
                    pallas_collect(a[0], b[0], words[0], control[0], count[0], interpret=False))
            inputs = (state.a, state.b, state.controls, words, n)
        elif args.case == 'preflight':
            prepare, _ = _make_collector_transport(mesh, 128, 256, False)
            def local(control, counts, count):
                return jax.tree.map(lambda x: x[None], prepare(control[0], counts[0], count[0]))
            inputs = (state.controls, counts, count)
        else:
            snapshots = np.zeros((4, 3, 8, 128), np.uint32)
            snapshots[:, :, 6, :] = np.uint32(0xffffffff)
            ranks = np.zeros((4, 1, 128), np.uint32)
            for receiver in range(4):
                ranks[receiver, 0, 0] = receiver
                for epoch in range(3):
                    sender = (receiver - epoch - 1) % 4
                    rows = arrivals[receiver][(arrivals[receiver][:, 7] >> 16) == sender]
                    snapshots[receiver, epoch, :, :32] = rows.T
            if args.case == 'receive':
                def local(snapshots, counts, ranks):
                    return jax.tree.map(lambda x: x[None],
                        pallas_compact_received(snapshots[0], counts[0], ranks[0], interpret=False))
                inputs = (snapshots, counts, ranks)
            else:
                wire = np.zeros_like(snapshots)
                wire[:, :, 6, :] = np.uint32(0xffffffff)
                for sender in range(4):
                    for epoch in range(3):
                        receiver = (sender + epoch + 1) % 4
                        rows = arrivals[receiver][(arrivals[receiver][:, 7] >> 16) == sender]
                        wire[sender, epoch, :, :32] = rows.T
                exchange = _make_payload_exchange(mesh, 128, False)
                def local(counts, wire, neutral):
                    return exchange(counts[0], counts[0], wire[0], neutral[0])[None]
                inputs = (counts, wire, neutral)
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
        if args.case == 'sendcheck':
            np.testing.assert_array_equal(actual, 0)
        elif args.case == 'append':
            a, b, controls, error = actual
            np.testing.assert_array_equal(error, 0)
            for rank in range(4):
                c = controls[rank, 0, :, 0]
                assert c[7] == 0 and c[2] + c[3] == 128
                rows = np.concatenate((a[rank, 0, :, :c[2]].T, b[rank, 0, :, :c[3]].T))
                np.testing.assert_array_equal(stress.sorted_records(rows), stress.sorted_records(words[rank].T))
        elif args.case == 'preflight':
            control, send, recv = actual
            np.testing.assert_array_equal(control, state.controls)
            np.testing.assert_array_equal(send, counts)
            np.testing.assert_array_equal(recv, counts)
        elif args.case == 'receive':
            packed, total = actual
            np.testing.assert_array_equal(total[:, 0, 0], 96)
            for receiver in range(4):
                want = arrivals[receiver][(arrivals[receiver][:, 7] >> 16) != receiver]
                np.testing.assert_array_equal(stress.sorted_records(packed[receiver, :, :96].T), stress.sorted_records(want))
        else:
            for receiver in range(4):
                for epoch in range(3):
                    np.testing.assert_array_equal(actual[receiver, 2 + epoch, :, :32],
                                                  snapshots[receiver, epoch, :, :32])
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
