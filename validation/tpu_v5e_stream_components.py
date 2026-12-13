"""Isolate the four-rank S3 and ordinary-S4 portions of the stream round."""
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
from tpu_beam_search.beam_external_sort import pallas_external_stream3
from tpu_beam_search.beam_remote_exchange import make_stream3_collect_call
from tpu_beam_search.beam_runner import _resident_pairs
from tpu_beam_search.beam_s4_s5_service import make_s4_service_call
from tpu_beam_search.beam_stream3 import pallas_stream3_wire_slots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=('s3', 'wire', 'collect', 'service'))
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
        prepared = stress.fresh_inputs(args.capacity, 1)
        arrivals = stress.round_words(prepared, 0)
        state, words, payload, count, beam, force, neutral = prepared
        threshold = np.full((4, 1), np.uint32(0xffffffff), dtype=np.uint32)
        if args.case in ('s3', 'wire'):
            def local(words, payload, count, threshold):
                lo, ro, lc, sc, so = pallas_external_stream3(
                    words[0], payload[0], count[0], threshold[0],
                    local_rank=None, world_size=4, interpret=False)
                if args.case == 'wire':
                    return jax.tree.map(lambda x: x[None], pallas_stream3_wire_slots(
                        ro, sc, so, local_rank=None, world_size=4, interpret=False))
                return jax.tree.map(lambda x: x[None], (lo, ro, lc, sc, so))
            inputs = (words, payload, count, threshold)
        elif args.case == 'collect':
            collect = make_stream3_collect_call(mesh, recv_slot_capacity=256, interpret=False)
            def local(a, b, control, words, payload, count, threshold, neutral):
                return jax.tree.map(lambda x: x[None], collect(a[0], b[0], control[0],
                    words[0], payload[0], count[0], threshold[0], neutral[0]))
            inputs = (state.a, state.b, state.controls, words, payload, count, threshold, neutral)
        else:
            service = make_s4_service_call(mesh, bins=259, clean_ready_threshold=args.capacity,
                dirty_trigger=args.capacity + 1, receive_reserve=256, interpret=False)
            def local(state):
                st = jax.tree.map(lambda x: x[0], state)
                return jax.tree.map(lambda x: x[None], service(_resident_pairs(st, interpret=False),
                    st.epoch, (st.threshold_a, st.threshold_b, st.threshold_active)))
            inputs = (state,)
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
        if args.case == 's3':
            lo, ro, lc, sc, so = actual
            for rank in range(4):
                local_want = arrivals[rank][(arrivals[rank][:, 7] >> 16) == rank]
                remote_want = np.concatenate([arrivals[o][(arrivals[o][:, 7] >> 16) == rank]
                                              for o in range(4) if o != rank])
                np.testing.assert_array_equal(stress.sorted_records(lo[rank, :, :int(lc[rank, 0, 0])].T),
                                              stress.sorted_records(local_want))
                np.testing.assert_array_equal(stress.sorted_records(ro[rank, :, :96].T),
                                              stress.sorted_records(remote_want))
                np.testing.assert_array_equal(sc[rank, 0, :4], [32 if o != rank else 0 for o in range(4)])
        elif args.case == 'wire':
            slots, wire_counts = actual
            np.testing.assert_array_equal(wire_counts[:, :, 0], np.full((4, 3), 32))
            for rank in range(4):
                for epoch in range(3):
                    owner = (rank + epoch + 1) % 4
                    want = arrivals[owner][(arrivals[owner][:, 7] >> 16) == rank]
                    np.testing.assert_array_equal(stress.sorted_records(slots[rank, epoch, :, :32].T),
                                                  stress.sorted_records(want))
        elif args.case == 'collect':
            a, b, controls, error = actual
            np.testing.assert_array_equal(error, 0)
            for rank in range(4):
                c = controls[rank, 0, :, 0]
                assert c[7] == 0 and c[2] + c[3] == 128
                records = np.concatenate([a[rank, 0, :, :c[2]].T, b[rank, 0, :, :c[3]].T])
                np.testing.assert_array_equal(stress.sorted_records(records), stress.sorted_records(arrivals[rank]))
        else:
            pairs, epoch, error, jobs = actual
            np.testing.assert_array_equal(error, 0)
            np.testing.assert_array_equal(jobs[0], 0)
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
