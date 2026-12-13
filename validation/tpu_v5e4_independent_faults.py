"""Compare real four-rank ring admission under hits and mid-ring faults."""
from hashlib import sha256
import json
from pathlib import Path
import traceback

import jax
import numpy as np

from validation import tpu_v5e4_fixed_depth as baseline  # adds tests/ to sys.path
from tpu_beam_search.beam_candidate_round import CandidateRoundState
from tpu_beam_search.beam_ring_candidate import make_ring_candidate_round_call
from tpu_beam_search.beam_runner import StreamRoundState


def main():
    root = Path(__file__).resolve().parents[1]
    output = Path('/opt/tpu-beam-run/results/independent-r1-faults.json')
    if output.exists():
        raise FileExistsError(output)
    report = {'status': 'initializing', 'scope': 'one S2/solved/S3 ring, four physical v5e ranks',
              'source_sha256': {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
                  for path in [Path(__file__).resolve(), root / 'src/tpu_beam_search/beam_ring_candidate.py']},
              'cases': []}
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4 or len(set(devices)) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four local v5e chips')
        report['devices'] = [{'id': d.id, 'kind': d.device_kind} for d in devices]
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        def zeros(*shape):
            return np.zeros((4, *shape), dtype=np.uint32)
        banks = zeros(1, 8, 128)
        banks[:, :, 6] = np.uint32(0xffffffff)
        streams = StreamRoundState(a=banks, b=banks.copy(), controls=zeros(1, 8, 128),
            hist_a=zeros(2, 384), hist_b=zeros(2, 384), hist_active=zeros(1, 128),
            epoch=zeros(4, 128), threshold_a=zeros(2, 128), threshold_b=zeros(2, 128),
            threshold_active=zeros(1, 128))
        streams.hist_active[:, 0, :2] = [1, 0]
        streams.threshold_a[:, :, 0] = [np.uint32(0xffffffff), 0]
        beam, force = zeros(2, 128), zeros(1)
        beam[:, 0, 0] = 16
        state = CandidateRoundState(streams, np.zeros((4, 10, 128), np.uint32),
            np.zeros((4, 4, 128), np.uint32), np.zeros((4, 1, 128), np.uint32),
            np.zeros((4, 1, 128), np.uint32))
        spec = jax.tree.map(lambda _: part, state)
        generators = np.tile(np.arange(128, dtype=np.int32), (2, 1))
        generators[0, :5] = [0, 1, 2, 4, 3]
        generators[1, :5] = [1, 2, 0, 3, 4]
        central = np.zeros(128, np.uint8)
        central[:120] = np.arange(120) % 5
        zobrist = np.random.default_rng(4388).integers(0, 1 << 32, (4, 128 * 5), np.uint32)
        zobrist[:, 120 * 5:] = 0
        parent = central[generators[0]]
        parents = np.broadcast_to(parent, (4, 2, 1, 128)).copy()
        generators = np.broadcast_to(generators, (4, *generators.shape)).copy()
        central = np.broadcast_to(central, (4, 128)).copy()
        zobrist = np.broadcast_to(zobrist, (4, *zobrist.shape)).copy()
        counts = np.zeros((4, 1, 128), np.uint32)
        counts[0, 0, :2] = 1  # rank 0 has two solved hits; three ranks are empty
        scores = np.zeros((4, 2, 1, 128), np.uint32)
        bases = np.zeros((4, 2, 2), np.uint32)
        bases[:, 1, 0] = 1
        depth = np.ones((4, 1), np.uint32)
        neutral = np.zeros((4, 8, 256), np.uint32)
        neutral[:, 6] = np.uint32(0xffffffff)

        def make_call(independent):
            round_ = make_ring_candidate_round_call(mesh, parent_batch=1, move_count=2,
                slot_count=2, bins=259, period=2, clean_ready_threshold=128,
                dirty_trigger=129, recv_slot_capacity=6, stop_on_found=True,
                experimental_independent_s2=independent)
            def local(*args):
                result = round_(*jax.tree.map(lambda x: x[0], args))
                return jax.tree.map(lambda x: x[None], result)
            return jax.jit(jax.shard_map(local, mesh=mesh,
                in_specs=(spec, *(part,) * 11), out_specs=(spec, part), check_vma=False))

        serial, independent = make_call(False), make_call(True)
        for case in ('solved_two_slots', 'invalid_first_slot', 'invalid_second_slot', 'prior_error'):
            case_counts = counts.copy()
            case_state = state
            if case == 'invalid_first_slot':
                case_counts[0, 0, 0] = 2
            elif case == 'invalid_second_slot':
                case_counts[0, 0, 1] = 2
            elif case == 'prior_error':
                case_state = state._replace(error=state.error.copy())
                case_state.error[2, 0, 0] = 1
            args = (case_state, parents, generators, central, zobrist, case_counts,
                    scores, bases, depth, beam, force, neutral)
            expected, actual = jax.device_get(serial(*args)), jax.device_get(independent(*args))
            for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
                np.testing.assert_array_equal(left, right)
            result, jobs = actual
            if case == 'solved_two_slots':
                np.testing.assert_array_equal(result.error[:, 0, 0], 0)
                np.testing.assert_array_equal(result.stop[:, 0, 0], 1)
                np.testing.assert_array_equal(result.solved_control[:, 0, 0], [2, 0, 0, 0])
                assert not jobs.any()
            else:
                np.testing.assert_array_equal(result.error[:, 0, 0], 1)
                np.testing.assert_array_equal(result.streams.a, state.streams.a)
                np.testing.assert_array_equal(result.streams.b, state.streams.b)
            report['cases'].append({'case': case, 'input_sha256': baseline.input_digest(args),
                'error': result.error[:, 0, 0].astype(int).tolist(),
                'solved_attempts': result.solved_control[:, 0, 0].astype(int).tolist()})
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
