"""Compare early stop and whole-depth selection on four physical v5e chips."""
from __future__ import annotations

from importlib.metadata import version
import json
import time

import jax
import numpy as np

from validation import tpu_v5e4_fixed_depth as fixture
from tpu_beam_search.beam_candidate_round import CandidateRoundState
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call
from tpu_beam_search.beam_history import RankHistoryStore
from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
from tpu_beam_search.beam_runner import StreamRoundState
from tpu_beam_search.beam_search_api import _select_replayed_solution


def main():
    devices = jax.local_devices(backend='tpu')
    if (jax.process_count() != 1 or len(devices) != 4 or len({d.id for d in devices}) != 4
            or any(d.device_kind.lower() not in ('tpu v5 lite', 'tpu v5e') for d in devices)):
        raise RuntimeError(f'expected four local TPU v5e chips: {devices}')
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    sharding = jax.sharding.NamedSharding(mesh, part)
    values = list(fixture.make_inputs(parent_capacity=16, parent_batch=1,
                                      bank_capacity=128, beam_width=8))
    values[2][:, 0, :5] = [0, 1, 2, 4, 3]
    values[2][:, 1, :5] = [1, 2, 0, 3, 4]
    central, generators, zobrist = values[3][0], values[2][0], values[4][0]
    parents = np.stack((central[generators[1]], central[generators[1]][generators[1]]))
    values[1][:] = 0
    values[1][0, :2] = parents
    values[5][:] = 0
    values[6][:] = 0
    values[6][0, 0] = 2
    neighborhood = prepare_k1_neighborhood(central, generators, zobrist,
        state_len=fixture.STATE_LEN, radius=1, max_entries=16, bucket_count=8)
    k1 = np.broadcast_to(neighborhood.table.words, (4, *neighborhood.table.words.shape)).copy()
    state_specs = CandidateRoundState(StreamRoundState(*(part,) * len(StreamRoundState._fields)),
                                      *(part,) * 4)
    final_specs = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    report = {'status': 'running', 'events': [], 'jax': jax.__version__,
              'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
              'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
    for name, slots, depth_stop in [('early', None, False), ('depth', None, True),
                                    ('ring_one', 1, True), ('ring_two', 2, True)]:
        logical_batch = 2 * (slots or 1)
        neutral_capacity = 128 * (slots or 1)
        values[10] = np.zeros((4, 8, neutral_capacity), np.uint32)
        values[10][:, 6] = np.uint32(0xffffffff)
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2,
            parent_batch=1, bins=fixture.BINS, period=2**31,
            clean_ready_threshold=128, dirty_trigger=129,
            stream3_batch_candidates=logical_batch, recv_slot_capacity=3 * logical_batch,
            stop_on_found=True, experimental_depth_stop=depth_stop,
            experimental_live_schedule=True, experimental_ring_slots=slots,
            experimental_tiled_transport=slots is not None)

        def local(*args):
            body = jax.tree.map(lambda x: x[0], args)
            result = run(*body[:-1], k1_table=body[-1], bucket_count=8)
            return jax.tree.map(lambda x: x[None], result)

        call = jax.jit(jax.shard_map(local, mesh=mesh,
            in_specs=(state_specs, *(part,) * 10, final_specs, part),
            out_specs=result_specs, check_vma=False))
        start = time.perf_counter()
        attempt = jax.device_get(call(*jax.device_put((*values, k1), sharding)))
        assert not np.asarray(attempt.candidates.error).any()
        assert np.all(np.asarray(attempt.candidates.stop)[:, 0, 0] == 1)
        records, controls = attempt.candidates.solved, attempt.candidates.solved_control
        solution = _select_replayed_solution(records, controls, depth=1,
            history=RankHistoryStore(world_size=4), initial_parents=values[1],
            initial_counts=(2, 0, 0, 0), generators=generators, central=central,
            zobrist=zobrist, neighborhood=neighborhood, suffixes=None)
        count = int(controls[0, 0, 0])
        assert (len(solution.moves), solution.origin_parent, count) == (
            (2, 0, 1) if name == 'early' else (1, 1, 2))
        report['events'].append({'mode': name, 'solution_moves': list(solution.moves),
            'origin_parent': solution.origin_parent, 'solution_records': count,
            'seconds_including_compilation': time.perf_counter() - start})
        print(json.dumps(report), flush=True)
    report['status'] = 'passed'
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
