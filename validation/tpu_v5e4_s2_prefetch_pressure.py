"""Independent pressure oracle with a deterministic grouped score callback.

The host score table and the device callback both derive score from the first
two state bytes. This exercises actual next-depth states without rewriting the
frontier, while maintaining a large tie at the final beam cutoff.
"""
import os
import json
import sys
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from validation import tpu_v5e4_fixed_depth as baseline
from tpu_beam_search.beam_candidate_round import CandidateRoundState
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call
from tpu_beam_search.beam_runner import StreamRoundState


original_build_args = baseline.build_args


def build_args(*args, **kwargs):
    values = list(original_build_args(*args, **kwargs))
    parents, score_table = values[1], values[5].copy()
    batch = args[6] if len(args) > 6 else kwargs['parent_batch']
    counts = parents[:, :, 0].astype(np.uint32) * 5 + parents[:, :, 1].astype(np.uint32)
    if os.environ.get('TPU_TEST_SCORE_SPREAD') == '1':
        counts = sum(parents[:, :, i].astype(np.uint32) * (5 ** (2 - i)) for i in range(3))
    grouped = counts.reshape(baseline.RANKS, -1, batch)
    score_table[:, :, 0, :batch * baseline.MOVES] = np.repeat(grouped, baseline.MOVES, axis=2)
    values[5] = score_table
    neutral = np.zeros((baseline.RANKS, 8, 512), np.uint32)
    neutral[:, 6] = np.uint32(0xffffffff)
    values[10] = neutral
    return tuple(values)


def ring_call(mesh, parent_batch, bank_capacity, interpret):
    slots = 4
    ready_rings = int(os.environ.get('TPU_TEST_S2_READY_RINGS', '1'))
    inference_batch = parent_batch * slots * 2
    batches_per_group = inference_batch // parent_batch
    batch = parent_batch * baseline.MOVES * slots
    part = jax.sharding.PartitionSpec('core')
    stream_specs = StreamRoundState(*(part,) * len(StreamRoundState._fields))
    candidate_specs = CandidateRoundState(stream_specs, *(part,) * 4)
    final_specs = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
    result_specs = FixedScoreDepthAttempt(candidate_specs, final_specs, *(part,) * 6)

    def score(chunk, generators, unused):
        scores = chunk[:, 0].astype(jnp.uint32) * 5 + chunk[:, 1].astype(jnp.uint32)
        if os.environ.get('TPU_TEST_SCORE_SPREAD') == '1':
            scores = sum(chunk[:, i].astype(jnp.uint32) * (5 ** (2 - i)) for i in range(3))
        scores = jnp.repeat(scores, baseline.MOVES).reshape((batches_per_group, -1))
        scores = jnp.pad(scores, ((0, 0), (0, baseline.WIDTH - scores.shape[1])))
        return scores[:, None, :]

    call = make_fixed_score_depth_call(mesh, state_len=baseline.STATE_LEN,
        move_count=baseline.MOVES, parent_batch=parent_batch, bins=baseline.BINS,
        period=2**31, clean_ready_threshold=bank_capacity, dirty_trigger=bank_capacity + 1,
        stream3_batch_candidates=batch, recv_slot_capacity=(baseline.RANKS - 1) * batch,
        score_batch_fn=score, inference_batch=inference_batch, stop_on_found=True,
        experimental_ring_slots=slots, experimental_tiled_transport=True,
        experimental_pipeline_tiles=True, experimental_split_peer_transport=True,
        experimental_prefetch_score_groups=True,
        experimental_split_peer_score_overlap=True,
        experimental_split_peer_s2_overlap=os.environ.get('TPU_TEST_S2_OVERLAP') == '1',
        experimental_s2_ready_rings=ready_rings,
        experimental_independent_s2=True, experimental_scatter_histogram=True,
        experimental_live_schedule=True, experimental_depth_stop=True,
        experimental_bounded_live_loop=os.environ.get('TPU_TEST_BOUNDED_LIVE') == '1',
        interpret=interpret)

    def local(*args):
        result = call(*jax.tree.map(lambda value: value[0], args))
        return jax.tree.map(lambda value: value[None], result)

    return jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(candidate_specs, *(part,) * 10, final_specs),
        out_specs=result_specs, check_vma=False))


baseline.build_args = build_args
baseline.make_call = ring_call
original_check_success = baseline.check_success

def debug_check(attempt, *args, **kwargs):
    for name, value in (("candidate_error", attempt.candidates.error),
                        ("candidate_stop", attempt.candidates.stop),
                        ("final_error", attempt.final.error),
                        ("response_error", attempt.response_error),
                        ("history_error", attempt.history_error)):
        print("DIAGNOSTIC", name, np.asarray(value)[:, 0, 0].tolist(), flush=True)
    print("DIAGNOSTIC controls", np.asarray(attempt.candidates.streams.controls)[:, 0, :, 0].tolist(), flush=True)
    return original_check_success(attempt, *args, **kwargs)

baseline.check_success = debug_check
if __name__ == '__main__':
    baseline.main()
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    report = json.loads(output.read_text(encoding='utf-8'))
    report['split_peer_s2_overlap'] = os.environ.get('TPU_TEST_S2_OVERLAP') == '1'
    report['s2_ready_rings'] = int(os.environ.get('TPU_TEST_S2_READY_RINGS', '1'))
    report['wrapper_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    tmp = output.with_name(output.name + '.wrapper-tmp')
    tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, output)
