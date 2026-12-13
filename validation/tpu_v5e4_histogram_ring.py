"""Run the existing four-rank independent oracle against the whole S3 ring."""
import jax
import numpy as np
import os

from validation import tpu_v5e4_fixed_depth as baseline
from tpu_beam_search.beam_candidate_round import CandidateRoundState
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call
from tpu_beam_search.beam_runner import StreamRoundState


original_build_args = baseline.build_args


def ring_build_args(*args, **kwargs):
    values = list(original_build_args(*args, **kwargs))
    neutral = np.zeros((baseline.RANKS, 8, 512), np.uint32)
    neutral[:, 6] = np.uint32(0xffffffff)
    values[10] = neutral
    return tuple(values)


def ring_call(mesh, parent_batch, bank_capacity, interpret):
    slots = 4
    batch = parent_batch * baseline.MOVES * slots
    part = jax.sharding.PartitionSpec('core')
    stream_specs = StreamRoundState(*(part,) * len(StreamRoundState._fields))
    candidate_specs = CandidateRoundState(stream_specs, *(part,) * 4)
    final_specs = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
    result_specs = FixedScoreDepthAttempt(candidate_specs, final_specs, *(part,) * 6)
    call = make_fixed_score_depth_call(mesh, state_len=baseline.STATE_LEN,
        move_count=baseline.MOVES, parent_batch=parent_batch, bins=baseline.BINS,
        period=2**31, clean_ready_threshold=bank_capacity, dirty_trigger=bank_capacity + 1,
        stream3_batch_candidates=batch, recv_slot_capacity=(baseline.RANKS - 1) * batch,
        experimental_ring_slots=slots, experimental_tiled_transport=True,
        experimental_pipeline_tiles=os.environ.get('TPU_TEST_PIPELINE_TILES') == '1',
        experimental_overlap_local_transport=os.environ.get('TPU_TEST_OVERLAP_LOCAL') == '1',
        experimental_independent_s2=True, experimental_scatter_histogram=True,
        experimental_live_schedule=True, experimental_depth_stop=True, interpret=interpret)

    def local(*args):
        result = call(*jax.tree.map(lambda value: value[0], args))
        return jax.tree.map(lambda value: value[None], result)

    return jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(candidate_specs, *(part,) * 10, final_specs),
        out_specs=result_specs, check_vma=False))


baseline.build_args = ring_build_args
baseline.make_call = ring_call
baseline.main()
