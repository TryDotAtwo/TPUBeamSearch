"""Compile actual fixed-depth components independently on four physical TPUs.

A completed stage is compile evidence only. Each stage must be a fresh process:
a native TPU compiler abort cannot prevent the other stages from being tried.
"""
import argparse
from pathlib import Path
import sys

import jax
import numpy as np

sys.path.insert(0, '/opt/tpu-beam-run/work/validation')
from tpu_v5e4_fixed_depth import BINS, MOVES, STATE_LEN, make_inputs
from tpu_beam_search.beam_candidate_round import make_candidate_round_call
from tpu_beam_search.beam_candidate_metadata import pallas_candidate_metadata
from tpu_beam_search.beam_final_depth import make_final_depth_call
from tpu_beam_search.beam_stream2 import pallas_hash_goal
from tpu_beam_search.beam_stream2_batch import pallas_stream2_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('hash', 'metadata', 's2', 'candidate', 'final'))
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    devices = jax.devices()
    if len(devices) != 4 or any(device.platform != 'tpu' for device in devices):
        raise RuntimeError('requires four physical TPU devices')
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    values = make_inputs()
    candidate, parents, generators, central, zobrist, scores, counts, depth, beam, force, neutral, final = values
    shard = jax.sharding.PartitionSpec('core')
    parent_batch, capacity = 16, 128
    parents_batch, score_batch = parents[:, :parent_batch], scores[:, 0]
    counts_batch = np.full((4, 1), parent_batch, np.uint32)
    parent_base, payload_base = np.zeros((4, 2), np.uint32), np.zeros((4, 1), np.uint32)
    if opt.stage == 'hash':
        fn = lambda *xs: pallas_hash_goal(*xs)
        inputs = (parents_batch, generators, central, zobrist, counts_batch)
    elif opt.stage == 'metadata':
        fn = lambda *xs: pallas_candidate_metadata(*xs, move_count=MOVES)
        inputs = (np.zeros((4, 4, 128), np.uint32), score_batch,
                  np.zeros((4, 1, 128), np.uint32), counts_batch, parent_base, payload_base)
    elif opt.stage == 's2':
        fn = lambda *xs: pallas_stream2_batch(*xs)
        inputs = (parents_batch, generators, central, zobrist, counts_batch,
                  score_batch, parent_base, payload_base)
    elif opt.stage == 'candidate':
        fn = make_candidate_round_call(mesh, bins=BINS, period=2**31,
            clean_ready_threshold=capacity, dirty_trigger=capacity+1,
            stop_on_found=False, stream3_batch_candidates=parent_batch*MOVES,
            recv_slot_capacity=2*parent_batch*MOVES)
        inputs = (candidate, parents_batch, generators, central, zobrist,
                  counts_batch, score_batch, parent_base, payload_base, depth, beam, force, neutral)
    else:
        fn = make_final_depth_call(mesh, state_len=STATE_LEN, move_count=MOVES,
                                   bins=BINS, return_threshold=True)
        threshold = np.full((4, 1), 0xffffffff, np.uint32)
        inputs = (candidate.streams.a, candidate.streams.b, candidate.streams.controls,
                  threshold, beam, candidate.error, parents, generators, final)
    def local(*xs):
        return jax.tree.map(lambda value: value[None], fn(*jax.tree.map(lambda value: value[0], xs)))
    specs = jax.tree.map(lambda _: shard, inputs)
    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=shard, check_vma=False))
    sharding = jax.sharding.NamedSharding(mesh, shard)
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    opt.output.write_text('lowering\n')
    lowered = call.lower(*jax.device_put(inputs, sharding))
    opt.output.write_text('compiling\n')
    executable = lowered.compile()
    opt.output.write_text('compiled\n')
    print('compiled', opt.stage, len(executable.as_text()), flush=True)


if __name__ == '__main__':
    main()
