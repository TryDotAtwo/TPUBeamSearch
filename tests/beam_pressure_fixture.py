"""Host inputs and sharded production entry point shared by pressure tests."""
import jax
import numpy as np

from tpu_beam_search.beam_runner import StreamRoundState, make_stream_round_call


def empty_round_inputs(ranks, *, beam_size, prior=0xffffffff, initialized=0):
    def zeros(*shape):
        return np.zeros((ranks, *shape), dtype=np.uint32)

    banks = zeros(1, 8, 128)
    banks[:, :, 6] = 0xffffffff
    state = StreamRoundState(
        a=banks, b=banks.copy(), controls=zeros(1, 8, 128),
        hist_a=zeros(2, 384), hist_b=zeros(2, 384), hist_active=zeros(1, 128),
        epoch=zeros(4, 128), threshold_a=zeros(2, 128), threshold_b=zeros(2, 128),
        threshold_active=zeros(1, 128),
    )
    state.hist_active[:, 0, :2] = [1, 0]
    state.threshold_a[:, :, 0] = [prior, initialized]
    beam = zeros(2, 128)
    beam[:, 0, 0] = beam_size
    neutral = banks[:, 0].copy()
    return state, neutral.copy(), zeros(1, 128), zeros(1), beam, zeros(1), neutral


def map_stream_round(mesh, interpret, *, batch=42, receive=None, experimental_resident_collector=False):
    part = jax.sharding.PartitionSpec('core')
    state_specs = StreamRoundState(*(part,) * len(StreamRoundState._fields))
    round_ = make_stream_round_call(
        mesh, bins=259, period=2, stream3_batch_candidates=batch, recv_slot_capacity=receive,
        clean_ready_threshold=128, dirty_trigger=64, interpret=interpret,
        experimental_resident_collector=experimental_resident_collector,
    )

    def local(*inputs):
        result = round_(*jax.tree.map(lambda x: x[0], inputs))
        return jax.tree.map(lambda x: x[None], result)

    return jax.jit(jax.shard_map(
        local, mesh=mesh, in_specs=(state_specs, *(part,) * 6),
        out_specs=(state_specs, part, part), check_vma=False,
    ))
