"""Uniform request/history epoch loop over private final materialization arenas."""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.layout import Layout, with_layout_constraint

from .beam_final_epoch_schedule import make_final_epoch_schedule
from .beam_final_materialization_round import (
    make_final_materialization_round,
    use_indexed_final_rows,
)
from .beam_final_materialize import (
    invalid_local_birth_history,
    pallas_materialize_history_local_final,
    supports_tiled_final_parent,
)
from .beam_final_streaming_agreement import make_final_streaming_agreement


def make_final_materialization_epochs(mesh, *, state_len, move_count,
                                      request_capacity, history_capacity,
                                      chunk_width=128,direct_local=False,
                                      history_from_requests=False,interpret=False):
    """Drain both paired streams and check coverage before host publication.

    All ranks derive the same bounded epoch count and execute the same number
    of collective rounds. Outputs remain private. The caller must await these
    arrays and perform atomic publication using the common error result.
    """
    schedule = make_final_epoch_schedule(mesh,
        request_capacity=request_capacity, history_capacity=history_capacity,
        chunk_width=chunk_width,
        interpret=interpret)
    round_call = make_final_materialization_round(mesh, state_len=state_len,
        move_count=move_count,chunk_width=chunk_width,direct_local=direct_local,
        history_from_requests=history_from_requests,interpret=interpret)
    finish = make_final_streaming_agreement(mesh,joint_coverage=history_from_requests,
                                           interpret=interpret)
    def merge_prior(a,b,out):
        bad=(a[0,0]!=0)|(b[0,0]!=0)
        out[...] = jnp.where(jnp.arange(128)[None,:]==0,
                             bad.astype(jnp.uint32),jnp.uint32(0))
    merge_call=pl.pallas_call(merge_prior,
        out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
        interpret=interpret,name='beam_final_epochs_prior_error')

    def call(state, parents, generators, prepared, target_counts, local_target_count):
        requests, request_intervals, history, history_intervals, plan_error = prepared
        if (requests.shape[1] != request_capacity
                or (not history_from_requests and
                    (history is None or history.shape[1] != history_capacity))):
            raise ValueError('prepared exchange capacity mismatch')
        if local_target_count.shape != (1,) or local_target_count.dtype != jnp.uint32:
            raise ValueError('local target count must be uint32 [1]')
        # The deferred local writer uses the layout with two bits per rank.
        deferred = (mesh.size <= 4 and direct_local and history_from_requests
                    and not use_indexed_final_rows(state.frontier.shape[0], direct_local=direct_local,
                                                   history_from_requests=history_from_requests)
                    and state.history.shape[1] == 1
                    and state.history.shape[0] * 128 == state.frontier.shape[0]
                    and supports_tiled_final_parent(parents.shape[1])
                    and 0 < state_len <= state.frontier.shape[1] <= parents.shape[1]
                    and state.frontier.shape[1] % 16 == 0)
        rounds, schedule_error = schedule(request_intervals, history_intervals,
                                          merge_call(state.error,plan_error))
        state = state._replace(error=schedule_error)
        if deferred:
            # Keep the row DMA operand's logical shape throughout both nested loops.
            # The caller and deferred local writer use the original two-dimensional ABI.
            frontier = state.frontier[:, None, :]
            if not interpret:
                frontier = with_layout_constraint(frontier, Layout((0, 1, 2)))
            state = state._replace(frontier=frontier)

        def body(epoch, current):
            return round_call(current, parents, generators, prepared,
                              target_counts, jnp.asarray([epoch], jnp.uint32),
                              defer_local=deferred)

        state = lax.fori_loop(0, rounds[0].astype(jnp.int32), body, state)
        if deferred:
            rank = jnp.int32(0) if mesh.size == 1 else lax.axis_index('core')
            invalid = invalid_local_birth_history(
                state.history, local_target_count, rank, world_size=mesh.size,
                move_count=move_count, parent_capacity=parents.shape[0])
            state = state._replace(
                error=state.error.at[0, 0].max(invalid.astype(jnp.uint32)))
        common, response_local, history_local = finish(
            state.response_marks, state.response_control,
            state.history_marks, state.history_control,
            local_target_count, state.error)
        frontier = state.frontier
        if deferred:
            frontier = pallas_materialize_history_local_final(
                frontier[:, 0, :], parents, generators, state.history, local_target_count, rank, common,
                state_len=state_len, interpret=interpret)
        return state._replace(frontier=frontier, error=common), response_local, history_local

    return call
