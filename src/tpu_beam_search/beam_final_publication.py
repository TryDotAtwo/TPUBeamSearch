"""Single-host completed-result publication boundary for the beam caller.

Device coverage/collective error and DMA ordering remain producer obligations.
This module waits actual returned arrays and stages accepted history; it does not
infer remote DMA completion from an error flag or invent a device barrier.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .beam_history import RankHistoryStore
from .beam_final_history_consumer import pallas_history_tiles_to_soa
from .beam_final_materialization_round import FinalMaterializationState


@dataclass(frozen=True)
class PublishedBeamDepth:
    depth: int
    frontiers: tuple
    counts: tuple[int, ...]
    history: RankHistoryStore


@dataclass(frozen=True, eq=False)
class ProjectedBeamDepth:
    """Accepted physical rows with on-demand access to original positions.

    The device stores a quotient of the position action. Its backpointers
    still index the original labelled moves and parent ranks. Only a reader
    explicitly requesting live rows needs their full logical state.
    """
    physical: object
    projection: object
    root: np.ndarray
    root_rank: int

    @property
    def depth(self):
        return self.physical.depth

    @property
    def counts(self):
        return self.physical.counts

    @property
    def history(self):
        return self.physical.history

    def read_rank(self, rank, logical_indices):
        if type(rank) is not int or not 0 <= rank < len(self.counts):
            raise IndexError("frontier rank out of range")
        indices = np.asarray(logical_indices)
        if (indices.ndim != 1 or (indices.size and (
                not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0)
                or np.any(indices >= self.counts[rank])))):
            raise IndexError("frontier index outside the accepted rank count")
        indices = indices.astype(np.int32)
        if hasattr(self.physical, "read_rank"):
            compact = self.physical.read_rank(rank, indices)
        else:
            source = self.physical.frontiers[rank]
            if isinstance(source, jax.Array):
                indices = jax.device_put(indices, source.sharding)
            compact = source[indices]
        # Transfer only the requested compact rows. The expansion tables
        # and full-width output need no space on the accelerator.
        compact = np.asarray(jax.device_get(compact))[:, :self.projection.goal.size]
        return self.projection.decode(compact)


def _stack_rank_local_arrays(values, mesh):
    """Assemble device-local rank records into one rank-sharded array."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    values = tuple(values)
    if not values or len(values) != mesh.size:
        raise ValueError('one rank-local array per mesh device is required')
    shape, dtype = values[0].shape, values[0].dtype
    devices = tuple(np.asarray(mesh.devices, dtype=object).reshape(-1))
    if len(devices) != mesh.size:
        raise ValueError('rank-local assembly requires one device per mesh rank')
    for rank, (value, device) in enumerate(zip(values, devices, strict=True)):
        if (not isinstance(value, jax.Array) or value.shape != shape
                or value.dtype != dtype):
            raise ValueError('rank-local arrays must have equal JAX shape and dtype')
        shards = value.addressable_shards
        if len(shards) != 1 or shards[0].device != device:
            raise ValueError(f'rank-local array {rank} is not on its mesh device')
    spec = P('core', *([None] * len(shape)))
    rank_slices = tuple(value[None, ...] for value in values)
    return jax.make_array_from_single_device_arrays(
        (mesh.size,) + shape, NamedSharding(mesh, spec), rank_slices)


def commit_final_publication(current, *, frontier_by_rank, history_by_rank,
                             target_counts, common_error, completed_work,
                             move_count, history_validation_error=None):
    """Prepare one frontier/history handle, retaining ``current`` on device error.

    All frontier candidates must be private and the old frontier must remain
    undonated. Producers must return actual results depending on every required
    send/receive/store/consumer completion in ``completed_work``. Waiting those
    leaves does not cover unregistered asynchronous work. Coverage and clean
    frontier padding must already be included in the device acceptance gate.

    The checked device path returns after starting an asynchronous history
    copy. The wire-SoA path still validates the copied records synchronously.
    Either path rejects malformed history before the public layer advances.
    The single-host caller publishes by replacing its enclosing state handle
    with this return value; this is not a multi-host distributed commit.
    """
    frontier_by_rank, history_by_rank = tuple(frontier_by_rank), tuple(history_by_rank)
    world_size = len(current.frontiers)
    if (world_size == 0 or len(current.counts) != world_size
            or len(frontier_by_rank) != world_size or len(history_by_rank) != world_size
            or not isinstance(current.depth, int) or current.depth < 0):
        raise ValueError('publication must contain every rank of one depth')
    for old, candidate, count in zip(current.frontiers, frontier_by_rank, current.counts, strict=True):
        if (not isinstance(candidate, jax.Array) or old.ndim != 2 or candidate.ndim != 2
                or candidate.dtype != np.uint8 or old.dtype != np.uint8
                or candidate.shape[1] != old.shape[1]
                or not isinstance(count, int) or not 0 <= count <= old.shape[0]):
            raise ValueError('invalid persistent frontier publication geometry')

    # Wait success and failure paths alike before releasing private results.
    jax.block_until_ready((frontier_by_rank, history_by_rank, target_counts,
                           common_error, completed_work, history_validation_error))
    counts_out, error_out, checked_out = jax.device_get(
        (target_counts, common_error, history_validation_error))
    host_counts, host_error = np.asarray(counts_out), np.asarray(error_out)
    if (host_counts.shape != (world_size,) or host_counts.dtype != np.uint32
            or host_error.shape != (world_size, 1, 128) or host_error.dtype != np.uint32):
        raise ValueError('invalid publication count/error controls')
    if np.any(host_error):
        return current
    counts = tuple(int(value) for value in host_counts)
    if any(count > frontier.shape[0] for count, frontier in zip(counts, frontier_by_rank, strict=True)):
        raise ValueError('published count exceeds frontier capacity')
    if checked_out is None:
        history = current.history.stage_all_rank_soa_layer(
            jax.device_get(history_by_rank), target_counts=counts, depth=current.depth,
            previous_counts=current.counts, move_count=move_count,
        )
    else:
        invalid = np.asarray(checked_out)
        if invalid.shape != () or invalid.dtype != np.bool_:
            raise ValueError('invalid checked history status')
        if bool(invalid):
            raise ValueError('invalid completed device history')
        history = current.history._stage_checked_device_layer(
            history_by_rank, target_counts=counts, depth=current.depth,
            previous_counts=current.counts, move_count=move_count)
    return PublishedBeamDepth(current.depth + 1, frontier_by_rank, counts, history)


def commit_final_epoch_states(current, *, states_by_rank, target_counts,
                              move_count, history_by_rank=None,
                              interpret=False, mesh=None, history_validation_error=None):
    """Publish fully checked private epoch results through one host handle.

    Each state must be the completed output of the paired epoch loop, whose
    common error includes both response and history coverage. The old frontier
    remains live. Publication waits the device history export, its optional
    validation, and all private results before installing a new depth.
    """
    states=tuple(states_by_rank)
    if len(states)!=len(current.frontiers) or not all(
            isinstance(state,FinalMaterializationState) for state in states):
        raise ValueError('one final epoch state per rank is required')
    if history_by_rank is None:
        if history_validation_error is not None:
            raise ValueError('checked history requires a packed device export')
        history=tuple(pallas_history_tiles_to_soa(state.history,
                        interpret=interpret) for state in states)
    else:
        history=tuple(history_by_rank)
        if len(history)!=len(states):
            raise ValueError('one exported history array per rank is required')
        for state,records in zip(states,history,strict=True):
            fields = (5 if history_validation_error is None else
                      1 if state.history.shape[1] == 1 else 3)
            if (not isinstance(records,jax.Array) or records.dtype!=jnp.uint32
                    or records.shape!=(fields,state.history.shape[0]*128)):
                raise ValueError('invalid rank-sharded history export')
    local_errors = tuple(state.error for state in states)
    common_error = (jnp.stack(local_errors) if mesh is None else
                    _stack_rank_local_arrays(local_errors, mesh))
    return commit_final_publication(current,
        frontier_by_rank=tuple(state.frontier for state in states),
        history_by_rank=history,target_counts=target_counts,
        common_error=common_error,
        completed_work=(states,history),move_count=move_count,
        history_validation_error=history_validation_error)
