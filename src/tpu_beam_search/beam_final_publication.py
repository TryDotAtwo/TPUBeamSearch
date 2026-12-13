"""Single-host completed-result publication boundary for the beam caller.

Device coverage/collective error and DMA ordering remain producer obligations.
This module waits actual returned arrays and stages host history; it does not
infer remote DMA completion from an error flag or invent a device barrier.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .beam_history import RankHistoryStore, decode_history_soa
from .beam_final_history_consumer import pallas_history_tiles_to_soa
from .beam_final_materialization_round import FinalMaterializationState


@dataclass(frozen=True)
class PublishedBeamDepth:
    depth: int
    frontiers: tuple
    counts: tuple[int, ...]
    history: RankHistoryStore


@dataclass(frozen=True)
class PendingBeamDepth:
    """A private frontier whose history has not yet passed host validation.

    It may feed one speculative next device depth, but must never be returned
    as a completed search result. The future owns all transfer inputs until
    they are checked and a new immutable PublishedBeamDepth has been built.
    """
    depth: int
    frontiers: tuple
    counts: tuple[int, ...]
    future: object


def resolve_final_publication(value):
    """Wait for a private history chain, preserving its original exception."""
    if isinstance(value, PendingBeamDepth):
        return value.future.result()
    if isinstance(value, PublishedBeamDepth):
        return value
    raise TypeError('invalid beam publication handle')


def split_sharded_final_epoch_states(state, *, world_size):
    """Extract one single-device final state per rank on one addressable host.

    An ordinary global-array index can retain a multi-device replicated
    sharding, which Mosaic cannot compile outside shard_map. Inspect the actual
    shard indices instead; never substitute a device's list position for rank.
    """
    if (not isinstance(state, FinalMaterializationState)
            or type(world_size) is not int or world_size <= 0):
        raise ValueError('invalid sharded final state or world size')
    leaves, structure = jax.tree.flatten(state)
    per_rank = [[] for _ in range(world_size)]
    rank_devices = [None] * world_size
    for leaf in leaves:
        if not isinstance(leaf, jax.Array) or not leaf.shape or leaf.shape[0] != world_size:
            raise ValueError('final-state leaves must have a leading world dimension')
        shards = leaf.addressable_shards
        if len(shards) != world_size:
            raise ValueError('every final-state rank must have one addressable shard')
        seen = set()
        for shard in shards:
            indices = shard.index
            if len(indices) != leaf.ndim or not all(isinstance(i, slice) for i in indices):
                raise ValueError('invalid rank shard indexing')
            start, stop, step = indices[0].indices(world_size)
            if step != 1 or stop != start + 1 or start in seen:
                raise ValueError('final-state rank shards must be distinct and unit-sized')
            for index, size in zip(indices[1:], leaf.shape[1:], strict=True):
                if index.indices(size) != (0, size, 1):
                    raise ValueError('final-state rank data must not be additionally partitioned')
            seen.add(start)
            if rank_devices[start] is None:
                rank_devices[start] = shard.device
            elif rank_devices[start] != shard.device:
                raise ValueError('final-state leaves disagree on rank device')
            per_rank[start].append(shard.data[0])
        if len(seen) != world_size:
            raise ValueError('final-state rank shard missing')
    return tuple(jax.tree.unflatten(structure, leaves_for_rank) for leaves_for_rank in per_rank)


def commit_final_publication(current, *, frontier_by_rank, history_by_rank,
                             target_counts, common_error, completed_work,
                             move_count):
    """Prepare one frontier/history handle, retaining ``current`` on device error.

    All frontier candidates must be private and the old frontier must remain
    undonated. Producers must return actual results depending on every required
    send/receive/store/consumer completion in ``completed_work``. Waiting those
    leaves does not cover unregistered asynchronous work. Coverage and clean
    frontier padding must already be included in the device acceptance gate.

    Only counts, errors and history records are copied to the host. A malformed
    late history entry raises before any public layer or frontier is changed.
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
                           common_error, completed_work))
    host_counts, host_error = map(np.asarray, jax.device_get((target_counts, common_error)))
    if (host_counts.shape != (world_size,) or host_counts.dtype != np.uint32
            or host_error.shape != (world_size, 1, 128) or host_error.dtype != np.uint32):
        raise ValueError('invalid publication count/error controls')
    if np.any(host_error):
        return current
    counts = tuple(int(value) for value in host_counts)
    if any(count > frontier.shape[0] for count, frontier in zip(counts, frontier_by_rank, strict=True)):
        raise ValueError('published count exceeds frontier capacity')
    host_history = jax.device_get(history_by_rank)

    def checked_records(records):
        for target, entry in decode_history_soa(np.asarray(records), world_size=world_size,
                                                move_count=move_count):
            source = entry.route_packed >> 16
            if entry.parent_idx >= current.counts[source]:
                raise ValueError('history parent exceeds previous logical frontier')
            yield target, entry

    history = current.history.stage_all_rank_layer(
        (checked_records(records) for records in host_history),
        target_counts=counts, depth=current.depth,
    )
    return PublishedBeamDepth(current.depth + 1, frontier_by_rank, counts, history)


def commit_final_epoch_states(current, *, states_by_rank, target_counts,
                              move_count, interpret=False):
    """Publish fully checked private epoch results through one host handle.

    Each state must be the completed output of the paired epoch loop, whose
    common error includes both response and history coverage. The old frontier
    remains live. The history tile export is a dependent Pallas call; the
    underlying publication waits that export and every private result before
    installing a new depth.
    """
    states=tuple(states_by_rank)
    if len(states)!=len(current.frontiers) or not all(
            isinstance(state,FinalMaterializationState) for state in states):
        raise ValueError('one final epoch state per rank is required')
    history=tuple(pallas_history_tiles_to_soa(state.history,
                    interpret=interpret) for state in states)
    return commit_final_publication(current,
        frontier_by_rank=tuple(state.frontier for state in states),
        history_by_rank=history,target_counts=target_counts,
        common_error=tuple(state.error for state in states),
        completed_work=(states,history),move_count=move_count)


def submit_final_epoch_states(current, *, states_by_rank, target_counts,
                              move_count, executor, interpret=False):
    """Start copying history and stage it on one single-writer host worker.

    This is an internal speculative handle, not a commit: the worker first
    resolves the prior layer and then performs the ordinary transactional
    publication, including parent-bound and all-rank coverage checks. A
    failed earlier layer makes every dependent future fail. The caller must
    bound the number of unresolved handles, drain the executor on every exit,
    and resolve the handle before replaying or returning any search result.
    JAX's host-copy request is asynchronous; actual TPU transfer/computation
    overlap is a hardware measurement, not a guarantee made by this function.
    """
    if not isinstance(current, (PublishedBeamDepth, PendingBeamDepth)):
        raise TypeError('invalid previous beam publication')
    states = tuple(states_by_rank)
    world_size = len(current.frontiers)
    host_counts = np.asarray(target_counts)
    if (not world_size or len(current.counts) != world_size
            or len(states) != world_size
            or not all(isinstance(state, FinalMaterializationState) for state in states)
            or host_counts.shape != (world_size,) or host_counts.dtype != np.uint32):
        raise ValueError('one final epoch state and target count per rank are required')
    frontiers = tuple(state.frontier for state in states)
    counts = tuple(int(value) for value in host_counts)
    for old, candidate, old_count, count in zip(
            current.frontiers, frontiers, current.counts, counts, strict=True):
        if (not isinstance(candidate, jax.Array) or old.ndim != 2 or candidate.ndim != 2
                or old.dtype != np.uint8 or candidate.dtype != np.uint8
                or candidate.shape[1] != old.shape[1]
                or not isinstance(old_count, int) or not 0 <= old_count <= old.shape[0]
                or count > candidate.shape[0]):
            raise ValueError('invalid private frontier publication geometry')
    if not isinstance(move_count, int) or not 1 <= move_count <= 256:
        raise ValueError('invalid history move count')

    history = tuple(pallas_history_tiles_to_soa(state.history, interpret=interpret)
                    for state in states)
    for array in history:
        array.copy_to_host_async()

    def finish():
        previous = resolve_final_publication(current)
        published = commit_final_publication(previous, frontier_by_rank=frontiers,
            history_by_rank=history, target_counts=host_counts,
            common_error=tuple(state.error for state in states),
            completed_work=(states, history), move_count=move_count)
        if published is previous:
            raise ValueError('final epoch rejected by device agreement')
        return published

    return PendingBeamDepth(current.depth + 1, frontiers, counts, executor.submit(finish))
