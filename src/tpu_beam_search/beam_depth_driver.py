"""Host orchestration for one donor-style rank-sharded beam depth.

This joins the existing bounded candidate-ring scheduler, exact request-2
finalization, and single-host atomic frontier/history publication. Candidate
arrays stay in JAX device values; the host reads only solved/fatal lane-zero
controls and the published rank counts.
"""
from functools import lru_cache
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from .beam_adjacency import AdjacencyGraph, GraphTransitions
from .beam_candidate_round import CandidateRoundState
from .beam_frontier_scheduler import _OWNED_STREAM_BUFFERS, run_sharded_frontier_depth
from .beam_histogram_snapshot import histogram_version_width
from .beam_history import HistoryEntry, HistoryPath, reconstruct_history
from .beam_runner import StreamRoundState
from .beam_stream3_capacity import MAX_LOGICAL_SHARDS


class BeamDepthResult(NamedTuple):
    published: object
    round_state: CandidateRoundState
    jobs: tuple
    status: str
    final_outputs: object | None


class FinalDepthDiagnostics(NamedTuple):
    """Small final-stage controls retained for the publication oracle."""
    materialization_error: jax.Array
    response_error: jax.Array
    history_error: jax.Array
    selection_error: jax.Array
    delivery_error: jax.Array
    exact_threshold: jax.Array
    prior_error: jax.Array
    flush_error: jax.Array
    response_control: jax.Array
    history_control: jax.Array
    target_counts: jax.Array
    keep: jax.Array
    selection_counts: jax.Array


class ShardedSearchCalls(NamedTuple):
    candidate_round: object
    frontier_calls: object
    final_depth_call: object


class ShardedSearchStateTemplates(NamedTuple):
    round_state: CandidateRoundState
    final_state: object


_STATE_TEMPLATE_TYPES = (jax.Array, jax.ShapeDtypeStruct)
_NEUTRAL_BANK_FIELDS = np.asarray((0, 0, 0, 0, 0, 0, 0xffffffff, 0), dtype=np.uint32)


def _zero_from_template(value):
    if isinstance(value, jax.ShapeDtypeStruct):
        return jnp.zeros_like(value, device=value.sharding)
    return jnp.zeros_like(value)


@lru_cache(maxsize=16)
def _neutral_bank_initializer(sharding):
    def initialize(fields, shape):
        return jax.lax.broadcast_in_dim(fields, shape, (len(shape) - 2,))

    # Commit the broadcast output directly to its rank sharding. An eager
    # scalar scatter can broadcast a complete score plane on the default device.
    return jax.jit(initialize, static_argnums=(1,), out_shardings=sharding)


def _reset_bank(value):
    if isinstance(value, jax.core.Tracer):
        return jax.lax.broadcast_in_dim(
            _NEUTRAL_BANK_FIELDS, value.shape, (value.ndim - 2,),
            out_sharding=jax.typeof(value).sharding)
    sharding = getattr(value, 'sharding', None) if getattr(value, 'committed', True) else None
    initialize = _neutral_bank_initializer(sharding)
    return initialize(_NEUTRAL_BANK_FIELDS, value.shape)


def _shape_template(value):
    if isinstance(value, jax.ShapeDtypeStruct):
        return value
    return jax.ShapeDtypeStruct(value.shape, value.dtype, sharding=value.sharding)


def _park_owned_stream_buffers(state, names=_OWNED_STREAM_BUFFERS):
    streams = state.streams
    buffers = {name: getattr(streams, name) for name in names}
    shapes = {name: _shape_template(value) for name, value in buffers.items()}
    for value in buffers.values():
        value.delete()
    return state._replace(streams=streams._replace(**shapes))


class BeamSearchResult(NamedTuple):
    published: object
    round_state: CandidateRoundState
    status: str
    depths_completed: int
    solved: object


class SolvedHit(NamedTuple):
    rank: int
    solution_hash: tuple[int, int, int, int]
    parent: HistoryEntry
    depth: int
    suffix_id: int


class SolvedExtraction(NamedTuple):
    hits: tuple[SolvedHit, ...]
    attempted_by_rank: tuple[int, ...]
    overflow_by_rank: tuple[bool, ...]


class SolvedPath(NamedTuple):
    hit: SolvedHit | None
    prefix: HistoryPath
    suffix_moves: tuple[int, ...]
    moves: tuple[int, ...]


class ReplayedSolution(NamedTuple):
    path: SolvedPath
    replay: object


def make_sharded_search_calls(mesh, *, bins, period, clean_ready_threshold,
                              dirty_trigger, stop_on_found,
                              candidate_capacity, parents_per_slot, slot_count,
                              logical_parents_per_slot=None,
                              move_count, state_len, weights_example,
                              score_one_slot=None, score_ring=None,
                              score_ring_by_ring=None,
                              receive_capacity=None,
                              bank_capacity=None,resident_reserve=0,shard_count=64,
                              max_beam_count=None,selection_capacity=None,
                              final_chunk_width=128, deferred_response_rows=None,
                              final_birth_placement=True,
                              score_scale=1024, score_max_q=300.0,
                              bucket_count=0, k1_table_example=None,
                              suffix_words_example=None, suffix_count=0,
                              rings_per_consume=1,
                              canonical_bank_tail=False,
                              compact_histograms=False,
                              interpret=False, frontier_codec=None, paged_capacity=None,
                              s3_peer_batch_size=None, packed_move_plan=None,
                              ring_relative_payload=True, direct_word_features=False,
                              prefer_aligned_gather=False, allow_aligned_gather=True,
                              reduce_first=False):
    """Build the donor-style sharded candidate and final-depth call set.

    Supply exactly one scorer. ``score_one_slot`` is a local device function
    called inside the rank-local producer. ``score_ring`` is a global compiled
    inference call made between device-side parent gather and S2/S3 assembly;
    use it when the model contract requires standalone compiled boundaries.
    ``score_ring_by_ring`` adds the runtime ring ordinal for fixed score tables
    or ring-dependent external inference inputs.
    ``rings_per_consume`` groups ring consumers. With ``score_ring``, it also
    groups parent gather, scoring and S2 assembly for the same window. The
    session ring pool must have at least this many slots. With two windows of
    slots and a fully addressable frontier, the external scorer can submit the
    next window while the current consumer is outstanding.
    ``canonical_bank_tail`` bounds S4 writes when callers initialize banks via
    the depth reset in ``run_sharded_beam_depth``.
    ``compact_histograms`` requires histogram scratch rows of ``bank_capacity + 128``.
    By default, ``final_birth_placement`` keeps winners on the original parent rank up to
    its final quota, then routes only surplus states to ranks with room.
    Candidate payload IDs are relative to each logical ring; parent64 remains
    absolute within its source rank. ``ring_relative_payload=False`` retains
    depth-wide uint32 IDs for diagnostic capture callers and their overflow checks.
    This factory does not load weights or convert a checkpoint.
    """
    from .beam_candidate_round import make_candidate_round_call
    from .beam_final_depth import make_sharded_final_depth_call
    from .beam_final_selection import resolve_final_selection_capacity
    from .beam_frontier_scheduler import (
        candidate_round_state_specs,
        make_sharded_frontier_calls,
    )

    if (type(parents_per_slot) is not int or parents_per_slot <= 0
            or type(slot_count) is not int or slot_count <= 0
            or type(move_count) is not int or move_count <= 0):
        raise ValueError('invalid static live-candidate geometry')
    if (type(candidate_capacity) is not int or candidate_capacity < 128
            or candidate_capacity > 16384
            or candidate_capacity & (candidate_capacity - 1)):
        raise ValueError('candidate_capacity must be a power of two in [128,16384]')
    max_live_candidates = parents_per_slot * slot_count * move_count
    if max_live_candidates > candidate_capacity:
        raise ValueError('maximum live candidates exceed the padded S3 capacity')
    if max_beam_count is None:
        raise ValueError('max_beam_count is required for bounded final selection')
    if (type(final_chunk_width) is not int or final_chunk_width < 128
            or final_chunk_width % 128
            or final_chunk_width & (final_chunk_width - 1)):
        raise ValueError('final_chunk_width must be a power-of-two multiple of 128')
    if receive_capacity is None:
        receive_capacity = (mesh.size - 1) * max_live_candidates
    if (frontier_codec is None) != (paged_capacity is None):
        raise ValueError('paged frontier codec and capacity must be supplied together')
    selection_capacity=resolve_final_selection_capacity(
        max_beam_count,selection_capacity)

    if reduce_first and (not isinstance(weights_example, GraphTransitions)
                         or k1_table_example is not None or suffix_count):
        raise ValueError("rank-first storage requires ordered immediate graph transitions")
    round_call = make_candidate_round_call(
        mesh, bins=bins, period=period,
        clean_ready_threshold=clean_ready_threshold,
        dirty_trigger=dirty_trigger, stop_on_found=stop_on_found, reduce_first=reduce_first,
        candidate_capacity=candidate_capacity,
        receive_capacity=receive_capacity,
        max_live_candidates=max_live_candidates,
        # Under surplus-only balancing all source-local parent ordinals
        # are below ceil(K/R). Unexpected live rows always use the wide path.
        ordinal_domain=(mesh.size, move_count, (max_beam_count + mesh.size - 1) // mesh.size),
        bank_capacity=bank_capacity,resident_reserve=resident_reserve,shard_count=shard_count,
        canonical_bank_tail=canonical_bank_tail,compact_histograms=compact_histograms,
        score_scale=score_scale, s3_peer_batch_size=s3_peer_batch_size,
        score_max_q=score_max_q, interpret=interpret)
    state_specs = candidate_round_state_specs()
    frontier_calls = make_sharded_frontier_calls(
        round_call, mesh, state_specs=state_specs,
        score_one_slot=score_one_slot, score_ring=score_ring,
        score_ring_by_ring=score_ring_by_ring,
        parents_per_slot=parents_per_slot, logical_parents_per_slot=logical_parents_per_slot,
        slot_count=slot_count, move_count=move_count,
        weights_example=weights_example, bucket_count=bucket_count,
        k1_table_example=k1_table_example,
        suffix_words_example=suffix_words_example,
        suffix_count=suffix_count,
        rings_per_consume=rings_per_consume,
        compact_immediate_solutions=True, implicit_window_ordinals=True,
        frontier_codec=frontier_codec, ring_relative_payload=ring_relative_payload,
        direct_word_features=direct_word_features, prefer_aligned_gather=prefer_aligned_gather,
        allow_aligned_gather=allow_aligned_gather)
    final_call = make_sharded_final_depth_call(
        mesh, round_call.stream_round_call, state_specs=state_specs,
        state_len=state_len, move_count=move_count,
        max_beam_count=max_beam_count,selection_capacity=selection_capacity,
        final_chunk_width=final_chunk_width, deferred_response_rows=deferred_response_rows,
        final_birth_placement=final_birth_placement,
        paged_capacity=paged_capacity, interpret=interpret, packed_move_plan=packed_move_plan)
    return ShardedSearchCalls(round_call, frontier_calls, final_call)


def reset_stream_round_state(state: StreamRoundState, *, defer_buffers=False) -> StreamRoundState:
    """Clear per-depth A/B, collector, histogram, and threshold scratch.

    Keep the same global or rank-local array geometry. Candidate score padding
    is restored to the neutral UINT32_MAX key so an empty physical bank cannot
    be mistaken for a live low-score record.
    """
    if (not isinstance(state, StreamRoundState) or state.a.ndim not in (3, 4)
            or state.a.shape[-2] != 8 or state.a.shape[-1] < 128
            or state.a.shape[-1] % 128 or state.b.shape != state.a.shape
            or state.a.dtype != jnp.uint32 or state.b.dtype != jnp.uint32):
        raise ValueError('invalid StreamRoundState geometry for per-depth reset')
    prefix = state.a.shape[:-1]
    expected_controls = prefix + (128,)
    leading = state.a.shape[:-3]
    logical_shards = state.a.shape[-3]
    expected_hist_prefix = leading + (2 * logical_shards,)
    if (state.controls.shape != expected_controls
            or state.hist_a.shape != state.hist_b.shape
            or state.hist_a.ndim != state.a.ndim - 1
            or state.hist_a.shape[:-1] != expected_hist_prefix
            or state.hist_a.shape[-1] % 128
            or any(value.dtype != jnp.uint32 for value in (
                state.controls, state.hist_a, state.hist_b, state.hist_active,
                state.epoch, state.threshold_a, state.threshold_b,
                state.threshold_active))
            or state.hist_active.shape[-2:] != (1, histogram_version_width(2 * logical_shards))
            or state.epoch.shape[-2:] != (4, 128)
            or state.threshold_a.shape[-2:] != (2, 128)
            or state.threshold_b.shape != state.threshold_a.shape
            or state.threshold_active.shape[-2:] != (1, 128)):
        raise ValueError('inconsistent StreamRoundState control geometry')

    if defer_buffers:
        a, b, hist_a, hist_b = (_shape_template(getattr(state, name))
                                for name in _OWNED_STREAM_BUFFERS)
    else:
        a, b = _reset_bank(state.a), _reset_bank(state.b)
        hist_a, hist_b = _zero_from_template(state.hist_a), _zero_from_template(state.hist_b)
    return StreamRoundState(
        a, b, _zero_from_template(state.controls),
        hist_a, hist_b,
        _zero_from_template(state.hist_active), _zero_from_template(state.epoch),
        _zero_from_template(state.threshold_a), _zero_from_template(state.threshold_b),
        _zero_from_template(state.threshold_active),
    )


def reset_candidate_round_depth(state: CandidateRoundState) -> CandidateRoundState:
    """Reset one-depth streams while preserving whole-search solved state."""
    if not isinstance(state, CandidateRoundState):
        raise TypeError('state must be CandidateRoundState')
    return state._replace(streams=reset_stream_round_state(state.streams))


def initialize_candidate_round_state(template: CandidateRoundState, *,
                                     defer_stream_scratch=False) -> CandidateRoundState:
    """Create a clean search state, optionally deferring the owned stream scratch."""
    if not isinstance(template, CandidateRoundState):
        raise TypeError('template must be CandidateRoundState')
    for name, value in (('solved', template.solved),
                        ('solved_control', template.solved_control),
                        ('error', template.error), ('stop', template.stop)):
        if not isinstance(value, _STATE_TEMPLATE_TYPES) or value.dtype != jnp.uint32:
            raise ValueError(f'{name} template must describe a uint32 JAX array')
    return CandidateRoundState(
        reset_stream_round_state(template.streams, defer_buffers=defer_stream_scratch),
        _zero_from_template(template.solved),
        _zero_from_template(template.solved_control),
        _zero_from_template(template.error),
        _zero_from_template(template.stop),
    )


def make_sharded_search_state_templates(mesh, *, shard_count, bank_capacity,
                                        histogram_width, frontier_capacity,
                                        state_width, solved_capacity=128,
                                        move_count=None, shape_only=False):
    """Describe round/final scratch with rank-leading mesh sharding.

    All bank, histogram, frontier and solved capacities are explicit storage
    geometry. The helper does not choose search-policy limits or allocate the
    candidate ring pool. Supplying the move count enables one-word history
    when the source ranks, moves, and parent indices all fit that format.
    Shape-only templates defer device allocation until a search needs scratch.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from .beam_final_materialization_round import FinalMaterializationState
    from .beam_history import compact_final_history_allowed

    for name, value in (
            ('shard_count', shard_count), ('bank_capacity', bank_capacity),
            ('histogram_width', histogram_width),
            ('frontier_capacity', frontier_capacity),
            ('state_width', state_width), ('solved_capacity', solved_capacity)):
        if type(value) is not int or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if not 1 <= shard_count <= MAX_LOGICAL_SHARDS:
        raise ValueError(f'shard_count must be in [1, {MAX_LOGICAL_SHARDS}]')
    if (bank_capacity < 128 or bank_capacity % 128
            or histogram_width < 128 or histogram_width % 128
            or frontier_capacity < 128 or frontier_capacity % 128
            or solved_capacity < 128 or solved_capacity % 128):
        raise ValueError('bank, histogram, frontier, and solved capacities must be 128-aligned')
    ranks = getattr(mesh, 'size', None)
    if type(ranks) is not int or ranks < 1:
        raise ValueError('mesh must contain at least one rank')
    if move_count is not None and (type(move_count) is not int or not 1 <= move_count <= 256):
        raise ValueError('move_count must be between 1 and 256')
    history_fields = 1 if compact_final_history_allowed(ranks, move_count, frontier_capacity) else 5

    rank_sharding = NamedSharding(mesh, P('core'))

    def zeros(*local_shape, dtype=jnp.uint32):
        shape = (ranks, *local_shape)
        if shape_only:
            return jax.ShapeDtypeStruct(shape, dtype, sharding=rank_sharding)
        # Build one slice per rank without materializing the global array on TPU0.
        return jnp.zeros(shape, dtype, device=rank_sharding)

    streams = StreamRoundState(
        zeros(shard_count, 8, bank_capacity),
        zeros(shard_count, 8, bank_capacity),
        zeros(shard_count, 8, 128),
        zeros(2 * shard_count, histogram_width),
        zeros(2 * shard_count, histogram_width),
        zeros(1, histogram_version_width(2 * shard_count)),
        zeros(4, 128),
        zeros(2, 128),
        zeros(2, 128),
        zeros(1, 128),
    )
    round_state = CandidateRoundState(
        streams,
        zeros(10, solved_capacity),
        zeros(4, 128),
        zeros(1, 128),
        zeros(1, 128),
    )

    final_state = FinalMaterializationState(
        zeros(frontier_capacity, state_width, dtype=jnp.uint8),
        zeros(frontier_capacity // 128, history_fields, 128),
        zeros(1, frontier_capacity),
        zeros(2, 128),
        zeros(1, frontier_capacity),
        zeros(2, 128),
        zeros(1, 128),
    )
    return ShardedSearchStateTemplates(round_state, final_state)


def reset_final_materialization_state(state):
    """Clear private per-depth materialization outputs before their next use."""
    leaves = jax.tree_util.tree_leaves(state)
    if not leaves or any(not isinstance(value, _STATE_TEMPLATE_TYPES) for value in leaves):
        raise ValueError('final materialization template must describe JAX arrays')
    return jax.tree.map(_zero_from_template, state)


def _rank_leading_frontiers(frontiers, mesh):
    """Assemble one sharded frontier from already rank-local device arrays."""
    frontiers, shape, devices = _validate_rank_local_frontiers(frontiers, mesh)
    ranks = mesh.size
    local_arrays = []
    for rank, (frontier, device) in enumerate(zip(frontiers, devices, strict=True)):
        shards = frontier.addressable_shards
        # NamedSharding keeps the mapped size-one axis in each device shard.
        local_arrays.append(shards[0].data[None, ...])

    return jax.make_array_from_single_device_arrays(
        (ranks,) + shape,
        NamedSharding(mesh, P('core', None, None)),
        local_arrays,
    )


def _validate_rank_local_frontiers(frontiers, mesh):
    """Validate rank-local frontier buffers without assembling a global array."""
    frontiers = tuple(frontiers)
    ranks = mesh.size
    if len(frontiers) != ranks or ranks < 1:
        raise ValueError('one current frontier per mesh rank is required')
    first = frontiers[0]
    if not isinstance(first, jax.Array) or first.ndim != 2:
        raise ValueError('rank-local frontiers must be uint8 [capacity,width] arrays')
    shape, dtype = first.shape, first.dtype
    if (dtype != jnp.uint8 or any(
            not isinstance(value, jax.Array) or value.shape != shape
            or value.dtype != dtype for value in frontiers)):
        raise ValueError('rank-local frontiers must have equal uint8 [capacity,width] shape')

    devices = tuple(np.asarray(mesh.devices, dtype=object).reshape(-1))
    if len(devices) != ranks:
        raise ValueError('frontier assembly requires one mesh device per rank')
    for rank, (frontier, device) in enumerate(zip(frontiers, devices, strict=True)):
        shards = frontier.addressable_shards
        if len(shards) != 1 or shards[0].device != device:
            raise ValueError(
                f'frontier {rank} must already reside on its corresponding rank device')
    return frontiers, shape, devices


def _read_control_flag(value, name):
    if (value.ndim != 3 or value.shape[1:] != (1, 128)
            or value.dtype != jnp.uint32):
        raise ValueError(f'{name} must be rank-leading uint32 [ranks,1,128]')
    lane_zero = value[..., 0]
    jax.block_until_ready(lane_zero)
    host = np.asarray(jax.device_get(lane_zero))
    return bool(np.any(host != 0))


def _read_solved_controls(round_state):
    value = round_state.solved_control
    if (value.ndim != 3 or value.shape[1:] != (4, 128)
            or value.dtype != jnp.uint32):
        raise ValueError('solved_control must be rank-leading uint32 [ranks,4,128]')
    # Read both limbs in the same transfer. Join them on the host even
    # with JAX x64 disabled. Both collection and first-hit extraction
    # consume the same four fields, including a count with a zero low word.
    fields = value[..., :2]
    jax.block_until_ready(fields)
    words = np.asarray(jax.device_get(fields))
    host = words[..., 0].astype(np.uint64)
    host[:, 0] |= words[:, 0, 1].astype(np.uint64) << np.uint64(32)
    return host


def extract_solved_records(round_state, *, max_solution_depth, move_count, reduce_first=False):
    """Copy the bounded solved metadata arena after a completed stop/drain.

    Controls are read first. The candidate/solution records move to the host
    only when the collector reports a hit, matching the donor's early-stop
    metadata copy. Overflow is returned explicitly with the retained prefix.
    In rank-first storage count is the number of attempted hits, and only
    the rank winner at slot zero is a stored hit.
    """
    records = round_state.solved
    if (records.ndim != 3 or records.shape[0] < 1 or records.shape[1] != 10
            or records.shape[2] < 1 or records.shape[2] % 128
            or records.dtype != jnp.uint32):
        raise ValueError('solved arena must be rank-leading uint32 [ranks,10,capacity]')
    if (type(max_solution_depth) is not int or max_solution_depth < 0
            or type(move_count) is not int or not 1 <= move_count <= 256):
        raise ValueError('invalid solved depth or move count')
    controls = _read_solved_controls(round_state)
    ranks, capacity = records.shape[0], records.shape[2]
    if controls.shape != (ranks, 4):
        raise ValueError('solved arena and control rank counts disagree')

    attempted, overflow = [], []
    any_found = False
    for rank, row in enumerate(controls):
        count, did_overflow, found, _ = (int(value) for value in row)
        if did_overflow not in (0, 1) or found not in (0, 1):
            raise ValueError('solved control flags must be boolean')
        if ((found == 0 and (count != 0 or did_overflow != 0))
                or (found != 0 and count == 0)
                or (reduce_first and did_overflow)
                or (not reduce_first and (count > capacity) != bool(did_overflow))):
            raise ValueError('inconsistent solved collector count/flags')
        attempted.append(count)
        overflow.append(bool(did_overflow))
        any_found |= found != 0

    if not any_found:
        return SolvedExtraction((), tuple(attempted), tuple(overflow))

    jax.block_until_ready(records)
    host_records = np.asarray(jax.device_get(records))
    hits = []
    for rank, count in enumerate(attempted):
        live = int(count > 0) if reduce_first else min(count, capacity)
        for index in range(live):
            item = host_records[rank, :, index]
            route = int(item[7])
            source = route >> 16
            destination = (route >> 8) & 0xff
            move = route & 0xff
            depth = int(item[8])
            if (route >> 24 or source != rank or destination != rank
                    or move >= move_count or not 1 <= depth <= max_solution_depth):
                raise ValueError('invalid solved route or depth metadata')
            parent_index = int(item[4]) | (int(item[5]) << 32)
            hits.append(SolvedHit(
                rank, tuple(int(value) for value in item[:4]),
                HistoryEntry(parent_index, route), depth, int(item[9])))
    return SolvedExtraction(tuple(hits), tuple(attempted), tuple(overflow))


def reconstruct_solved_prefixes(solved, history, *, world_size, move_count):
    """Resolve stored history links for each hit; suffix-table replay is separate."""
    if not isinstance(solved, SolvedExtraction):
        raise TypeError('solved must be SolvedExtraction')
    return tuple((hit, reconstruct_history(
        hit.parent, depth=hit.depth, world_size=world_size,
        move_count=move_count, read_entry=history.read_entry))
        for hit in solved.hits)


def reconstruct_solved_paths(solved, history, suffix_table=None, *,
                              world_size, move_count, k1_neighborhood=None):
    """Append the K2 moves and then the K1 route from the stored touch hash.

    A nonzero suffix ID requires the K2 table used by the search. For K1
    touches, supply the host neighborhood that produced the device lookup
    table. Use ``beam_solution.replay_move_sequence`` to verify the goal bytes.
    """
    if not isinstance(solved, SolvedExtraction):
        raise TypeError('solved must be SolvedExtraction')
    if type(move_count) is not int or not 1 <= move_count <= np.iinfo(np.int32).max:
        raise ValueError('invalid logical move count')
    if move_count > 256 and (suffix_table is not None or k1_neighborhood is not None):
        raise ValueError('extended graph edges require immediate goals')
    if suffix_table is not None and suffix_table.move_count != move_count:
        raise ValueError('K2 suffix table move count does not match the search')

    from .beam_k1_neighborhood import K1Neighborhood
    from .beam_suffix_table import decode_k2_suffix_moves

    if k1_neighborhood is not None and not isinstance(k1_neighborhood, K1Neighborhood):
        raise TypeError('k1_neighborhood must be a K1Neighborhood')

    paths = []
    for hit in solved.hits:
        prefix = reconstruct_history(
            hit.parent, depth=hit.depth, world_size=world_size,
            move_count=move_count, read_entry=history.read_entry)
        if len(prefix.moves) != hit.depth:
            raise ValueError('reconstructed history length disagrees with hit depth')
        if suffix_table is None:
            if hit.suffix_id != 0:
                raise ValueError('a nonempty suffix ID requires the K2 suffix table')
            suffix = ()
        else:
            suffix = decode_k2_suffix_moves(suffix_table, hit.suffix_id)
        if k1_neighborhood is not None:
            try:
                suffix += k1_neighborhood.suffix_by_hash[hit.solution_hash]
            except KeyError as exc:
                raise ValueError('solved touch hash is absent from the K1 neighborhood') from exc
        paths.append(SolvedPath(hit, prefix, suffix, prefix.moves + suffix))
    return tuple(paths)


def replay_sharded_search_result(result, initial_state, generators, goal_state,
                                  suffix_table=None, *, k1_neighborhood=None):
    """Reconstruct solved paths and replay each against the exact goal bytes.

    For K1 hits, pass the host neighborhood used to prepare the search.
    A replay result with ``reached_goal=False`` is returned for caller
    classification; malformed history, routes, suffix metadata or state ABI
    raise before a path is reported as valid.
    """
    from .beam_final_publication import ProjectedBeamDepth, PublishedBeamDepth
    from .beam_paged_publication import PagedPublishedBeamDepth
    from .beam_solution import replay_move_sequence

    if not isinstance(result, BeamSearchResult):
        raise TypeError('result must be BeamSearchResult')
    if not isinstance(result.published, (PublishedBeamDepth, PagedPublishedBeamDepth, ProjectedBeamDepth)):
        raise TypeError('result.published must be PublishedBeamDepth')
    if not isinstance(result.solved, SolvedExtraction):
        raise TypeError('result.solved must be SolvedExtraction')
    shape = getattr(generators, 'shape', None)
    # Physical expansion uses a byte of lanes even for a wider graph.
    # Reconstruction must see the original degree and edge order.
    limit = np.iinfo(np.int32).max if isinstance(generators, AdjacencyGraph) else 256
    if (shape is None or len(shape) != 2 or not 1 <= shape[0] <= limit):
        raise ValueError('generators must be [move_count,state_width]')
    if result.status == 'already_at_goal':
        paths = (SolvedPath(None, HistoryPath((), ()), (), ()),)
    else:
        paths = reconstruct_solved_paths(
            result.solved, result.published.history, suffix_table,
            world_size=len(result.published.counts), move_count=shape[0],
            k1_neighborhood=k1_neighborhood)
    if isinstance(generators, AdjacencyGraph):
        from .beam_solution import SolutionReplay
        origin = int.from_bytes(bytes(initial_state), "little") - 1
        def replay_edges(path):
            nodes = generators.vertex_path(origin, path.moves)
            final = generators.encode(nodes[-1])
            return SolutionReplay(tuple(map(int, final)), bool(np.array_equal(final, goal_state)))
        return tuple(ReplayedSolution(path, replay_edges(path)) for path in paths)
    return tuple(ReplayedSolution(
        path, replay_move_sequence(
            initial_state, generators, path.moves, goal_state))
        for path in paths)


def _finish_paged_beam_depth(current, state, jobs, calls, final_call, generators, beam,
                             *, release_streams):
    from .beam_paged_publication import publish_paged_depth, recover_paged_depth

    if release_streams:
        # The ring has drained and final selection builds a fresh exact histogram.
        state = _park_owned_stream_buffers(state, ('hist_a', 'hist_b'))
    split_selection = (release_streams and getattr(
        final_call, 'uses_split_paged_selection', lambda _: False)(state.streams))
    if split_selection:
        frozen = final_call.freeze_paged_resident(state.streams, state.error, beam)
        # The frozen delivery view must be complete before retiring its raw banks.
        # The previously published frontier is untouched until apply_paged below.
        jax.block_until_ready(frozen)
        state = _park_owned_stream_buffers(state, ('a', 'b'))
        prepared, targets, diagnostics = final_call.prepare_frozen_paged(frozen, beam)
    else:
        prepared, targets, diagnostics = final_call.prepare_paged(state.streams, state.error, beam)
        if release_streams:
            jax.block_until_ready((prepared, targets, diagnostics))
            state = _park_owned_stream_buffers(state, ('a', 'b'))
    old_counts = jnp.asarray(current.counts, jnp.uint32)
    plan = final_call.stage_paged(current.storage, prepared, targets, old_counts)
    counts = tuple(map(int, jax.device_get(targets[0, :calls.world_size])))
    keep, selection_error, selection_counts, threshold, flush_error = diagnostics

    def stop_on_error(published, error):
        final_state = state._replace(error=jnp.maximum(state.error, error),
                                     stop=jnp.maximum(state.stop, error))
        final_diagnostics = FinalDepthDiagnostics(
            error, error, error, selection_error, prepared[4], threshold, state.error,
            flush_error, None, None, targets[0, :calls.world_size], keep, selection_counts)
        return BeamDepthResult(published, final_state, jobs, 'error', final_diagnostics)

    def error_tile(flags):
        return jnp.zeros_like(state.error).at[:, 0, 0].set(flags.astype(jnp.uint32))

    if np.any(jax.device_get(plan.error)):
        return stop_on_error(current, error_tile(plan.error))

    storage = history = failed = None
    try:
        storage, history, failed = final_call.apply_paged(
            current.storage, plan, prepared, targets, old_counts, generators)
        jax.block_until_ready((storage, history, failed))
        if np.any(jax.device_get(failed)):
            observe = getattr(final_call, 'observe_rejected_balance', None)
            if observe is not None:
                # Inspect only the already rejected output, before deleting
                # the donated result. Recovery must not depend on this hook.
                try:
                    observe(counts, history, storage.locator)
                except Exception as exc:
                    import logging
                    logging.getLogger(__name__).warning(
                        'Rejected balance summary unavailable (%s)', type(exc).__name__)
            jax.tree.map(lambda value: value.delete(), (storage, history))
            recovered = recover_paged_depth(current, generators, calls.mesh)
            return stop_on_error(recovered, error_tile(failed))
        published = publish_paged_depth(current, storage, counts, history,
                                        move_count=generators.shape[0])
    except BaseException as error:
        if current.storage.arena.is_deleted():
            from functools import partial

            # Cancellation must propagate without replaying a potentially
            # enormous accepted frontier. Retain everything needed to rebuild
            # it explicitly, after the caller has handled the interruption.
            error.recover_accepted_depth = partial(
                recover_paged_depth, current, generators, calls.mesh)
            try:
                if storage is not None and not storage.arena.is_deleted():
                    jax.tree.map(lambda value: value.delete(), (storage, history))
                if isinstance(error, Exception):
                    error.recovered_depth = error.recover_accepted_depth()
            except Exception as recovery_error:
                error.add_note(f'could not restore committed paged frontier: {recovery_error!r}')
        raise
    result = FinalDepthDiagnostics(
        error_tile(failed), None, None, selection_error, prepared[4], threshold, state.error,
        flush_error, None, None, targets[0, :calls.world_size], keep, selection_counts)
    status = 'published' if any(counts) else 'exhausted'
    return BeamDepthResult(published, state, jobs, status, result)


def run_sharded_beam_depth(current, calls, pool, round_state,
                           final_depth_call, final_state_template,
                           weights, generators, central, zobrist, *,
                           beam, force, neutral, parents_per_slot,
                           slot_count, k1_table=None, suffix_words=None, capture_jobs=True,
                           solution_collection=None, stop_on_depth_hit=False):
    """Run, exactly finalize, and atomically publish one complete search depth.

    ``round_state`` carries the persistent solved arena/control and whole-run
    error/stop flags from the previous depth. Its StreamRoundState is scratch
    and is reset here. Shape-only banks opt into releasing the owned buffers
    after split final selection and delivery planning. ``final_state_template``
    supplies private output capacities.
    """
    from .beam_final_publication import PublishedBeamDepth

    paged = hasattr(final_depth_call, 'prepare_paged')
    if paged:
        from .beam_paged_publication import PagedPublishedBeamDepth

        expected = PagedPublishedBeamDepth
    else:
        expected = PublishedBeamDepth
    if not isinstance(current, expected):
        raise TypeError('current must be a PublishedBeamDepth')
    ranks = getattr(calls, 'world_size', None)
    if (type(ranks) is not int or ranks != getattr(pool, 'rank_count', None)
            or len(current.counts) != ranks or (not paged and len(current.frontiers) != ranks)
            or not isinstance(current.depth, int) or current.depth < 0
            or current.depth >= 0xffffffff
            or any(type(count) is not int or count < 0
                   for count in current.counts)):
        raise ValueError('published frontier, ring pool, and sharded calls disagree')
    if len(current.history._layers) != ranks or any(
            len(layers) != current.depth for layers in current.history._layers):
        raise ValueError('published history is not aligned with current depth')

    # Never admit work after a terminal state already published by an earlier
    # candidate ring. This reads only the small control lanes.
    if _read_control_flag(round_state.error, 'error'):
        return BeamDepthResult(current, round_state, (), 'error', None)
    if _read_control_flag(round_state.stop, 'stop'):
        return BeamDepthResult(current, round_state, (), 'stop', None)
    if not any(current.counts):
        return BeamDepthResult(current, round_state, (), 'exhausted', None)

    frontier = current.storage if paged else _rank_leading_frontiers(current.frontiers, calls.mesh)
    split = getattr(final_depth_call, 'uses_split_finalization', None)
    own_streams = (isinstance(round_state.streams.a, jax.ShapeDtypeStruct)
                   and (paged or (split is not None and split(round_state.streams))))
    state = reset_candidate_round_depth(round_state)
    storage_shape = frontier.locator.shape if paged else frontier.shape
    if storage_shape[0] != ranks or any(count > storage_shape[1] for count in current.counts):
        raise ValueError('published frontier count exceeds its padded capacity')

    state, jobs = run_sharded_frontier_depth(
        calls, pool, state, frontier, current.counts, weights, generators,
        # Solved records store the number of moves, while published.depth is
        # the number of already materialized parent layers (zero-based here).
        central, zobrist, depth=jnp.asarray([current.depth + 1], jnp.uint32),
        beam=beam, force=force, neutral=neutral, k1_table=k1_table,
        suffix_words=suffix_words, _own_stream_buffers=True, capture_jobs=capture_jobs)
    if _read_control_flag(state.error, 'error'):
        if own_streams:
            state = _park_owned_stream_buffers(state)
        return BeamDepthResult(current, state, jobs, 'error', None)
    solved_controls = _read_solved_controls(state)
    if np.any(solved_controls[:, 1] != 0):
        if solution_collection is not None:
            solution_collection.record_attempts(solved_controls)
        if own_streams:
            state = _park_owned_stream_buffers(state)
        return BeamDepthResult(current, state, jobs, 'solved_overflow', None)
    if stop_on_depth_hit and np.any(solved_controls[:, 2]):
        # The multirank first-solution policy drains every ring in this
        # depth. Fatal and raw overflow above take precedence over a hit.
        state = state._replace(stop=state.stop.at[:, 0, 0].set(1))
    if _read_control_flag(state.stop, 'stop'):
        if own_streams:
            state = _park_owned_stream_buffers(state)
        return BeamDepthResult(current, state, jobs, 'stop', None)
    if solution_collection is not None:
        collection_status = solution_collection.stage_depth(current, state, solved_controls)
        if collection_status is not None:
            if own_streams:
                state = _park_owned_stream_buffers(state)
            return BeamDepthResult(current, state, jobs, collection_status, None)
        if np.any(solved_controls[:, 2]):
            # Only the just-drained depth is live in the raw solved arena.
            state = state._replace(solved_control=jnp.zeros_like(state.solved_control))

    if paged:
        return _finish_paged_beam_depth(current, state, jobs, calls, final_depth_call,
                                       generators, beam, release_streams=own_streams)

    from .beam_final_materialization_round import GraphFinal
    if isinstance(generators, GraphTransitions):
        counts = jax.device_put(np.asarray(current.counts, np.uint32), NamedSharding(calls.mesh, P()))
        generators = GraphFinal(generators, counts)
    if own_streams:
        materialize, arguments = final_depth_call.prepare_epoch(
            state.streams, state.error, beam, frontier, generators, owned=True)
        # The selected requests now own the provenance. Keep only shapes for
        # the banks and histograms before allocating the private output arena.
        jax.block_until_ready(arguments)
        state = _park_owned_stream_buffers(state)
        outputs = materialize(
            *arguments, frontier, generators, reset_final_materialization_state(final_state_template))
    else:
        final_state = reset_final_materialization_state(final_state_template)
        outputs = final_depth_call(
            state.streams, state.error, beam, frontier, generators, final_state)
    if (not isinstance(outputs, tuple) or len(outputs) != 13
            or outputs[0].error.shape != state.error.shape
            or outputs[0].error.dtype != jnp.uint32):
        raise ValueError('final depth call returned an invalid materialization ABI')
    final_error = outputs[0].error
    final_diagnostics = FinalDepthDiagnostics(
        final_error, outputs[4], outputs[5], outputs[6], outputs[7],
        outputs[8], outputs[9], outputs[10], outputs[11], outputs[12],
        outputs[1], outputs[2], outputs[3])
    state = state._replace(
        error=jnp.maximum(state.error, final_error),
        stop=jnp.maximum(state.stop, final_error))
    if isinstance(generators, GraphFinal) and generators.table.extended_edges:
        published = final_depth_call.publish(current, outputs, extended_edges=True)
    else:
        published = final_depth_call.publish(current, outputs)
    if published is current:
        if _read_control_flag(state.error, 'error'):
            return BeamDepthResult(
                current, state, jobs, 'error', final_diagnostics)
        raise RuntimeError('final publication retained the old depth without an error flag')
    if published.depth != current.depth + 1:
        raise RuntimeError('final publication did not advance exactly one depth')
    status = 'exhausted' if not any(published.counts) else 'published'
    return BeamDepthResult(published, state, jobs, status, final_diagnostics)


# The CLI samples only after publication and history readiness. Ordinary
# callbacks can return anything else without changing the search horizon.
_SAMPLE_READY = object()


def _failed_depth_summary(result):
    """Read only retained controls, only after an unsuccessful timed step."""
    final = result.final_outputs
    if isinstance(final, FinalDepthDiagnostics):
        return {name: int(np.max(np.asarray(jax.device_get(getattr(final, name)))))
                for name in final._fields if name.endswith("_error")}
    streams = result.round_state.streams
    if not isinstance(streams.controls, jax.Array):
        return {}
    values, a, b, active = jax.device_get((
        streams.controls, streams.threshold_a, streams.threshold_b, streams.threshold_active))
    health = np.asarray(values)[..., 0].astype(np.int64)
    clean, dirty = health[:, :, :2], health[:, :, 2:4]
    used = clean + dirty
    slot = np.unravel_index(used.min(axis=-1).argmax(), used.shape[:2])
    r, s = map(int, slot)
    selected = (a if active[r, 0, 0] == 0 else b)[r, :, 0]
    return dict(rank=r, shard=s, clean_a=int(clean[r, s, 0]), clean_b=int(clean[r, s, 1]),
                dirty_a=int(dirty[r, s, 0]), dirty_b=int(dirty[r, s, 1]),
                busy_a=int(health[r, s, 4]), busy_b=int(health[r, s, 5]),
                dirty_sum=int(dirty.sum()), sticky_flags=int(np.count_nonzero(health[:, :, 7])),
                cutoff=int(selected[0]) if selected[1] else 0xffffffff)


def run_sharded_search(current, calls, pool, round_state,
                       final_state_template, weights, generators, central,
                       zobrist, *, max_depth, beam, force, neutral,
                       parents_per_slot, slot_count, k1_table=None,
                       suffix_words=None, solution_collection=None, stop_on_depth_hit=False,
                       on_depth=None, before_depth=None):
    """Repeat complete depth transitions until stop, exhaustion, error, or cap.

    The caller supplies a compiled scorer in ``calls``, model weights, and the
    configured final scratch template. Solved-record extraction, solution
    replay, checkpoint loading, and multi-host publication are separate APIs.
    A root factory transfers ownership of the initial frontier to this loop.
    """
    if not isinstance(calls, ShardedSearchCalls):
        raise TypeError('calls must be the result of make_sharded_search_calls')
    if type(max_depth) is not int or max_depth < 1:
        raise ValueError('max_depth must be a positive integer')
    if callable(current):
        current = current()
    initial_depth = current.depth
    # BeamSearchResult carries no per-ring S4 diagnostics. Retaining those
    # arrays for a wide depth costs rings * shards * 2 * 128 words per rank.
    # Explicit session.run_depth(capture_jobs=True) still provides them.
    capture_jobs = False
    reduce_first = getattr(calls.candidate_round, "reduce_first", False)
    sampled = False
    for _ in range(max_depth):
        if before_depth is not None:
            before_depth(current)
        if on_depth is not None:
            before = tuple(map(int, current.counts))
            previous_epoch = getattr(pool, "next_epoch", None)
            started = perf_counter()
        result = run_sharded_beam_depth(
            current, calls.frontier_calls, pool, round_state,
            calls.final_depth_call,
            final_state_template, weights, generators, central, zobrist,
            beam=beam, force=force, neutral=neutral,
            parents_per_slot=parents_per_slot, slot_count=slot_count,
            k1_table=k1_table, suffix_words=suffix_words, capture_jobs=capture_jobs,
            solution_collection=solution_collection, stop_on_depth_hit=stop_on_depth_hit)
        current, round_state = result.published, result.round_state
        if on_depth is not None:
            # This opt-in measurement ends only when the publication and
            # its history are usable. No frontier transfer, no ring polling.
            if result.status in ('published', 'exhausted'):
                jax.block_until_ready(current.storage if getattr(current, "storage", None) is not None
                                      else current.frontiers)
            wait = perf_counter()
            current.history.wait_for_transfers()
            end = perf_counter()
            measured = ({} if previous_epoch is None else
                        {"consumed_rings": int(pool.next_epoch - previous_epoch)})
            if result.status == "error":
                measured["failure_controls"] = _failed_depth_summary(result)
            signal = on_depth(dict(
                depth=int(current.depth), status=result.status, input_counts=before, **measured,
                counts=tuple(map(int, current.counts)), seconds=end - started,
                history_wait_seconds=end - wait))
            if (signal is _SAMPLE_READY and result.status == 'published'
                    and solution_collection is None):
                sampled = True
                break
        if solution_collection is not None:
            solution_collection.finish_depth(result.status)
            if result.status == 'published':
                continue
            return BeamSearchResult(
                current, round_state, result.status, current.depth - initial_depth,
                solution_collection.extraction())
        if result.status != 'published':
            max_solution_depth = current.depth + int(
                result.status in ('stop', 'error', 'solved_overflow'))
            solved = extract_solved_records(
                round_state, max_solution_depth=max_solution_depth,
                move_count=generators.shape[0], reduce_first=reduce_first)
            status = result.status
            if any(solved.overflow_by_rank) and status != 'error':
                status = 'solved_overflow'
            return BeamSearchResult(
                current, round_state, status,
                current.depth - initial_depth, solved)
    if solution_collection is not None:
        return BeamSearchResult(current, round_state, 'depth_limit', current.depth - initial_depth,
                                solution_collection.extraction())
    solved = extract_solved_records(
        round_state, max_solution_depth=current.depth,
        move_count=generators.shape[0], reduce_first=reduce_first)
    status = 'sample_limit' if sampled else 'depth_limit'
    if any(solved.overflow_by_rank):
        status = 'solved_overflow'
    return BeamSearchResult(current, round_state, status,
                            current.depth - initial_depth, solved)


def plan_sharded_search_budget(max_steps: int, touch_bfs_radius: int = 0) -> tuple[int, int]:
    """Return the forward depth limit and effective donor K1 radius."""
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError('max_steps must be a nonnegative integer')
    if type(touch_bfs_radius) is not int or not 0 <= touch_bfs_radius <= 12:
        raise ValueError('touch_bfs_radius must be an integer in [0, 12]')
    if max_steps == 0:
        return 0, 0
    radius = min(touch_bfs_radius, max_steps - 1)
    return max_steps - radius, radius


class ShardedSearchSession:
    """Reuse one compiled sharded call set for independent searches.

    Each ``search`` starts with a fresh history store and whole-search state.
    The compiled calls and bounded candidate-ring pool are retained. Searches
    on one session are serial because the ring pool has a single owner.
    """

    def __init__(self, *, calls, pool, round_state_template,
                 final_state_template, weights, generators, central, zobrist,
                 beam, force, neutral, parents_per_slot, slot_count,
                 k1_table=None, suffix_words=None, step_budget=None,
                 k1_neighborhood=None, frontier_codec=None, checked_root_only=False):
        self.calls = calls
        self.pool = pool
        self.round_state_template = round_state_template
        self.final_state_template = final_state_template
        self.weights = weights
        self.generators = generators
        self.central = central
        self.zobrist = zobrist
        self.beam = beam
        self.force = force
        self.neutral = neutral
        self.parents_per_slot = parents_per_slot
        self.slot_count = slot_count
        self.k1_table = k1_table
        self.suffix_words = suffix_words
        self._step_budget = step_budget
        self.k1_neighborhood = k1_neighborhood
        self.frontier_codec = frontier_codec
        self._checked_root_only = checked_root_only

    def _initial_depth(self, start, *, history=None):
        if self.frontier_codec is not None:
            from .beam_paged_publication import make_initial_paged_depth

            return make_initial_paged_depth(start, self.frontier_codec,
                self.calls.frontier_calls.mesh, self.final_state_template.frontier.shape[1],
                history=history)
        from .beam_final_depth import _rank_local_array
        from .beam_final_publication import PublishedBeamDepth
        from .beam_history import RankHistoryStore

        mesh = self.calls.frontier_calls.mesh
        template = self.final_state_template.frontier
        frontier = jnp.zeros_like(template, device=template.sharding)
        root, *peers = (_rank_local_array(frontier, mesh, rank) for rank in range(mesh.size))
        root = root.at[0, :start.size].set(jax.device_put(start, root.device))
        return PublishedBeamDepth(
            0, (root, *peers), (1,) + (0,) * len(peers),
            RankHistoryStore(world_size=mesh.size) if history is None else history)

    def _run_depths(self, current, state, max_depth, *, solution_collection=None,
                    stop_on_depth_hit=False, on_depth=None, before_depth=None):
        return run_sharded_search(
            current, self.calls, self.pool, state, self.final_state_template,
            self.weights, self.generators, self.central, self.zobrist,
            max_depth=max_depth, beam=self.beam, force=self.force,
            neutral=self.neutral, parents_per_slot=self.parents_per_slot,
            slot_count=self.slot_count, k1_table=self.k1_table,
            suffix_words=self.suffix_words, solution_collection=solution_collection,
            stop_on_depth_hit=stop_on_depth_hit, on_depth=on_depth, before_depth=before_depth)

    def _search_from_root(self, start, *, at_goal, history_directory=None, packed_ram=False,
                          solution_collection=None,
                          stop_on_depth_hit=False, on_depth=None, before_depth=None):
        from .beam_history import RankHistoryStore

        _, max_depth = self._step_budget
        history = RankHistoryStore(
            world_size=self.calls.frontier_calls.world_size, directory=history_directory,
            packed_ram=packed_ram)
        state = self._initialize_round_state()
        if at_goal or max_depth == 0:
            counts = (0,) * self.calls.frontier_calls.world_size
            solved = SolvedExtraction((), counts, (False,) * len(counts))
            status = 'already_at_goal' if at_goal else 'depth_limit'
            return BeamSearchResult(self._initial_depth(start, history=history), state, status, 0, solved)
        # Let the depth loop construct the root arena so its caller doesn't
        # retain a full third frontier after the first publication.
        return self._run_depths(lambda: self._initial_depth(start, history=history), state, max_depth,
                                solution_collection=solution_collection, stop_on_depth_hit=stop_on_depth_hit,
                                on_depth=on_depth, before_depth=before_depth)

    def search(self, frontiers, frontier_counts, *, max_depth=None, history_directory=None):
        """Run a new search from rank-local frontier buffers.

        A session prepared with ``max_steps`` uses that total move limit when
        called without ``max_depth``. An explicit ``max_depth`` selects the
        raw forward-depth search with its existing result contract.

        Validation happens before the session's ring pool or search state is
        touched. Every invocation receives a new ``RankHistoryStore`` and a
        zeroed whole-search state, so a prior stop or device fatal cannot leak
        into the next start.

        ``history_directory`` opts into file-backed accepted history. Each
        search receives a unique directory. This does not change device
        programs, parent indices, or routing.
        """
        from .beam_final_publication import PublishedBeamDepth
        from .beam_history import RankHistoryStore

        if self.frontier_codec is not None:
            raise ValueError('paged search requires a host root for exact recovery')
        if isinstance(self.generators, GraphTransitions):
            raise ValueError('graph search requires a checked vertex root')
        if self._checked_root_only:
            raise ValueError('orbit-specialized S2 requires the checked permutation root')

        budgeted = max_depth is None and self._step_budget is not None
        if budgeted:
            max_steps, max_depth = self._step_budget
        if type(max_depth) is not int or max_depth < 0:
            raise ValueError('max_depth must be a nonnegative integer')
        ranks = self.calls.frontier_calls.world_size
        frontiers, shape, devices = _validate_rank_local_frontiers(
            frontiers, self.calls.frontier_calls.mesh)
        expected_frontier = self.final_state_template.frontier
        if (shape != expected_frontier.shape[1:]
                or shape[1] != self.generators.shape[1]):
            raise ValueError(
                'frontier shape must match final scratch capacity and generator width')
        if (not isinstance(frontier_counts, (tuple, list))
                or len(frontier_counts) != ranks
                or any(type(count) is not int or count < 0 for count in frontier_counts)):
            raise ValueError('frontier_counts must contain one nonnegative integer per rank')
        counts = tuple(frontier_counts)
        if any(count > shape[0] for count in counts):
            raise ValueError('frontier count exceeds padded frontier capacity')
        root_count = sum(counts)
        if budgeted and root_count != 1:
            raise ValueError('max_steps search requires exactly one initial state')

        at_goal = False
        if root_count == 1:
            rank = counts.index(1)
            device = devices[rank]
            goal = next((shard.data for shard in self.central.addressable_shards
                         if shard.device == device and shard.data.shape == self.central.shape),
                        None)
            if goal is None:
                goal = jax.device_put(self.central, device)
            at_goal = bool(jax.device_get(jnp.all(frontiers[rank][0] == goal)))

        current = PublishedBeamDepth(
            0, frontiers, counts, RankHistoryStore(world_size=ranks, directory=history_directory))
        state = self._initialize_round_state()
        if at_goal or max_depth == 0:
            solved = SolvedExtraction((), (0,) * ranks, (False,) * ranks)
            status = 'already_at_goal' if at_goal else 'depth_limit'
            return BeamSearchResult(current, state, status, 0, solved)
        result = self._run_depths(current, state, max_depth)
        if budgeted and result.status not in ('error', 'solved_overflow') and result.solved.hits:
            initial, generators, goal = jax.device_get((frontiers[rank][0], self.generators,
                                                       self.central))
            replayed = replay_sharded_search_result(
                result, initial, generators, goal, k1_neighborhood=self.k1_neighborhood)
            if any(len(item.path.moves) > max_steps or not item.replay.reached_goal
                   for item in replayed):
                raise ValueError('solution failed exact replay or exceeded max_steps')
        return result

    def _initialize_round_state(self):
        template = self.round_state_template
        split = getattr(self.calls.final_depth_call, 'uses_split_finalization', None)
        defer = (isinstance(template.streams.a, jax.ShapeDtypeStruct)
                 and (self.frontier_codec is not None or (split is not None and split(template.streams))))
        return initialize_candidate_round_state(template, defer_stream_scratch=defer)

    def run_depth(self, current, round_state, *, capture_jobs=True):
        """Advance one frontier, optionally keeping its S4 job diagnostics."""
        return run_sharded_beam_depth(
            current, self.calls.frontier_calls, self.pool, round_state,
            self.calls.final_depth_call, self.final_state_template,
            self.weights, self.generators, self.central, self.zobrist,
            beam=self.beam, force=self.force, neutral=self.neutral,
            parents_per_slot=self.parents_per_slot, slot_count=self.slot_count,
            k1_table=self.k1_table, suffix_words=self.suffix_words, capture_jobs=capture_jobs)


def prepare_sharded_search_session(calls, *, ring_count,
                                   round_state_template, final_state_template,
                                   weights, generators, central, zobrist, beam,
                                   force, neutral, parents_per_slot, slot_count,
                                   k1_table=None, suffix_words=None, sparse_s2=False,
                                   max_steps=None, touch_bfs_radius=0,
                                   k1_neighborhood=None, touch_bfs_max_entries=1_048_576,
                                   frontier_codec=None, _checked_fixed=(), _checked_equal=(),
                                   _s2_reference_move=None, _checked_graph=None):
    """Bind compiled search calls, scratch templates, and model inputs.

    Build ``calls`` with :func:`make_sharded_search_calls` after preparing the
    model once. The returned session can run multiple starting frontiers of the
    same compiled shapes without rebuilding those calls. With ``sparse_s2``,
    prepare the fixed immediate-child hash and goal tables once for the session.
    For a total ``max_steps`` limit, use :func:`plan_sharded_search_budget`
    before constructing the calls. Bind the matching host neighborhood for
    a positive effective K1 radius, or immediate-child calls at radius zero.
    """
    from .beam_candidate_outer_ring import CandidateOuterRingPool

    if not isinstance(calls, ShardedSearchCalls):
        raise TypeError('calls must be the result of make_sharded_search_calls')
    frontier_calls = calls.frontier_calls
    ranks = getattr(frontier_calls, 'world_size', None)
    capacity = getattr(frontier_calls, 'candidate_capacity', None)
    mesh = getattr(frontier_calls, 'mesh', None)
    if (type(ranks) is not int or mesh is None or mesh.size != ranks
            or type(capacity) is not int):
        raise ValueError('compiled search calls have invalid rank or capacity metadata')
    if (type(ring_count) is not int or ring_count < 1
            or type(parents_per_slot) is not int or parents_per_slot < 1
            or parents_per_slot != frontier_calls.parents_per_slot
            or type(slot_count) is not int or slot_count < 1
            or slot_count != frontier_calls.slot_count):
        raise ValueError('session ring geometry does not match the compiled calls')
    round_leaves = jax.tree_util.tree_leaves(round_state_template)
    if (not isinstance(round_state_template, CandidateRoundState)
            or not round_leaves
            or any(not isinstance(value, _STATE_TEMPLATE_TYPES) or value.ndim == 0
                   or value.shape[0] != ranks for value in round_leaves)):
        raise ValueError('round_state_template must have one leading entry per rank')
    final_frontier = getattr(final_state_template, 'frontier', None)
    final_leaves = jax.tree_util.tree_leaves(final_state_template)
    if (not isinstance(final_frontier, _STATE_TEMPLATE_TYPES) or final_frontier.ndim != 3
            or final_frontier.shape[0] != ranks
            or final_frontier.dtype != jnp.uint8
            or final_frontier.shape[1] < 128 or final_frontier.shape[1] % 128
            or not final_leaves or any(not isinstance(value, _STATE_TEMPLATE_TYPES)
                                or value.ndim == 0 or value.shape[0] != ranks
                                for value in final_leaves)):
        raise ValueError('final_state_template must have one leading entry per rank')
    if isinstance(generators, GraphTransitions):
        if (generators.move_count != frontier_calls.move_count or sparse_s2 or frontier_codec
                or k1_neighborhood is not None or generators is not weights):
            raise ValueError('graph calls require a single checked transition table')
    elif (not isinstance(generators, jax.Array) or generators.ndim != 2
            or generators.shape[0] != frontier_calls.move_count
            or generators.dtype != jnp.int32):
        raise ValueError('generators must be int32 [compiled_move_count,state_width]')
    width = generators.shape[1]
    if (not isinstance(central, jax.Array) or central.shape != (width,)
            or central.dtype != jnp.uint8):
        raise ValueError('central must be a uint8 state of the generator width')
    if (not isinstance(zobrist, (jax.Array, np.ndarray) if sparse_s2 else jax.Array) or zobrist.ndim != 2
            or zobrist.shape[0] != 4 or zobrist.shape[1] % width
            or not 1 <= zobrist.shape[1] // width <= 256
            or zobrist.dtype != jnp.uint32):
        raise ValueError('zobrist must be uint32 [4,state_width*class_count]')
    if (not isinstance(beam, jax.Array) or beam.shape != (2, 128)
            or beam.dtype != jnp.uint32):
        raise ValueError('beam must be uint32 [2,128]')
    if (not isinstance(force, jax.Array) or force.shape != (1,)
            or force.dtype != jnp.uint32):
        raise ValueError('force must be uint32 [1]')
    if (not isinstance(neutral, jax.Array)
            or neutral.shape != (8, capacity) or neutral.dtype != jnp.uint32):
        raise ValueError('neutral must be uint32 [8,candidate_capacity]')

    step_budget = None
    if max_steps is not None:
        from .beam_k1_neighborhood import K1Neighborhood, check_touch_budget

        forward_depth, radius = plan_sharded_search_budget(max_steps, touch_bfs_radius)
        step_budget = (max_steps, forward_depth)
        if k1_table is not None or suffix_words is not None or frontier_calls.has_suffix_words:
            raise ValueError('max_steps search accepts only the prepared K1 neighborhood')
        check_touch_budget(frontier_calls.move_count if radius else 0, radius, touch_bfs_max_entries)
        if radius:
            if (not isinstance(k1_neighborhood, K1Neighborhood)
                    or k1_neighborhood.radius != radius):
                raise ValueError('K1 neighborhood must match the effective touch-BFS radius')
            if (k1_neighborhood.table.count != len(k1_neighborhood.suffix_by_hash)
                    or k1_neighborhood.table.count > touch_bfs_max_entries):
                raise ValueError('K1 membership count differs from the accepted suffix set')
            if k1_neighborhood.table.bucket_count != frontier_calls.bucket_count:
                raise ValueError('K1 neighborhood buckets must match the compiled sharded calls')
            k1_table = jax.device_put(k1_neighborhood.table.words, NamedSharding(mesh, P()))
        elif k1_neighborhood is not None or frontier_calls.has_k1_table:
            raise ValueError('effective touch-BFS radius zero requires immediate-child calls')
    elif k1_neighborhood is not None or touch_bfs_radius != 0:
        raise ValueError('a K1 neighborhood and touch_bfs_radius require max_steps')

    if (k1_table is not None) != frontier_calls.has_k1_table:
        raise ValueError('K1 table presence must match the compiled sharded calls')
    if (suffix_words is not None) != frontier_calls.has_suffix_words:
        raise ValueError('suffix table presence must match the compiled sharded calls')
    if sparse_s2:
        if k1_table is not None or suffix_words is not None:
            raise ValueError('sparse S2 requires immediate-child goal checking')
        from .beam_stream2_sparse import prepare_sparse_hash_inputs

        hash_inputs = prepare_sparse_hash_inputs(
            *jax.device_get((generators, central, zobrist)),
            _checked_fixed=_checked_fixed, _checked_equal=_checked_equal,
            reference_move=_s2_reference_move, _checked_graph=_checked_graph)
        zobrist = jax.device_put(hash_inputs, NamedSharding(mesh, P()))

    pool = CandidateOuterRingPool(
        ring_count=ring_count, candidate_capacity=capacity, rank_count=ranks)
    return ShardedSearchSession(
        calls=calls, pool=pool, round_state_template=round_state_template,
        final_state_template=final_state_template, weights=weights,
        generators=generators, central=central, zobrist=zobrist, beam=beam,
        force=force, neutral=neutral, parents_per_slot=parents_per_slot,
        slot_count=slot_count, k1_table=k1_table, suffix_words=suffix_words,
        step_budget=step_budget, k1_neighborhood=k1_neighborhood, frontier_codec=frontier_codec,
        checked_root_only=bool(sparse_s2 and (
            _checked_fixed or _checked_equal or hash_inputs.columns is not None)))
