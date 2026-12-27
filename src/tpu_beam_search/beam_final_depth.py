"""Frozen final selection through checked private frontier/history outputs."""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl

from .beam_final_selection import make_final_selection_call, resolve_final_selection_capacity
from .beam_final_chunk import IndexedFinalPayload
from .beam_final_delivery import pallas_final_delivery_plan
from .beam_final_delivery_exchange import pallas_prepare_delivery_exchange
from .beam_final_freeze import FrozenFinalView
from .beam_final_materialization_epochs import make_final_materialization_epochs
from .beam_final_materialization_round import (
    FinalMaterializationState, GraphFinal, final_wire_width, use_indexed_final_rows,
)
from .beam_final_response import final_response_history_offset
from .beam_checked_history_export import make_sharded_checked_history_export
from .beam_state_width_bridge import (
    pallas_expand_generator_rows,
    pallas_expand_state_rows,
)


_COMPACT_FINAL_BANK_SPAN = 32768
_FUSED_FINAL_SELECTION_LIMIT = 1 << 23
_FUSED_PAGED_SELECTION_LIMIT = 1 << 26


def paged_split_boundary(shards, bank):
    """Last K before eligible selection snapshots can retire their banks."""
    compact = 2 * shards * _COMPACT_FINAL_BANK_SPAN if bank > _COMPACT_FINAL_BANK_SPAN else 0
    return max(_FUSED_PAGED_SELECTION_LIMIT, compact)


def uses_split_paged_selection_geometry(shards, bank, max_beam_count):
    """Static storage decision shared with the host capacity planner."""
    return (max_beam_count is not None
            and max_beam_count > paged_split_boundary(shards, bank)
            and 2 * shards * bank > _FUSED_PAGED_SELECTION_LIMIT)


def uses_split_wide_selection_geometry(shards, bank, capacity):
    return (capacity is not None and capacity > _FUSED_FINAL_SELECTION_LIMIT
            and 2 * shards * bank > _FUSED_FINAL_SELECTION_LIMIT)


def _owner_prefix_width(width, ranks, maximum):
    """Cheapest legal power-of-two prefix strictly above the balanced share.

    An exactly full balanced share leaves no room for even one extra
    winner. A prefix is always speculative. The complete tail participates
    in a mesh vote before any rank uses the smaller routing program.
    """
    if maximum is None or ranks == 1:
        return width
    return min(width, max(128, 1 << (maximum // ranks).bit_length()))


def _rank_local_array(value, mesh, rank):
    """Return a leading-axis rank shard on its original device.

    Indexing a mesh-sharded JAX array with ``value[rank]`` leaves a replicated
    ``NamedSharding`` result.  Final publication needs one single-device value
    per rank so the next depth can assemble the leading mesh axis without a
    host copy or an implicit all-device replication.
    """
    if (not isinstance(value, jax.Array) or value.ndim < 1
            or value.shape[0] != mesh.size
            or type(rank) is not int or not 0 <= rank < mesh.size):
        raise ValueError('rank-local extraction requires a rank-leading JAX array')
    devices = tuple(np.asarray(mesh.devices, dtype=object).reshape(-1))
    if len(devices) != mesh.size:
        raise ValueError('rank-local extraction requires one device per mesh rank')
    device = devices[rank]
    matches = [shard for shard in value.addressable_shards if shard.device == device]
    if len(matches) != 1:
        raise ValueError(f'rank {rank} does not have exactly one addressable output shard')
    shard = matches[0]
    if mesh.size == 1 and shard.data.shape == value.shape:
        return shard.data[0]
    leading = shard.index[0]
    if (not isinstance(leading, slice) or leading.start != rank
            or leading.stop != rank + 1 or shard.data.shape[0] != 1):
        raise ValueError(f'rank {rank} output shard does not own its leading-axis slice')
    return shard.data[0]


def make_final_depth_call(mesh, *, state_len, move_count,
                          max_beam_count=None,selection_capacity=None,
                          final_chunk_width=128,final_birth_placement=False,
                          compact_delivery_metadata=True,
                          interpret=False):
    """Execute final selection, routing and both materialization streams.

    The resident inputs must already be frozen after S4/S5 work and DMA drains.
    The returned state remains private until the host publication boundary
    accepts it. This function does not construct or reuse scratch arenas.
    Bounded stream finalization can use projected delivery metadata when
    frontier and history are produced together from parent requests.
    """
    select=make_final_selection_call(
        mesh,max_beam_count=max_beam_count,
        selection_capacity=selection_capacity,interpret=interpret)

    def joint_history(kernel_width):
        return (final_birth_placement and mesh.size>1
            and final_response_history_offset(state_len)+3<=kernel_width//4)

    def prepare_delivery(packed,keep,error,counts,*,history_from_requests,
                         include_balance_intervals=False,reuse_packed=False):
        plan=pallas_final_delivery_plan(packed,keep,error,
            birth_counts=counts if final_birth_placement else None,
            history_from_requests=history_from_requests,reuse_packed=reuse_packed,
            world_size=mesh.size,interpret=interpret)
        prepared=pallas_prepare_delivery_exchange(plan,
            world_size=mesh.size,include_balance_intervals=include_balance_intervals,
            interpret=interpret)
        return prepared,plan.target_counts

    def materialize_prepared(prepared,target_count_tile,parents,generators,state):
        history_from_requests=joint_history(final_wire_width(generators))
        chunk_width = min(final_chunk_width, prepared[0].shape[1])
        epochs=make_final_materialization_epochs(mesh,state_len=state_len,
            move_count=move_count,request_capacity=prepared[0].shape[1],
            history_capacity=128 if history_from_requests else prepared[2].shape[1],
            chunk_width=chunk_width,direct_local=final_birth_placement,
            history_from_requests=history_from_requests,interpret=interpret)
        target_counts=target_count_tile[0,:mesh.size]
        rank=jnp.int32(0) if mesh.size==1 else lax.axis_index('core')
        local_count=jnp.sum(jnp.where(jnp.arange(128)==rank,
            target_count_tile[0,:],jnp.uint32(0)).astype(jnp.int32)).astype(
                jnp.uint32)[None]
        state,response_error,history_error=epochs(
            state,parents,generators,prepared,target_counts,local_count)
        return state,target_counts,response_error,history_error

    def materialize(packed,keep,error,counts,threshold,parents,generators,state):
        prepared,target_count_tile=prepare_delivery(
            packed,keep,error,counts,history_from_requests=joint_history(final_wire_width(generators)))
        state,target_counts,response_error,history_error=materialize_prepared(
            prepared,target_count_tile,parents,generators,state)
        return (state,target_counts,keep,counts,response_error,history_error,
                error,prepared[4],threshold)

    def call(a,b,controls,threshold,beam,prior_error,parents,generators,state):
        selected = select(a,b,controls,threshold,beam,prior_error)
        return materialize(*selected,threshold,parents,generators,state)

    def select_frozen(freeze, stream_state, beam, prior_error, *, history_from_requests):
        if prior_error.shape != (1,128) or prior_error.dtype != jnp.uint32:
            raise ValueError('prior_error must be uint32 [1,128]')
        if compact_delivery_metadata and max_beam_count is not None and history_from_requests:
            freeze = getattr(freeze, 'for_delivery', freeze)
        consume = getattr(freeze, 'with_consumer', None)
        span = _COMPACT_FINAL_BANK_SPAN
        compact_slots = stream_state.a.shape[0] * span
        if (consume is not None and max_beam_count is not None
                and stream_state.a.shape[2] > span
                and max_beam_count <= 2 * compact_slots):
            # Keep compact and wide branches at the same output shape.
            # The locator view holds only one virtual bank per shard.
            return consume(
                stream_state, beam, prior_error, select.from_resident, compact_span=span,
                consume_locators=(select.from_locators if max_beam_count <= compact_slots else None))
        frozen = freeze(stream_state, beam, prior_error)
        selected = select.from_resident(frozen.records, frozen.counts, frozen.threshold,
                                        beam, frozen.error)
        return selected, frozen.threshold, frozen.flush_error

    def from_stream_round(stream_round_call,stream_state,beam,prior_error,
                          parents,generators,state):
        """Select from one exact A/B snapshot after the candidate-ring drain."""
        if prior_error.shape != (1,128) or prior_error.dtype != jnp.uint32:
            raise ValueError('prior_error must be uint32 [1,128]')
        freeze = getattr(stream_round_call, 'freeze_final_resident', None)
        if freeze is not None:
            selected, threshold, flush_error = select_frozen(
                freeze, stream_state, beam, prior_error,
                history_from_requests=joint_history(final_wire_width(generators)))
            outputs = materialize(*selected,threshold,parents,generators,state)
            return (*outputs,prior_error,flush_error)

        # Direct/fixture callers may still supply a preflight-style flush.
        flush=getattr(stream_round_call,'flush_final_threshold',None)
        if flush is None:
            raise ValueError('stream_round_call must expose freeze_final_resident or flush_final_threshold')
        frozen,flush_error=flush(stream_state,beam)
        if (flush_error.shape != (1,128) or flush_error.dtype != jnp.uint32
                or frozen.threshold_a.shape != (2,128)
                or frozen.threshold_b.shape != (2,128)
                or frozen.threshold_active.shape != (1,128)):
            raise ValueError('invalid exact-flush result')

        selected=jnp.where(frozen.threshold_active[0,0] == 0,
                           frozen.threshold_a,frozen.threshold_b)
        threshold=jnp.where(selected[1,0] != 0,selected[0,0],
                            jnp.uint32(0xffffffff))[None]

        def merge_error(prior,flush_error,out):
            bad=(prior[0,0] != 0)|(flush_error[0,0] != 0)
            out[...] = jnp.where(jnp.arange(128)[None] == 0,
                                 bad.astype(jnp.uint32),jnp.uint32(0))
        combined_error=pl.pallas_call(merge_error,
            out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
            interpret=interpret,name='beam_final_depth_flush_error')(
                prior_error,flush_error)
        outputs=call(frozen.a,frozen.b,frozen.controls,threshold,beam,
                     combined_error,parents,generators,state)
        return (*outputs,prior_error,flush_error)

    call.from_stream_round=from_stream_round
    call.select_frozen = select_frozen
    call.select_resident = select.from_resident
    call.prepare_delivery = prepare_delivery
    call.materialize_prepared = materialize_prepared
    call.joint_history = joint_history
    call.final_chunk_width=final_chunk_width
    return call


def make_sharded_final_depth_call(mesh, stream_round_call, *, state_specs,
                                  state_len, move_count,max_beam_count=None,
                                  selection_capacity=None,final_chunk_width=128,
                                  final_birth_placement=False,compact_delivery_metadata=True,
                                  paged_capacity=None, interpret=False, packed_move_plan=None,
                                  deferred_response_rows=None):
    """Wrap exact finalization in the same rank-leading ``shard_map`` ABI.

    ``stream_state``, ``prior_error``, ``parents`` and each private materializing
    arena are rank-leading arrays. The beam, generators, and exchanged global
    counts are replicated. ``publish`` passes completed rank-local outputs to
    the existing single-host atomic frontier/history boundary.
    """
    if (not isinstance(getattr(mesh, 'size', None), int) or mesh.size < 1
            or 'core' not in getattr(mesh, 'axis_names', ())):
        raise ValueError("mesh must have a 'core' axis and at least one rank")
    if packed_move_plan is not None and paged_capacity is None:
        raise ValueError('packed move plan requires paged finalization')
    stream_specs = getattr(state_specs, 'streams', state_specs)
    from jax.sharding import PartitionSpec as P

    final = make_final_depth_call(
        mesh, state_len=state_len, move_count=move_count,
        max_beam_count=max_beam_count,selection_capacity=selection_capacity,
        final_chunk_width=final_chunk_width,
        final_birth_placement=final_birth_placement,
        compact_delivery_metadata=compact_delivery_metadata,
        interpret=interpret)
    final_state_specs = FinalMaterializationState(*(P('core') for _ in range(7)))
    history_export = make_sharded_checked_history_export(mesh, move_count=move_count)
    extended_export = (make_sharded_checked_history_export(
        mesh, move_count=move_count, extended_edges=True) if move_count == 1 << 8 else None)
    ranked = P('core', None, None)
    output_specs = (final_state_specs, P(), P(), P(), ranked, ranked, ranked,
                    ranked, P('core'), ranked, ranked, ranked, ranked)

    def materialize_width(parents, generators):
        source_width = max(parents.shape[-1], final_wire_width(generators), state_len + 4)
        return ((source_width + 127) // 128) * 128

    def materialize_inputs(parents, generators, final_state):
        local_parents = parents[0]
        local_state = jax.tree.map(lambda value: value[0], final_state)
        if isinstance(generators, GraphFinal):
            # Lookup stays on compact birth rows. Expand only outbound responses.
            return local_parents, generators, local_state
        kernel_width = materialize_width(parents, generators)
        indexed_rows = use_indexed_final_rows(
            final_state.frontier.shape[1], direct_local=final_birth_placement,
            history_from_requests=final.joint_history(kernel_width))
        if local_parents.shape[1] != kernel_width and not indexed_rows:
            local_parents = pallas_expand_state_rows(
                local_parents, state_len=state_len, kernel_width=kernel_width,
                interpret=interpret,
            )
        local_generators = generators
        if generators.shape[1] != kernel_width:
            local_generators = pallas_expand_generator_rows(
                generators, state_len=state_len, kernel_width=kernel_width,
                interpret=interpret,
            )
        return local_parents, local_generators, local_state

    def rank_outputs(outputs):
        (result, target_counts, keep, counts, response_error, history_error,
         selection_error, delivery_error, exact_threshold, prior_error,
         flush_error) = outputs
        result = jax.tree.map(lambda value: value[None, ...], result)
        return (result, target_counts, keep, counts,
                response_error[None, ...], history_error[None, ...],
                selection_error[None, ...], delivery_error[None, ...],
                exact_threshold, prior_error[None, ...], flush_error[None, ...],
                result.response_control, result.history_control)

    def local(stream_state, prior_error, beam, parents, generators, final_state):
        local_stream_state = jax.tree.map(lambda value: value[0], stream_state)
        return rank_outputs(final.from_stream_round(
            stream_round_call, local_stream_state, beam, prior_error[0],
            *materialize_inputs(parents, generators, final_state)))

    distributed = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(stream_specs, ranked, P(), ranked, P(), final_state_specs),
        out_specs=output_specs,
        check_vma=False,
    )
    fused = jax.jit(distributed)
    call = fused

    capacity = resolve_final_selection_capacity(max_beam_count, selection_capacity)
    freeze = getattr(stream_round_call, 'freeze_final_resident', None)
    if freeze is not None and capacity is not None and capacity > _FUSED_FINAL_SELECTION_LIMIT:
        selection_specs = (ranked, P(), ranked, P(), P('core'), ranked)

        def make_wide_selection(history_from_requests):
            def select_wide_local(stream_state, prior_error, beam):
                local_streams = jax.tree.map(lambda value: value[0], stream_state)
                selected, threshold, flush_error = final.select_frozen(
                    freeze, local_streams, beam, prior_error[0],
                    history_from_requests=history_from_requests)
                packed, keep, selection_error, counts = selected
                return packed[None], keep, selection_error[None], counts, threshold, flush_error[None]

            return jax.jit(jax.shard_map(
                select_wide_local, mesh=mesh, in_specs=(stream_specs, ranked, P()),
                out_specs=selection_specs, check_vma=False))

        select_wide = {mode: make_wide_selection(mode) for mode in (False, True)}
        diagnostic_specs = selection_specs[1:]

        def make_wide_delivery(history_from_requests):
            request_specs = IndexedFinalPayload(ranked, ranked) if history_from_requests else ranked
            history_specs = None if history_from_requests else ranked
            prepared_specs = (request_specs, ranked, history_specs, ranked, ranked)

            def prepare_wide_local(packed, keep, selection_error, counts):
                prepared, target_count_tile = final.prepare_delivery(
                    packed[0], keep, selection_error[0], counts,
                    history_from_requests=history_from_requests)
                return jax.tree.map(lambda value: value[None, ...], prepared), target_count_tile

            def materialize_epoch_local(prepared, target_count_tile, diagnostics, prior_error,
                                        parents, generators, final_state):
                keep, selection_error, counts, threshold, flush_error = diagnostics
                local_prepared = jax.tree.map(lambda value: value[0], prepared)
                state, targets, response_error, history_error = final.materialize_prepared(
                    local_prepared, target_count_tile,
                    *materialize_inputs(parents, generators, final_state))
                return rank_outputs((state, targets, keep, counts, response_error, history_error,
                                     selection_error[0], local_prepared[4], threshold,
                                     prior_error[0], flush_error[0]))

            prepare_wide = jax.jit(jax.shard_map(
                prepare_wide_local, mesh=mesh, in_specs=selection_specs[:4],
                out_specs=(prepared_specs, P()), check_vma=False))
            epoch_map = jax.shard_map(
                materialize_epoch_local, mesh=mesh,
                in_specs=(prepared_specs, P(), diagnostic_specs, ranked, ranked, P(), final_state_specs),
                out_specs=output_specs, check_vma=False)
            return prepare_wide, jax.jit(epoch_map), jax.jit(epoch_map, donate_argnums=(6,))

        delivery_wide = {mode: make_wide_delivery(mode) for mode in (False, True)}

        def uses_split_finalization(stream_state):
            shards, _, bank_capacity = stream_state.a.shape[1:]
            return uses_split_wide_selection_geometry(shards, bank_capacity, capacity)

        def prepare_epoch(stream_state, prior_error, beam, parents, generators, *, owned=False):
            # Neither full-width resident A/B nor delivery planning is part of
            # the epoch executable. All intermediate arrays stay on the mesh.
            joint = final.joint_history(materialize_width(parents, generators))
            packed, keep, selection_error, counts, threshold, flush_error = select_wide[joint](
                stream_state, prior_error, beam)
            prepare, materialize_epochs, materialize_owned = delivery_wide[joint]
            prepared, target_count_tile = prepare(packed, keep, selection_error, counts)
            del packed
            arguments = (prepared, target_count_tile,
                         (keep, selection_error, counts, threshold, flush_error), prior_error)
            return (materialize_owned if owned else materialize_epochs), arguments

        def call(stream_state, prior_error, beam, parents, generators, final_state):
            if not uses_split_finalization(stream_state):
                return fused(stream_state, prior_error, beam, parents, generators, final_state)
            materialize_epochs, arguments = prepare_epoch(
                stream_state, prior_error, beam, parents, generators)
            return materialize_epochs(
                *arguments, parents, generators, final_state)

        call.uses_split_finalization = uses_split_finalization
        call.prepare_epoch = prepare_epoch

    if paged_capacity is not None:
        from .beam_final_paged_delivery import make_paged_final_delivery

        from .beam_cube555_frontier_codec import CUBE555_LOGICAL_BYTES

        if (not final_birth_placement or freeze is None
                or not 1 <= state_len <= CUBE555_LOGICAL_BYTES or not 1 <= move_count <= 256):
            raise ValueError('paged finalization requires orbit-packed birth placement')

        def select_paged_local(streams, prior, beam):
            local_streams = jax.tree.map(lambda value: value[0], streams)
            selected, threshold, flush_error = final.select_frozen(
                freeze, local_streams, beam, prior[0], history_from_requests=True)
            packed, keep, error, counts = selected
            return packed[None], keep, error[None], counts, threshold, flush_error[None]

        def prepare_paged_local(packed, keep, error, counts, *, reuse_packed=False):
            def route(rows):
                return final.prepare_delivery(
                    rows, keep, error[0], counts, history_from_requests=True,
                    include_balance_intervals=True, reuse_packed=reuse_packed)

            rows = packed[0]
            width = rows.shape[1]
            short = _owner_prefix_width(width, mesh.size, max_beam_count)
            if not reuse_packed and rows.shape[0] == 6 and short < width:
                # The owner can hold more than the average share. Check
                # validity on every rank before the birth all-gather.
                wide = jnp.any(rows[-1, short:] != 0) | (error[0, 0, 0] != 0)
                wide = lax.pmax(wide.astype(jnp.int32), 'core') != 0

                def route_prefix():
                    result, targets = route(rows[:, :short])
                    requests, *controls = result
                    padding = ((0, 0), (0, width - short))
                    words = jnp.pad(requests.words, padding)
                    # An unused ordinal points one past the full consumer ABI.
                    ordinals = jnp.where(requests.ordinals == short, jnp.uint32(width),
                                         requests.ordinals)
                    ordinals = jnp.pad(ordinals, padding, constant_values=width)
                    return (IndexedFinalPayload(words, ordinals), *controls), targets

                prepared, target_tile = lax.cond(wide, lambda: route(rows), route_prefix)
            else:
                prepared, target_tile = route(rows)
            return jax.tree.map(lambda value: value[None, ...], prepared), target_tile

        paged_stream_specs = (stream_specs._replace(hist_a=None, hist_b=None)
                              if hasattr(stream_specs, 'hist_a') else stream_specs)
        paged_selection = jax.jit(jax.shard_map(
            select_paged_local, mesh=mesh, in_specs=(paged_stream_specs, ranked, P()),
            out_specs=(ranked, P(), ranked, P(), P('core'), ranked), check_vma=False))
        route_in_specs = (ranked, P(), ranked, P())
        route_out_specs = ((IndexedFinalPayload(ranked, ranked), ranked, None, ranked, ranked, ranked), P())
        paged_routing = jax.jit(jax.shard_map(
            prepare_paged_local, mesh=mesh, in_specs=route_in_specs,
            out_specs=route_out_specs, check_vma=False))

        def prepare_owned_paged_local(packed, keep, error, counts):
            return prepare_paged_local(packed, keep, error, counts, reuse_packed=True)

        # Only the compacted private array can be donated. The accepted
        # frontier and its associated history are still live during routing.
        owned_paged_routing = jax.jit(jax.shard_map(
            prepare_owned_paged_local, mesh=mesh, in_specs=route_in_specs,
            out_specs=route_out_specs, check_vma=False), donate_argnums=(0,))
        stage_paged, apply_paged = make_paged_final_delivery(
            mesh, capacity=paged_capacity, final_chunk_width=final_chunk_width,
            move_count=move_count, include_balance_intervals=True, interpret=interpret,
            packed_move_plan=packed_move_plan, deferred_rows=deferred_response_rows)

        def route_paged_selection(packed, keep, error, counts, threshold, flush_error, *, routing=paged_routing):
            prepared, target_tile = routing(packed, keep, error, counts)
            return prepared, target_tile, (keep, error, counts, threshold, flush_error)

        def prepare_paged(streams, prior, beam):
            resident = streams._replace(hist_a=None, hist_b=None)
            return route_paged_selection(*paged_selection(resident, prior, beam))

        project_resident = getattr(freeze, 'for_delivery', None)

        def uses_split_paged_selection(streams):
            shards, _, bank = streams.a.shape[1:]
            # Keep the existing compact-span path and fused outputs through
            # 2**26 slots. Larger owned snapshots can outlive their input banks.
            return (compact_delivery_metadata and project_resident is not None
                    and uses_split_paged_selection_geometry(shards, bank, max_beam_count))

        def freeze_paged_local(streams, prior, beam):
            local = jax.tree.map(lambda value: value[0], streams)
            view = project_resident(local, beam, prior[0])
            return FrozenFinalView(view.records[None], view.counts[None], view.threshold,
                                   view.error[None], view.flush_error[None])

        frozen_specs = FrozenFinalView(ranked, ranked, P('core'), ranked, ranked)
        paged_freeze = jax.jit(jax.shard_map(
            freeze_paged_local, mesh=mesh, in_specs=(paged_stream_specs, ranked, P()),
            out_specs=frozen_specs, check_vma=False))

        def compact_paged_local(view, beam):
            packed, keep, error, counts = final.select_resident(
                view.records[0], view.counts[0], view.threshold, beam, view.error[0],
                compact_ordinals=True)
            return packed[None], keep, error[None], counts

        paged_compact = jax.jit(jax.shard_map(
            compact_paged_local, mesh=mesh, in_specs=(frozen_specs, P()),
            out_specs=(ranked, P(), ranked, P()), check_vma=False))

        def freeze_paged_resident(streams, prior, beam):
            return paged_freeze(streams._replace(hist_a=None, hist_b=None), prior, beam)

        def prepare_frozen_paged(frozen, beam):
            """Consume the private snapshot before preparing request routing."""
            try:
                packed, keep, error, counts = paged_compact(frozen, beam)
                jax.block_until_ready(packed)
            finally:
                frozen.records.delete()
            return route_paged_selection(packed, keep, error, counts, frozen.threshold, frozen.flush_error,
                                         routing=owned_paged_routing)

        call.prepare_paged = prepare_paged
        call.uses_split_paged_selection = uses_split_paged_selection
        call.freeze_paged_resident = freeze_paged_resident
        call.prepare_frozen_paged = prepare_frozen_paged
        call.paged_routing = paged_routing
        call.owned_paged_routing = owned_paged_routing
        call.stage_paged = stage_paged
        call.apply_paged = apply_paged

    def states_by_rank(states):
        return tuple(
            jax.tree.map(lambda value: _rank_local_array(value, mesh, rank), states)
            for rank in range(mesh.size)
        )

    def publish(current, outputs, *, extended_edges=False):
        from .beam_final_publication import commit_final_epoch_states

        states, target_counts, *_ = outputs
        if extended_edges:
            if extended_export is None:
                raise ValueError('extended graph edges require the full route byte')
            # Parent is the high word. All source and edge groups below the
            # next parent must fit the same exclusive uint64 bound.
            bounds = np.asarray([(0, count) for count in current.counts], dtype=np.uint32)
            export = extended_export
        else:
            bounds = np.asarray([(count & 0xffffffff, count >> 32) for count in current.counts],
                                dtype=np.uint32)
            export = history_export
        history, invalid = export(states.history, target_counts, bounds)
        return commit_final_epoch_states(
            current,
            states_by_rank=states_by_rank(states),
            target_counts=target_counts,
            move_count=move_count,
            history_by_rank=tuple(_rank_local_array(history, mesh, rank)
                                  for rank in range(mesh.size)),
            history_validation_error=invalid,
            interpret=interpret,
            mesh=mesh,
        )

    call.states_by_rank = states_by_rank
    call.publish = publish
    call.max_beam_count = max_beam_count
    call.selection_capacity = selection_capacity
    call.final_chunk_width = final_chunk_width
    return call
