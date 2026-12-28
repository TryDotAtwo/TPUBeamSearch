"""One serialized paired-delivery epoch and its bounded response subepochs."""
from typing import NamedTuple
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_final_delivery_exchange import make_delivery_chunk_call
from .beam_final_history_consumer import make_final_history_consumer, scatter_checked_final_history
from .beam_final_materialize import pallas_materialize_local_final, pallas_materialize_final
from .beam_final_receive import partition_final_requests
from .beam_final_response import final_response_history_offset, pallas_unpack_response
from .beam_final_response_plan import pallas_final_response_plan
from .beam_final_response_chunk import make_final_response_chunk_call
from .beam_final_response_consumer import make_final_response_consumer
from .beam_final_response_routing import pallas_prepare_final_response_exchange, prepare_response_planes
from .beam_final_scatter import scatter_checked_final_rows
from .beam_final_streaming_coverage import pallas_mark_final_targets
from .beam_final_transport import pallas_wire_to_planes
from .beam_history import compact_final_history_allowed, compact_final_history_parent_capacity


_ROW_DMA_FRONTIER_LIMIT = 1 << 22


def use_indexed_final_rows(frontier_capacity, *, direct_local, history_from_requests):
    return direct_local and history_from_requests and frontier_capacity > _ROW_DMA_FRONTIER_LIMIT


class GraphFinal(NamedTuple):
    """Replicated graph transitions and live parent counts of the accepted depth."""
    table: object
    previous_counts: jax.Array

    @property
    def extended_edges(self):
        return getattr(self.table, 'extended_edges', False)


def final_wire_width(generators):
    # Vertex code and target plus the two parent words and route.
    # Tiles run along the slot axis, not along these five fields.
    return (2 + 3) * 4 if isinstance(generators, GraphFinal) else generators.shape[1]


def _materialize_graph_rows(graph, parents, requests, rank, count):
    """Resolve both local and surplus requests on the original parent rank."""
    live = jnp.arange(requests.shape[1], dtype=jnp.int32) < count
    bound = graph.previous_counts[rank]
    moves = (requests[3] >> jnp.uint32(16)) & jnp.uint32(255)
    indices = requests[0]
    in_range = (bound >= 0) & (bound <= parents.shape[0])
    if graph.extended_edges:
        from .beam_adjacency import EDGE_GROUP_BITS

        # Preserve both encoded words for history. Only the lookup uses
        # the actual parent row and all bits of the outgoing edge ordinal.
        source = requests[0] >> jnp.uint32(EDGE_GROUP_BITS)
        group = requests[0] & jnp.uint32((1 << EDGE_GROUP_BITS) - 1)
        indices = requests[1]
        moves |= group << jnp.uint32(8)
        in_range &= source == jnp.asarray(rank, jnp.uint32)
    in_range &= indices < bound.astype(jnp.uint32)
    indices = jnp.where(live & in_range, indices, jnp.uint32(0))
    children, valid = graph.table.materialize(parents, indices, moves)
    if (children.shape != (requests.shape[1], 16) or children.dtype != jnp.uint8
            or valid.shape != live.shape or valid.dtype != jnp.bool_):
        raise ValueError('expected one 16-byte child and one validity bit per graph request')
    return children, jnp.any(live & (~in_range | ~valid))


class FinalMaterializationState(NamedTuple):
    frontier: jax.Array
    history: jax.Array
    response_marks: jax.Array
    response_control: jax.Array
    history_marks: jax.Array
    history_control: jax.Array
    error: jax.Array


def make_final_materialization_round(mesh,*,state_len,move_count,
                                    chunk_width=128,direct_local=False,
                                    history_from_requests=False,interpret=False):
    """All ranks call the same request epochs and live response subepochs.

    A request epoch receives at most world*chunk_width records at each source.
    The mesh-wide maximum peer count determines up to world response
    subepochs. A planning error on any rank closes the round, including when
    no response is scheduled. Old frontier/generators stay live throughout.
    Final two-stream coverage, publication and scratch reuse are caller-owned.
    Direct local requests share coverage with received responses.
    """
    if history_from_requests and not direct_local:
        raise ValueError('request-derived history requires local birth placement')
    compact_parent_capacity = compact_final_history_parent_capacity(mesh.size)
    delivery=make_delivery_chunk_call(
        mesh,chunk_width=chunk_width,history_from_requests=history_from_requests,
        interpret=interpret)
    if not history_from_requests:
        consume_history=make_final_history_consumer(mesh,move_count=move_count,interpret=interpret)
    consume_response=make_final_response_consumer(mesh,state_len=state_len,interpret=interpret)
    def merge(a,b,out):
        out[...] = jnp.where(jnp.arange(128)[None]==0,
            ((a[0,0]!=0)|(b[0,0]!=0)).astype(jnp.uint32),jnp.uint32(0))
    merge_call=pl.pallas_call(merge,out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
        interpret=interpret,name='beam_materialization_round_error')
    def write_history(history,provenance,targets,count,error):
        return lax.cond((error[0,0]==0)&(count!=0),
            lambda: scatter_checked_final_history(
                history,provenance,count,world_size=mesh.size,targets=targets),
            lambda: history)

    def request_provenance(requests,rank):
        owner = requests[4]   # ordinal of the selecting source in the received snapshots
        move = (requests[3] >> jnp.uint32(16)) & jnp.uint32(255)
        route = (rank.astype(jnp.uint32) << jnp.uint32(16)) | (owner << jnp.uint32(8)) | move
        return jnp.stack((requests[0],requests[1],route))

    def deliver_responses(grouped,intervals,error,frontier,rm,rc,history,target_count,wire_width,
                          *,indexed_rows=False,extended_parent_counts=None,vertex_limit=None):
        exchange=make_final_response_chunk_call(
            mesh,wire_width=wire_width,chunk_width=chunk_width,
            return_planes=vertex_limit is not None,interpret=interpret)
        starts,send_counts=intervals[:2,:mesh.size]
        capacity=jnp.uint32(grouped.shape[1])
        width=jnp.uint32(chunk_width)
        # The grouped buffer is padded. Its physical capacity can exceed the
        # maximum work produced by one receive round on a non-power-of-two mesh.
        bad_interval=jnp.any((send_counts>mesh.size*width) |
            (starts>capacity) | (send_counts>capacity-jnp.minimum(starts,capacity)))
        bad=bad_interval | (intervals[2,0]!=0) | (error[0,0]!=0)
        maximum=jnp.max(send_counts)
        local_rounds=maximum//width+(maximum%width!=0).astype(jnp.uint32)
        rejected=jnp.int32(mesh.size+1)
        decision=jnp.where(bad,rejected,local_rounds.astype(jnp.int32))
        if mesh.size>1:
            decision=lax.pmax(decision,'core')
        rounds=jnp.where(decision==rejected,jnp.int32(0),decision)
        error=jnp.zeros_like(error).at[0,0].set((decision==rejected).astype(jnp.uint32))

        def respond(subepoch,carry):
            frontier,rm,rc,history,error=carry
            wire,status=exchange(grouped,intervals,error,jnp.asarray([subepoch],jnp.uint32))
            targets = None
            if vertex_limit is not None:
                from .beam_adjacency import _codes_to_rows

                codes, targets = wire[0], wire[1:2]
                provenance = wire[2:5]
                live = jnp.arange(codes.size, dtype=jnp.uint32) < status[0, 0]
                invalid = jnp.any(live & ((codes == 0) | (codes > jnp.uint32(vertex_limit))))
                error = error.at[0, 0].set(error[0, 0] | invalid.astype(jnp.uint32))
                wire = _codes_to_rows(codes)
            elif history_from_requests:
                _,targets=pallas_unpack_response(wire,state_len=state_len,interpret=interpret)
                offset=final_response_history_offset(state_len)
                provenance=pallas_wire_to_planes(wire,interpret=interpret)[offset:offset+3]
                live=jnp.arange(wire.shape[0],dtype=jnp.uint32)<status[0,0]
            if history_from_requests:
                route=provenance[2]
                source = route >> jnp.uint32(16)
                bad = source >= mesh.size
                bad|=((route>>jnp.uint32(8))&jnp.uint32(255))>=mesh.size
                bad|=(route&jnp.uint32(255))>=move_count
                if extended_parent_counts is None:
                    bad |= provenance[1] != 0
                else:
                    from .beam_adjacency import EDGE_GROUP_BITS

                    safe = jnp.minimum(source, jnp.uint32(mesh.size - 1))
                    bad |= (provenance[0] >> jnp.uint32(EDGE_GROUP_BITS)) != source
                    bad |= provenance[1] >= extended_parent_counts[safe].astype(jnp.uint32)
                if history.shape[1] == 1:
                    bad |= provenance[0] >= compact_parent_capacity
                error=error.at[0,0].set((jnp.any(live&bad)|(error[0,0]!=0)).astype(jnp.uint32))
            options = {'targets': targets} if targets is not None else {}
            if vertex_limit is not None:
                options['native_rows'] = True
            frontier,rm,rc,error=consume_response(
                frontier,rm,rc,wire,status,target_count,error,indexed_rows=indexed_rows,**options)
            if history_from_requests:
                history=write_history(history,provenance,targets,status[0,0],error)
            return frontier,rm,rc,history,error

        return lax.fori_loop(0,rounds,respond,(frontier,rm,rc,history,error))

    def call(state,parents,generators,prepared,target_counts,chunk,*,defer_local=False):
        if target_counts.shape!=(mesh.size,) or target_counts.dtype!=jnp.uint32:
            raise ValueError('invalid materialization target counts')
        graph = isinstance(generators, GraphFinal)
        extended_edges = graph and generators.extended_edges
        if extended_edges and move_count != 1 << 8:
            raise ValueError('extended graph edges require the full route byte')
        if graph:
            if (not direct_local or defer_local or state_len != 4
                    or parents.shape[1:] != (16,) or state.frontier.shape[1:] != (16,)
                    or generators.previous_counts.shape != (mesh.size,)
                    or not jnp.issubdtype(generators.previous_counts.dtype, jnp.integer)):
                raise ValueError('graph final requires 16-byte birth rows and one parent count per rank')
        elif generators.shape[0] != move_count:
            raise ValueError('materialization move count mismatch')
        wire_width = final_wire_width(generators)
        arena = state.history
        if (arena.ndim != 3 or arena.shape[1] not in (1, 5) or arena.shape[2] != 128
                or not arena.shape[0] or arena.dtype != jnp.uint32):
            raise ValueError('invalid history arena geometry')
        if arena.shape[1] == 1 and not compact_final_history_allowed(
                mesh.size, move_count, max(parents.shape[0], arena.shape[0] * 128)):
            raise ValueError('invalid compact history arena geometry')
        requests,ri,history,hi,plan_error=prepared
        snapshots,counts,received_history,history_status,error=delivery(
            requests,ri,history,hi,merge_call(state.error,plan_error),chunk)
        rank=jnp.int32(0) if mesh.size==1 else lax.axis_index('core')
        target_count=target_counts[rank][None]
        history,hm,hc=state.history,state.history_marks,state.history_control
        if not history_from_requests and not graph:
            history,hm,hc,error=consume_history(history,hm,hc,received_history,
                history_status,target_count,error)
        if history_from_requests and final_response_history_offset(state_len)+3>wire_width//4:
            raise ValueError('response rows require padding for final provenance')
        frontier,rm,rc=state.frontier,state.response_marks,state.response_control
        indexed_rows = graph or use_indexed_final_rows(
            frontier.shape[0], direct_local=direct_local,
            history_from_requests=history_from_requests)
        if history_from_requests and (rm.shape!=hm.shape or rm.shape[1]!=history.shape[0]*128):
            raise ValueError('joint history and frontier need the same coverage capacity')
        if direct_local:
            parent_limit = generators.previous_counts[rank] if extended_edges else parents.shape[0]
            requests,local_n,remote_n,bad=partition_final_requests(
                snapshots,counts,error,target_counts,rank=rank,
                parent_capacity=parent_limit,move_count=move_count,
                include_source=history_from_requests,interpret=interpret,
                extended_edges=extended_edges)
            bad|=target_count[0]>frontier.shape[0]
            if graph:
                children, invalid = _materialize_graph_rows(
                    generators, parents, requests, rank, local_n + remote_n)
                bad |= invalid | (generators.table.move_count != move_count)
            local_count=jnp.where(bad,jnp.int32(0),local_n).astype(jnp.uint32)[None]
            rm,rc=pallas_mark_final_targets(rm,rc,requests[2:3],local_count,
                                           target_count,interpret=interpret)
            bad|=rc[1,0]!=0
            # Use uniform Pallas launch order even when a rank has no local work.
            decision=jnp.stack((bad,local_n!=0,remote_n!=0)).astype(jnp.int32)
            if mesh.size>1:
                decision=lax.pmax(decision,'core')
            fatal,any_local,any_remote=decision!=0
            error=jnp.zeros_like(error).at[0,0].set(fatal.astype(jnp.uint32))
            if graph:
                # A single rank uses a separate history stream. Gate its writes
                # on the same accepted transitions as the response stream.
                if not history_from_requests:
                    history,hm,hc,error=consume_history(history,hm,hc,received_history,
                        history_status,target_count,error)
                    fatal |= error[0,0] != 0
                frontier = scatter_checked_final_rows(
                    frontier, children, requests[2:3], local_count, error)
            elif indexed_rows:
                def materialize_indexed_local():
                    wire,validation=pallas_materialize_final(
                        parents,generators,requests[:4],local_count,target_count,
                        state_len=state_len,interpret=interpret,return_counts=target_counts,
                        stage_parents=True)
                    clean=jnp.where(jnp.arange(wire.shape[1]) < state_len, wire, jnp.uint8(0))
                    result=scatter_checked_final_rows(
                        frontier,clean,requests[2:3],local_count,validation)
                    return result, (validation[0,0]!=0).astype(jnp.int32)

                frontier, invalid = lax.cond(any_local&~fatal, materialize_indexed_local,
                                               lambda: (frontier, jnp.int32(0)))
                if mesh.size>1:
                    invalid=lax.pmax(invalid,'core')
                fatal |= invalid != 0
                error=error.at[0,0].set(fatal.astype(jnp.uint32))
            elif not defer_local:
                frontier=lax.cond(
                    any_local&~fatal,
                    lambda: pallas_materialize_local_final(
                        parents,generators,requests[:4],local_count,frontier,error,
                        state_len=state_len,interpret=interpret),
                    lambda: frontier)
            if history_from_requests:
                history=write_history(history,request_provenance(requests,rank),
                    requests[2:3],local_count[0],error)

            def remote():
                lanes=jnp.arange(requests.shape[1],dtype=jnp.int32)
                remote_requests=jnp.take(requests,lanes+local_n,axis=1,mode='clip')
                control=jnp.zeros((2,128),jnp.uint32).at[0,0].set(remote_n.astype(jnp.uint32))
                provenance=request_provenance(remote_requests,rank) if history_from_requests else None
                if graph:
                    from .beam_adjacency import _device_codes

                    # A vertex is already a uint32. Keeping the checked
                    # fields in planes avoids a byte broadcast in Mosaic
                    # and the subsequent 128-byte wire round trip.
                    codes = jnp.take(_device_codes(children), lanes + local_n, mode='clip')
                    fields = (codes[None], remote_requests[2:3])
                    if history_from_requests:
                        fields += (provenance,)
                    payload = jnp.concatenate(fields, axis=0)
                    grouped, intervals, error = prepare_response_planes(
                        payload, remote_requests[:4], control, jnp.zeros_like(control),
                        world_size=mesh.size, interpret=interpret)
                    return deliver_responses(
                        grouped, intervals, error, frontier, rm, rc, history,
                        target_count, payload.shape[0] * 4, indexed_rows=True,
                        extended_parent_counts=generators.previous_counts if extended_edges else None,
                        vertex_limit=generators.table.vertex_count)
                else:
                    wire,validation=pallas_materialize_final(
                        parents,generators,remote_requests[:4],control[0,:1],target_count,
                        state_len=state_len,interpret=interpret,return_counts=target_counts,
                        stage_parents=indexed_rows)
                grouped,intervals,error=pallas_prepare_final_response_exchange(
                    wire,remote_requests[:4],control,validation,world_size=mesh.size,
                    history=provenance,state_len=state_len,interpret=interpret)
                return deliver_responses(
                    grouped,intervals,error,frontier,rm,rc,history,
                    target_count,wire_width,indexed_rows=indexed_rows)

            frontier,rm,rc,history,error=lax.cond(
                any_remote&~fatal,remote,lambda: (frontier,rm,rc,history,error))
            if history_from_requests:
                hm,hc=rm,rc
        else:
            grouped,intervals,error=pallas_final_response_plan(
                parents,generators,snapshots,counts,error,target_counts,
                state_len=state_len,world_size=mesh.size,interpret=interpret)
            frontier,rm,rc,history,error=deliver_responses(grouped,intervals,error,
                frontier,rm,rc,history,target_count,parents.shape[1])
        return FinalMaterializationState(frontier,history,rm,rc,hm,hc,error)
    return call
