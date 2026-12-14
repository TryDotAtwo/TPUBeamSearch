"""Paired request/history routing epochs; returned data stays private."""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from .beam_final_group import final_interval_table, group_final_payload, scatter_final_payload
from .beam_final_chunk import IndexedFinalPayload, pallas_pack_final_chunk
from .beam_final_exchange import make_final_chunk_exchange
from .beam_final_receive import pallas_compact_final_received


def pallas_prepare_delivery_exchange(plan, *, world_size, include_balance_intervals=False,
                                     interpret=False):
    """Group request by parent source and history by final destination.

    Reuse the request positions when the birth planner has already computed them.
    Any invalid rank in either route blocks both through shared preparation
    error. Selected source metadata is not rewritten to match the destination.
    Paged delivery can also return an interval table that views only the
    balance tail of each birth interval in the same request buffer.
    """
    placement = getattr(plan, 'request_placement', None)
    if placement is None:
        requests, ri = group_final_payload(
            plan.requests, plan.sources, plan.valid, world_size=world_size)
    else:
        positions, counts = placement.positions, placement.counts
        if counts.shape != (world_size,):
            raise ValueError('request placement must match the delivery mesh')
        starts = lax.cumsum(counts, axis=0) - counts
        with jax.named_scope('final_request_ordinals'):
            width = plan.requests.shape[1]
            source = jnp.arange(width, dtype=jnp.uint32)[None, :]
            ordinals = scatter_final_payload(source, positions, plan.valid, fill_value=width)
        requests = IndexedFinalPayload(plan.requests, ordinals)
        ri = final_interval_table(starts, counts, jnp.uint32(0))
    history = None
    hi = jnp.zeros((3, 128), jnp.uint32)
    if plan.history is not None:
        history, hi = group_final_payload(
            plan.history, plan.destinations, plan.valid, world_size=world_size)
    def merge(p,r,h,out):
        bad = (p[0,0] != 0) | (r[2,0] != 0) | (h[2,0] != 0)
        out[...] = jnp.where(jnp.arange(128)[None] == 0,bad.astype(jnp.uint32),jnp.uint32(0))
    error = pl.pallas_call(merge,out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
        interpret=interpret,name='beam_final_delivery_route_error')(plan.error,ri,hi)
    prepared = requests, ri, history, hi, error
    if not include_balance_intervals:
        return prepared
    if (placement is None or placement.balance_counts is None
            or placement.balance_counts.shape != (world_size,) or history is not None):
        raise ValueError('paged balance intervals require birth-placed joint history')
    balance_counts = placement.balance_counts
    balance = final_interval_table(starts + counts - balance_counts, balance_counts,
        jnp.any(balance_counts > counts).astype(jnp.uint32))
    return (*prepared, balance)


def make_delivery_chunk_call(mesh,*,chunk_width=128,history_from_requests=False,interpret=False,
                              _variable_request_tiles=False):
    """One common epoch: request exchange, then history exchange.

    Every rank calls the same epoch schedule, including exhausted/error ranks.
    Request error gates the history transfer too. Returned request snapshots
    MUST be consumed with the final common error, since a later history error
    invalidates this whole delivery epoch. Requests remain source-major for
    materialization; history is compacted at its final destination. No frontier
    or host history is published here; no overlap or cross-epoch reuse claim.
    """
    if _variable_request_tiles and not history_from_requests:
        raise ValueError('live request snapshots require a private joint-history consumer')
    request_exchange = make_final_chunk_exchange(
        mesh,planes=4,chunk_width=chunk_width,interpret=interpret,
        variable_tiles=_variable_request_tiles)
    if not history_from_requests:
        history_exchange = make_final_chunk_exchange(
            mesh,planes=5,chunk_width=chunk_width,interpret=interpret)
    def call(requests,request_intervals,history,history_intervals,error,chunk):
        if (len(requests.shape) != 2 or requests.shape[0] != 4
                or (not history_from_requests and
                    (history is None or history.ndim != 2 or history.shape[0] != 5))):
            raise ValueError('invalid prepared delivery plane counts')
        payload,control = pallas_pack_final_chunk(requests,request_intervals,chunk,
            world_size=mesh.size,chunk_width=chunk_width,
            prior_error=error,interpret=interpret)
        snapshots,counts,common = request_exchange(payload,control)
        if history_from_requests:
            return snapshots,counts,None,None,common
        payload,control = pallas_pack_final_chunk(history,history_intervals,chunk,
            world_size=mesh.size,chunk_width=chunk_width,
            prior_error=common,interpret=interpret)
        history_snapshots,history_counts,common = history_exchange(payload,control)
        received,status = pallas_compact_final_received(history_snapshots,history_counts,
            common,interpret=interpret)
        return snapshots,counts,received,status,common
    return call
