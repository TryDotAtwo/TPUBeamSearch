"""Compact source-major final snapshots to a dense valid prefix."""
import jax
import jax.numpy as jnp
from jax import lax


def pallas_compact_final_received(snapshots,counts,error,*,include_source=False,interpret=False):
    """Return payload[p,Npow2] and total/error [2,128], lane0 controls.

    One exchange chunk per source, with each 128-record tile independently
    staged. Preserve source/slot order across multi-tile chunks.
    Counts define source-major intervals. An exclusive scan computes each
    source base and one stable scatter compacts only live slots; no global
    comparison sort is needed. Invalid tails and any failed batch are zero.
    """
    if (snapshots.ndim!=3 or not 1<=snapshots.shape[0]<=128
            or not snapshots.shape[1] or snapshots.shape[2]<128
            or snapshots.shape[2]%128
            or counts.shape!=(snapshots.shape[0],1,128) or error.shape!=(1,128)
            or any(x.dtype!=jnp.uint32 for x in (snapshots,counts,error))):
        raise ValueError('invalid final receive ABI')
    ranks,planes,chunk_width=snapshots.shape
    if chunk_width>=1<<31:
        raise ValueError('final receive chunk width must fit signed int32')
    n=1<<(ranks*chunk_width-1).bit_length()
    if n>=1<<31:
        raise ValueError('final receive output width must fit signed int32')

    raw_counts=counts[:,0,0]
    count_overflow=raw_counts>jnp.uint32(chunk_width)
    bad=(error[0,0]!=0)|jnp.any(count_overflow)
    bounded_counts=jnp.where(count_overflow,jnp.uint32(chunk_width),raw_counts)
    live_counts=jnp.where(bad,jnp.zeros_like(bounded_counts),bounded_counts)
    signed_counts=live_counts.astype(jnp.int32)
    source_prefix=lax.associative_scan(jnp.add,signed_counts)
    source_bases=source_prefix-signed_counts
    total=jnp.sum(signed_counts,dtype=jnp.int32).astype(jnp.uint32)

    lanes=jnp.arange(128)
    control=jnp.stack((
        jnp.where(lanes==0,total,jnp.uint32(0)),
        jnp.where(lanes==0,bad.astype(jnp.uint32),jnp.uint32(0)),
    ))

    ordinal=jnp.arange(chunk_width,dtype=jnp.int32)[None,:]
    destinations=source_bases[:,None]+ordinal
    valid=ordinal<signed_counts[:,None]
    scatter_indices=jnp.where(valid,destinations,jnp.int32(n)).reshape((-1,))
    source_major=jnp.transpose(snapshots,(1,0,2)).reshape(
        (planes,ranks*chunk_width))
    if include_source:
        sources = jnp.broadcast_to(jnp.arange(ranks, dtype=jnp.uint32)[:, None],
                                   (ranks, chunk_width))
        source_major = jnp.concatenate((source_major, sources.reshape(1, -1)), axis=0)
        planes += 1
    packed=jnp.zeros((planes,n),jnp.uint32).at[:,scatter_indices].set(
        source_major,mode='drop')
    return packed,control


def pallas_materialize_final_snapshots(parents,generators,snapshots,counts,error,target_count,*,state_len,interpret=False,
                                       return_counts=None):
    """Compact requests and materialize without a host count/record readback.

    Return wire, validation summary, receive controls and packed requests.
    Caller must preserve and collectively gate both error summaries before
    sending responses. Packed requests retain return-rank/move alongside each
    response and must stay live through response routing. No publication here.
    return_counts supplies logical destination bounds for mixed return ranks;
    it is not the per-source received chunk counts argument.
    """
    from .beam_final_materialize import pallas_materialize_final
    requests,control=pallas_compact_final_received(snapshots,counts,error,interpret=interpret)
    wire,validation=pallas_materialize_final(parents,generators,requests,
        control[0,:1],target_count,state_len=state_len,interpret=interpret,
        return_counts=return_counts)
    return wire,validation,control,requests


def partition_final_requests(snapshots, counts, error, target_counts, *,
                             rank, parent_capacity, move_count, include_source=False,
                             interpret=False, extended_edges=False):
    """Validate the entire batch, then stably place local requests first."""
    from .beam_final_validation import pallas_validate_final_requests

    requests, control = pallas_compact_final_received(
        snapshots, counts, error, include_source=include_source, interpret=interpret)
    # Extended graph records sort by (parent, source, edge). Comparing the
    # two words against limit << 32 checks the real parent without narrowing.
    if extended_edges:
        bound = jnp.stack((jnp.uint32(0), jnp.asarray(parent_capacity, jnp.uint32)))
    else:
        bound = jnp.array([parent_capacity, 0], jnp.uint32)
    reasons = pallas_validate_final_requests(
        requests[:4], control[0, :1], bound,
        target_counts[:1], move_count=move_count, return_counts=target_counts,
        interpret=interpret)
    bad = (control[1, 0] != 0) | jnp.any(reasons != 0)
    n = requests.shape[1]
    ordinal = jnp.arange(n, dtype=jnp.int32)
    live_count = jnp.where(bad, jnp.uint32(0), control[0, 0]).astype(jnp.int32)
    live = ordinal < live_count
    local = live & ((requests[3, :] & jnp.uint32(65535)) == rank)
    local_prefix = lax.cumsum(local.astype(jnp.int32), axis=0)
    local_count = local_prefix[-1]
    slot = jnp.where(local, local_prefix - 1, local_count + ordinal - local_prefix)
    slot = jnp.where(live, slot, n)
    reordered = jnp.zeros_like(requests).at[:, slot].set(requests, mode='drop')
    return reordered, local_count, live_count - local_count, bad
