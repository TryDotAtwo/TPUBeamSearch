"""Checked history epochs into private target-indexed tiled SoA."""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from .beam_final_error_summary import pallas_final_error_summary
from .beam_final_streaming_coverage import pallas_mark_final_targets
from .beam_history import (
    compact_final_history_allowed,
    compact_final_history_parent_capacity,
    pack_final_history_word,
)
from .beam_s5_request import make_s5_request_call


def scatter_checked_final_history(history, records, count, *, world_size, targets=None):
    """Write checked records to unique targets, packing inline for compact arenas."""
    if targets is None:
        target = records[3]
    else:
        target = targets[0]
    if history.shape[1] == 1:
        updates = pack_final_history_word(records[0], records[2], world_size=world_size)[:, None]
    else:
        if targets is not None:
            records = jnp.concatenate((records, targets, jnp.ones_like(targets)), axis=0)
        updates = records.T
    ordinal = jnp.arange(records.shape[1], dtype=jnp.int32)
    live = ordinal.astype(jnp.uint32) < count
    # Disabled rows have distinct coordinates outside the arena.
    tile = jnp.where(live, (target // 128).astype(jnp.int32),
                     history.shape[0] + ordinal // 128)
    lane = jnp.where(live, (target % 128).astype(jnp.int32), ordinal % 128)
    indices = jnp.stack((tile, lane), axis=1)
    dims = lax.ScatterDimensionNumbers(
        update_window_dims=(1,), inserted_window_dims=(0,2),
        scatter_dims_to_operand_dims=(0,2))
    return lax.scatter(history, indices, updates, dims,
                       unique_indices=True, mode='drop')


def pallas_history_tiles_to_soa(history,*,interpret=False):
    """Explicit copy to the host publication ABI; not a zero-copy claim."""
    if (history.ndim!=3 or not history.shape[0] or history.shape[1:]!=(5,128)
            or history.dtype!=jnp.uint32):
        raise ValueError('invalid tiled history geometry')
    def copy(source,out):
        out[...] = source[0]
    return pl.pallas_call(copy,
        out_shape=jax.ShapeDtypeStruct((5,history.shape[0]*128),jnp.uint32),
        in_specs=(pl.BlockSpec((1,5,128),lambda i:(i,0,0)),),
        out_specs=pl.BlockSpec((5,128),lambda i:(0,i)),grid=(history.shape[0],),
        interpret=interpret,name='beam_history_tiles_to_soa')(history)


def make_sharded_history_tiles_to_soa(mesh,*,interpret=False):
    """Map the aligned local Pallas history copy over the rank axis."""
    if (not isinstance(getattr(mesh,'size',None),int) or mesh.size<1
            or 'core' not in getattr(mesh,'axis_names',())):
        raise ValueError("mesh must have a 'core' axis and at least one rank")
    from jax.sharding import PartitionSpec as P

    def local(history):
        return pallas_history_tiles_to_soa(history[0],interpret=interpret)[None,...]

    return jax.jit(jax.shard_map(
        local,mesh=mesh,
        in_specs=P('core',None,None,None),
        out_specs=P('core',None,None),
        check_vma=False,
    ))


def make_final_history_consumer(mesh,*,move_count,interpret=False):
    """Receive history independently of response arrival order.

    History [capacity/128,fields,128] is zero-initialized per depth, with one
    packed field or five wide fields. Reject malformed live records before
    marking targets; collectively reject duplicate/out-of-range targets before
    scattering to unique slots in the existing tiled arena. Parent bounds
    against the old source frontier remain a publication check.
    No publication, host transfer, physical alias or throughput claim is made.
    """
    if type(move_count) is not int or not 1<=move_count<=256:
        raise ValueError('invalid history move count')
    parent_capacity = compact_final_history_parent_capacity(mesh.size)
    agree=make_s5_request_call(mesh,interpret=interpret)
    def call(history,seen,coverage,records,status,target_count,prior_error):
        if (history.ndim!=3 or history.shape[1] not in (1,5) or history.shape[2]!=128
                or not history.shape[0]
                or history.dtype!=jnp.uint32 or seen.shape!=(1,history.shape[0]*128)
                or records.ndim!=2 or records.shape[0]!=5 or not records.shape[1]
                or records.shape[1]%128 or records.dtype!=jnp.uint32
                or status.shape!=(2,128) or coverage.shape!=(2,128)
                or prior_error.shape!=(1,128)
                or any(x.dtype!=jnp.uint32 for x in (status,coverage,prior_error))):
            raise ValueError('invalid history consumer geometry')
        compact = history.shape[1] == 1
        if compact and not compact_final_history_allowed(mesh.size, move_count, history.shape[0]*128):
            raise ValueError('invalid compact history geometry')
        n=records.shape[1]
        def invalid_owner(route):
            return ((route >> jnp.uint32(8)) & jnp.uint32(255)) >= mesh.size
        def invalid_parent(lo, hi):
            return (hi != 0) | (lo >= parent_capacity)
        def check(r,s,out):
            index=pl.program_id(0)*128+jnp.arange(128)
            valid_bad=r[4]!=1
            source_bad=(r[2]>>jnp.uint32(16))>=mesh.size
            move_bad=(r[2]&jnp.uint32(255))>=move_count
            bad=valid_bad|source_bad|move_bad
            if compact:
                bad |= invalid_owner(r[2]) | invalid_parent(r[0], r[1])
            out[...] = ((index.astype(jnp.uint32)<s[0,0])&bad).astype(jnp.uint32)[None]
        reasons=pl.pallas_call(check,out_shape=jax.ShapeDtypeStruct((1,n),jnp.uint32),
            in_specs=(pl.BlockSpec((5,128),lambda i:(0,i)),pl.BlockSpec((2,128))),
            out_specs=pl.BlockSpec((1,128),lambda i:(0,i)),grid=(n//128,),
            interpret=interpret,name='beam_history_consumer_validate')(records,status)
        summary=pallas_final_error_summary(reasons,interpret=interpret)
        # Keep a compact witness for a malformed live history row in otherwise
        # unused control lanes: input ordinal, target, reason bits, route, valid.
        first_bad=summary[1,0]
        safe_bad=jnp.minimum(first_bad,jnp.uint32(n-1)).astype(jnp.int32)
        bad_row=jnp.take(records,safe_bad,axis=1)
        bad_reason=((bad_row[4]!=1).astype(jnp.uint32)
            | (((bad_row[2]>>jnp.uint32(16))>=mesh.size).astype(jnp.uint32)<<jnp.uint32(1))
            | (((bad_row[2]&jnp.uint32(255))>=move_count).astype(jnp.uint32)<<jnp.uint32(2)))
        if compact:
            bad_reason |= (invalid_owner(bad_row[2]).astype(jnp.uint32) << jnp.uint32(3)
                | invalid_parent(bad_row[0], bad_row[1]).astype(jnp.uint32) << jnp.uint32(4))
        diagnostic=jnp.stack((first_bad,bad_row[3],bad_reason,bad_row[2],bad_row[4],
            summary[0,0]))
        def merge(c,s,p,v,d,out):
            out[0,:]=c[0,:]
            lanes=jnp.arange(128)
            old=c[1,0]!=0
            malformed=v[0,0]!=0
            external=(s[1,0]!=0)|(p[0,0]!=0)
            bad=old|external|malformed
            out[1,:]=c[1,:]
            out[1,:]=jnp.where(lanes==0,bad.astype(jnp.uint32),out[1,:])
            new_malformed=(~old)&malformed
            out[1,:]=jnp.where(lanes==1,jnp.where(new_malformed,d[0],out[1,:]),out[1,:])
            out[1,:]=jnp.where(lanes==2,jnp.where(new_malformed,d[1],out[1,:]),out[1,:])
            out[1,:]=jnp.where(lanes==3,jnp.where(new_malformed,
                jnp.uint32(100)+d[2],out[1,:]),out[1,:])
            out[1,:]=jnp.where(lanes==4,jnp.where(new_malformed,d[3],out[1,:]),out[1,:])
            out[1,:]=jnp.where(lanes==5,jnp.where(new_malformed,d[4],out[1,:]),out[1,:])
            new_external=(~old)&(~malformed)&external
            out[1,:]=jnp.where(lanes==1,jnp.where(new_external,jnp.uint32(0xffffffff),out[1,:]),out[1,:])
            out[1,:]=jnp.where(lanes==2,jnp.where(new_external,jnp.uint32(0xffffffff),out[1,:]),out[1,:])
            out[1,:]=jnp.where(lanes==3,jnp.where(new_external,jnp.uint32(200),out[1,:]),out[1,:])
        merge_call=pl.pallas_call(merge,out_shape=jax.ShapeDtypeStruct((2,128),jnp.uint32),
            in_specs=(pl.BlockSpec((2,128)),pl.BlockSpec((2,128)),
                      pl.BlockSpec((1,128)),pl.BlockSpec((2,128)),pl.BlockSpec((6,))),
            interpret=interpret,name='beam_history_consumer_error')
        coverage=merge_call(coverage,status,prior_error,summary,diagnostic)
        seen,coverage=pallas_mark_final_targets(seen,coverage,records[3:4],status[0,:1],
            target_count,interpret=interpret)
        common=agree(coverage[1:2])

        history = lax.cond((common[0,0] == 0) & (status[0,0] != 0),
                           lambda: scatter_checked_final_history(
                               history, records, status[0,0], world_size=mesh.size),
                           lambda: history)
        coverage=merge_call(coverage,status,common,summary,diagnostic)
        return history,seen,coverage,common
    return call
