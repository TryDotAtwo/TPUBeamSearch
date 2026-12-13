"""Final response scatter to aliased HBM frontier; unique targets required."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu
from .beam_final_response import pallas_unpack_response
from .beam_final_error_summary import pallas_final_error_summary


def pallas_scatter_final_responses(frontier,wire,count,*,state_len,interpret=False,prior_error=None):
    """Reject whole batch on target overflow; caller ensures unique targets.

    Count must fit wire capacity. Frontier is exclusive until call completion.
    This does not detect duplicate/missing targets or coordinate remote ranks.
    prior_error lane0 must contain the caller's common decision. A nonzero
    value suppresses all writes, including when count is zero. No publication.
    """
    if (frontier.ndim != 2 or frontier.dtype != jnp.uint8 or not 0 < frontier.shape[0] < 0x7fffffff
            or frontier.shape[1] != wire.shape[1] or count.shape != (1,) or count.dtype != jnp.uint32):
        raise ValueError('invalid final scatter ABI')
    if prior_error is None:
        prior_error = jnp.zeros((1,128),jnp.uint32)
    if prior_error.shape != (1,128) or prior_error.dtype != jnp.uint32:
        raise ValueError('invalid scatter prior error ABI')
    clean,targets = pallas_unpack_response(wire,state_len=state_len,interpret=interpret)
    n,width = wire.shape
    def bounds(t,c,p,out):
        index = pl.program_id(0).astype(jnp.uint32)*128+jnp.arange(128,dtype=jnp.uint32)
        out[...] = (((index[None] < c[0]) & (t[...] >= frontier.shape[0]))
                    | (((c[0] > n) | (p[0,0] != 0)) & (index[None] == 0))).astype(jnp.uint32)
    reason = pl.pallas_call(bounds,out_shape=jax.ShapeDtypeStruct((1,n),jnp.uint32),
        in_specs=(pl.BlockSpec((1,128),lambda i:(0,i)),pl.BlockSpec((1,)),pl.BlockSpec((1,128))),
        out_specs=pl.BlockSpec((1,128),lambda i:(0,i)),grid=(n//128,),
        interpret=interpret,name='beam_final_scatter_bounds')(targets,count,prior_error)
    errors = pallas_final_error_summary(reason,interpret=interpret)
    def scatter(old,data,t,c,e,out,staging,sem):
        index = pl.program_id(0)
        @pl.when((index.astype(jnp.uint32) < c[0]) & (e[0,0] == 0))
        def write():
            target = jnp.sum(jnp.where(jnp.arange(128) == index%128,t[0],jnp.uint32(0)).astype(jnp.int32))
            load = pltpu.make_async_copy(data.at[pl.ds(index,1),:,:],staging,sem)
            load.start()
            load.wait()
            store = pltpu.make_async_copy(staging,out.at[pl.ds(target,1),:,:],sem)
            store.start()
            store.wait()
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # Keep arbitrary record offsets outside the two minor tiled dimensions.
    # External ABI is unchanged; physical alias/layout acceptance is tested on TPU.
    result = pl.pallas_call(scatter,out_shape=jax.ShapeDtypeStruct((frontier.shape[0],1,width),jnp.uint8),
        in_specs=(hbm,hbm,pl.BlockSpec((1,128),lambda i:(0,i//128)),pl.BlockSpec((1,)),pl.BlockSpec((2,128))),
        out_specs=hbm,input_output_aliases={0:0},grid=(n,),
        scratch_shapes=(pltpu.VMEM((1,1,width),jnp.uint8),pltpu.SemaphoreType.DMA),
        interpret=interpret,name='beam_final_response_scatter')(frontier[:,None,:],clean[:,None,:],targets,count,errors)
    return result[:,0,:],errors


def scatter_checked_final_rows(frontier, rows, targets, count, error):
    """Store bounded, checked, unique target rows in the rank-local arena."""
    live = (jnp.arange(rows.shape[0], dtype=jnp.uint32) < count[0]) & (error[0, 0] == 0)
    indices = jnp.where(live, targets[0], jnp.uint32(frontier.shape[0])).astype(jnp.int32)
    return frontier.at[indices].set(rows[:, :frontier.shape[1]], mode='drop')


def pallas_scatter_compact_final_responses(frontier, wire, count, *, state_len,
                                           interpret=False, prior_error=None, indexed_rows=False):
    """Scatter tile-width responses directly into compact aliased frontier rows.

    The response index is decoded before writing and never enters persistent
    padding. The caller supplies unique targets and a collective prior error;
    this kernel does not itself establish a distributed publication barrier.
    """
    tiled_frontier = frontier.ndim == 3 and frontier.shape[1] == 1
    if frontier.ndim != 2 and (indexed_rows or not tiled_frontier):
        raise ValueError('invalid compact final scatter frontier shape')
    width = frontier.shape[-1]
    if (frontier.dtype != jnp.uint8
            or not 0 < frontier.shape[0] < 0x7fffffff
            or not isinstance(state_len, int) or not 0 < state_len <= width - 4
            or width % 16 or wire.ndim != 2 or wire.dtype != jnp.uint8
            or wire.shape[0] == 0 or wire.shape[0] % 128
            or wire.shape[1] % 128 or wire.shape[1] < width
            or count.shape != (1,) or count.dtype != jnp.uint32):
        raise ValueError('invalid compact final scatter ABI')
    if prior_error is None:
        prior_error = jnp.zeros((1,128),jnp.uint32)
    if prior_error.shape != (1,128) or prior_error.dtype != jnp.uint32:
        raise ValueError('invalid compact scatter prior error ABI')
    clean,targets = pallas_unpack_response(wire,state_len=state_len,interpret=interpret)
    n,tile_width = wire.shape

    def bounds(t,c,p,out):
        index = pl.program_id(0).astype(jnp.uint32)*128+jnp.arange(128,dtype=jnp.uint32)
        out[...] = (((index[None] < c[0]) & (t[...] >= frontier.shape[0]))
                    | (((c[0] > n) | (p[0,0] != 0)) & (index[None] == 0))).astype(jnp.uint32)

    reason = pl.pallas_call(bounds,out_shape=jax.ShapeDtypeStruct((1,n),jnp.uint32),
        in_specs=(pl.BlockSpec((1,128),lambda i:(0,i)),pl.BlockSpec((1,)),pl.BlockSpec((1,128))),
        out_specs=pl.BlockSpec((1,128),lambda i:(0,i)),grid=(n//128,),
        interpret=interpret,name='beam_final_compact_scatter_bounds')(targets,count,prior_error)
    errors = pallas_final_error_summary(reason,interpret=interpret)
    if indexed_rows:
        return scatter_checked_final_rows(frontier, clean, targets, count, errors), errors

    batch = 8

    def scatter(old,data,t,c,e,out,full,compact,sem):
        start = pl.program_id(0) * batch

        @pl.when((start.astype(jnp.uint32) < c[0]) & (e[0,0] == 0))
        def write():
            load = pltpu.make_async_copy(data.at[pl.ds(start,batch),:,:],full,sem.at[batch])
            load.start()
            lanes = jnp.arange(128,dtype=jnp.int32)
            targets = tuple(jnp.sum(jnp.where(lanes == (start+lane)%128,t[0],jnp.uint32(0))
                                    .astype(jnp.int32)) for lane in range(batch))
            load.wait()
            compact[...] = full[:,:,:width]

            stores = tuple(pltpu.make_async_copy(
                compact.at[lane:lane+1,:,:],out.at[pl.ds(target,1),:,:],sem.at[lane])
                for lane,target in enumerate(targets))
            for lane,store in enumerate(stores):
                @pl.when((start+lane).astype(jnp.uint32) < c[0])
                def issue():
                    store.start()
            for lane,store in enumerate(stores):
                @pl.when((start+lane).astype(jnp.uint32) < c[0])
                def finish():
                    store.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    result = pl.pallas_call(scatter,
        out_shape=jax.ShapeDtypeStruct((frontier.shape[0],1,width),jnp.uint8),
        in_specs=(hbm,hbm,pl.BlockSpec((1,128),lambda i:(0,i*batch//128)),
                  pl.BlockSpec((1,)),pl.BlockSpec((2,128))),
        out_specs=hbm,input_output_aliases={0:0},grid=(n//batch,),
        scratch_shapes=(pltpu.VMEM((batch,1,tile_width),jnp.uint8),
                        pltpu.VMEM((batch,1,width),jnp.uint8),pltpu.SemaphoreType.DMA((batch+1,))),
        interpret=interpret,name='beam_final_compact_response_scatter')(
            frontier if tiled_frontier else frontier[:, None, :],
            clean[:, None, :], targets, count, errors)
    if tiled_frontier:
        if not interpret:
            # Require the same minor order on the response loop backedge.
            result = with_layout_constraint(result, Layout((0, 1, 2)))
        return result, errors
    return result[:, 0, :], errors
