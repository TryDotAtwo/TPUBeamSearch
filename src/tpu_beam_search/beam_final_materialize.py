"""Validated serialized parent DMA to final responses; physical gate pending."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from .beam_final_validation import pallas_validate_final_requests
from .beam_final_error_summary import pallas_final_error_summary


def pallas_materialize_final(parents,generators,requests,count,target_count,*,state_len,interpret=False,
                             return_counts=None,parent_count=None):
    """Whole invalid batch yields zero wire and error summary, no parent DMA.

    Caller validates permutations and return ranks and gates sending on errors.
    Parent arena is locally indexed and fits signed32. No response exchange or
    frontier scatter; one DMA per valid request is a diagnostic baseline.
    With return_counts, target bounds and route bits are validated before DMA;
    otherwise the original scalar target bound/caller route contract applies.
    When supplied, parent_count is this rank's logical frontier size. The
    whole batch is rejected before DMA if any request exceeds that size, or
    if the logical size exceeds the physical arena, including an empty batch.
    """
    if (parents.ndim != 2 or parents.dtype != jnp.uint8 or not 0 < parents.shape[0] < 0x7fffffff
            or parents.shape[1]%128 or not 0 < state_len <= parents.shape[1]-4
            or generators.ndim != 2 or generators.shape[1] != parents.shape[1]
            or generators.dtype != jnp.int32):
        raise ValueError('invalid final parent/generator ABI')
    if parent_count is not None and (parent_count.shape != (1,) or parent_count.dtype != jnp.uint32):
        raise ValueError('logical parent count must be uint32 [1]')
    frontier_size = (jnp.array([parents.shape[0],0],jnp.uint32) if parent_count is None
                     else jnp.concatenate((parent_count,jnp.zeros((1,),jnp.uint32))))
    reasons = pallas_validate_final_requests(requests,count,frontier_size,target_count,
        move_count=generators.shape[0],interpret=interpret,return_counts=return_counts,
        parent_capacity=parents.shape[0])
    errors = pallas_final_error_summary(reasons,interpret=interpret)
    width,n = parents.shape[1],requests.shape[1]
    def kernel(p,g,r,c,e,out,staging,sem):
        index = pl.program_id(0)
        staging[...] = jnp.zeros((1,1,width),jnp.uint8)
        @pl.when((index.astype(jnp.uint32) < c[0]) & (e[0,0] == 0))
        def valid():
            lanes = jnp.arange(128,dtype=jnp.int32)
            def scalar(row):
                return jnp.sum(jnp.where(lanes == index%128,r[row],jnp.uint32(0)).astype(jnp.int32)).astype(jnp.uint32)
            parent,target,packed = scalar(0),scalar(2),scalar(3)
            copy = pltpu.make_async_copy(p.at[pl.ds(parent.astype(jnp.int32),1),:,:],staging,sem)
            copy.start()
            copy.wait()
            move = ((packed>>jnp.uint32(16))&jnp.uint32(255)).astype(jnp.int32)
            selected = jnp.sum(jnp.where(jnp.arange(generators.shape[0])[:,None] == move,g[...],0),axis=0).astype(jnp.int32)
            # Diagnostic correctness path: V6 accepted equality/reduction on
            # TPU where rank-one dynamic_gather aborts. O(width squared).
            selected = jnp.clip(selected,0,width-1)
            child = jnp.sum(jnp.where(jnp.arange(width,dtype=jnp.int32)[:,None]
                == selected[None,:],staging[0,0].astype(jnp.int32)[:,None],
                jnp.int32(0)),axis=0).astype(jnp.uint8)
            positions = jnp.arange(width)
            child = jnp.where(positions < state_len,child,jnp.uint8(0))
            for byte in range(4):
                child = jnp.where(positions == state_len+byte,
                    ((target>>jnp.uint32(byte*8))&jnp.uint32(255)).astype(jnp.uint8),child)
            staging[...] = child[None,None,:]
        # Explicit HBM row DMA avoids an illegal (1,width) pipelined window.
        # The parent read has completed before staging is reused for output.
        store = pltpu.make_async_copy(staging,out.at[pl.ds(index,1),:,:],sem)
        store.start()
        store.wait()
    # Record axis lies outside the two minor tiled dimensions. This may incur
    # physical layout conversion/padding; do not assume reshape is zero-copy.
    wire = pl.pallas_call(kernel,out_shape=jax.ShapeDtypeStruct((n,1,width),jnp.uint8),
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),pl.BlockSpec(generators.shape),
                  pl.BlockSpec((4,128),lambda i:(0,i//128)),pl.BlockSpec((1,)),pl.BlockSpec((2,128))),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),grid=(n,),
        scratch_shapes=(pltpu.VMEM((1,1,width),jnp.uint8),pltpu.SemaphoreType.DMA),
        interpret=interpret,name='beam_final_validated_parent_dma')(parents[:,None,:],generators,requests,count,errors)
    return wire[:,0,:],errors
