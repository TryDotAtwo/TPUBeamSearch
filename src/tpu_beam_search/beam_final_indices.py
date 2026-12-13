"""Cap local phase ordinals with exact global pair-word prefixes."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def pallas_final_indices(ordinal,bases,keep,error,*,rank,interpret=False):
    """Return global indices [phase,word,shard,slot] and uint32 validity.

    Inputs come from phase_scan/prefixes/cap for the same frozen epoch.
    UINT32_MAX ordinals are invalid. Any cap error rejects every lane.
    Prefix+ordinal must fit uint64. Zero invalid index words are unspecified
    destinations: downstream MUST compact/gate by validity before balance.
    rank=None selects the current `core` rank inside the Pallas kernel.
    """
    if (ordinal.ndim != 3 or ordinal.shape[0] != 2 or not ordinal.shape[1]
            or not ordinal.shape[2] or ordinal.shape[2]%128
            or bases.shape != (4,128) or keep.shape != (2,128)
            or error.shape != (1,128) or (rank is not None and not 0<=rank<128)
            or any(x.dtype != jnp.uint32 for x in (ordinal,bases,keep,error))):
        raise ValueError('invalid final index ABI')
    def kernel(o,b,k,e,index,valid):
        phase = pl.program_id(0)
        source_rank = jax.lax.axis_index('core') if rank is None else rank
        # Read a complete aligned row; dynamic scalar column loads cannot be
        # proven aligned by Mosaic. One selected lane preserves all 32 bits.
        lanes = jnp.arange(128,dtype=jnp.int32)
        def rank_word(row):
            selected = jnp.where(lanes == source_rank,b[row,:],jnp.uint32(0))
            return jnp.sum(selected.astype(jnp.int32),dtype=jnp.int32).astype(jnp.uint32)
        base = rank_word(2*phase)
        local = o[0,0,0,:]
        lo = base+local
        hi = rank_word(2*phase+1)+(lo<base).astype(jnp.uint32)
        below = (hi<k[1,0])|((hi==k[1,0])&(lo<k[0,0]))
        live = (local!=jnp.uint32(0xffffffff))&below&(e[0,0]==0)
        index[0,0,0,0,:] = jnp.where(live,lo,jnp.uint32(0))
        index[0,1,0,0,:] = jnp.where(live,hi,jnp.uint32(0))
        valid[0,0,0,:] = live.astype(jnp.uint32)
    tiles = ordinal[:,:,None,:]
    spec = pl.BlockSpec((1,1,1,128),lambda p,s,t:(p,s,0,t))
    indices, valid = pl.pallas_call(kernel,
        out_shape=(jax.ShapeDtypeStruct((2,2,*tiles.shape[1:]),jnp.uint32),
                   jax.ShapeDtypeStruct(tiles.shape,jnp.uint32)),
        in_specs=(spec,pl.BlockSpec((4,128),lambda p,s,t:(0,0)),
                  pl.BlockSpec((2,128),lambda p,s,t:(0,0)),pl.BlockSpec((1,128),lambda p,s,t:(0,0))),
        out_specs=(pl.BlockSpec((1,2,1,1,128),lambda p,s,t:(p,0,s,0,t)),spec),
        grid=(2,ordinal.shape[1],ordinal.shape[2]//128),interpret=interpret,
        name='beam_final_capped_indices')(tiles,bases,keep,error)
    return indices.reshape(2,2,*ordinal.shape[1:]), valid.reshape(ordinal.shape)
