"""Cap local phase ordinals with exact global pair-word prefixes."""
import jax
import jax.numpy as jnp


def pallas_final_indices(ordinal,bases,keep,error,*,rank,interpret=False):
    """Return global indices [phase,word,shard,slot] and uint32 validity.

    Inputs come from phase_scan/prefixes/cap for the same frozen epoch.
    UINT32_MAX ordinals are invalid. Any cap error rejects every lane.
    Prefix+ordinal must fit uint64. Zero invalid index words are unspecified
    destinations: downstream MUST compact/gate by validity before balance.
    rank=None selects the current `core` rank under shard_map. Prefix lookup
    and index arithmetic stay in JAX device operations.
    """
    if (ordinal.ndim != 3 or ordinal.shape[0] != 2 or not ordinal.shape[1]
            or not ordinal.shape[2] or ordinal.shape[2]%128
            or bases.shape != (4,128) or keep.shape != (2,128)
            or error.shape != (1,128) or (rank is not None and not 0<=rank<128)
            or any(x.dtype != jnp.uint32 for x in (ordinal,bases,keep,error))):
        raise ValueError('invalid final index ABI')
    source_rank = (jax.lax.axis_index('core') if rank is None
                   else jnp.asarray(rank,jnp.int32))
    low_base = jnp.stack((bases[0,source_rank],bases[2,source_rank]))
    high_base = jnp.stack((bases[1,source_rank],bases[3,source_rank]))
    lo = low_base[:,None,None]+ordinal
    hi = high_base[:,None,None]+(lo<low_base[:,None,None]).astype(jnp.uint32)
    below = (hi<keep[1,0])|((hi==keep[1,0])&(lo<keep[0,0]))
    live = ((ordinal!=jnp.uint32(0xffffffff))&below&(error[0,0]==0))
    indices = jnp.stack((jnp.where(live,lo,jnp.uint32(0)),
                         jnp.where(live,hi,jnp.uint32(0))),axis=1)
    return indices,live.astype(jnp.uint32)
