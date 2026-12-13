"""Stable block-count/prefix/scatter compaction for the final beam."""
import jax
import jax.numpy as jnp


def pallas_final_compact(meta,indices,valid,*,selection_capacity=None,
                        max_live_count=None,runtime_keep=None,
                        prior_error=None,interpret=False):
    """Return [11,power-of-two capacity]: meta8, global-index2, validity1.

    Live records arrive in ascending global-index order: less phase then equal
    phase, each in shard-major slot order from ``pallas_final_phase_scan`` and
    ``pallas_final_indices``. A stable nonzero over that live mask preserves
    this order and gathers only the bounded output records. The default output
    capacity is next-power-of-two(2*shards*capacity). A
    caller may supply a smaller compile-time selection capacity; the total
    local live count must fit ``max_live_count``, runtime K, and the output
    capacity before any scatter occurs. A rank may select fewer than global K
    when the source scores are skewed across ranks.
    Any prior or compaction error returns an all-zero packed array.
    """
    if (meta.ndim!=3 or meta.shape[0]!=8 or not meta.shape[1] or not meta.shape[2]
            or meta.shape[2]%128 or indices.shape!=(2,2,*meta.shape[1:])
            or valid.shape!=(2,*meta.shape[1:])
            or any(x.dtype!=jnp.uint32 for x in (meta,indices,valid))):
        raise ValueError('invalid final compaction ABI')
    shards,capacity=meta.shape[1:]
    full_capacity=1<<(2*shards*capacity-1).bit_length()
    if full_capacity>=0x80000000:
        raise ValueError('final compaction tile indices exceed signed32')
    if selection_capacity is None:
        n=full_capacity
    else:
        if (type(selection_capacity) is not int or selection_capacity<128
                or selection_capacity&(selection_capacity-1)
                or selection_capacity>full_capacity):
            raise ValueError('selection_capacity must be a power of two in [128, full capacity]')
        n=selection_capacity
    if (max_live_count is not None and (type(max_live_count) is not int
            or not 1<=max_live_count<=n)):
        raise ValueError('max_live_count must fit the selection capacity')
    if ((selection_capacity is not None or max_live_count is not None)
            and (runtime_keep is None or prior_error is None)):
        raise ValueError('bounded compaction requires runtime_keep and prior_error')
    if runtime_keep is not None and (runtime_keep.shape!=(2,128)
            or runtime_keep.dtype!=jnp.uint32):
        raise ValueError('invalid bounded compaction runtime_keep ABI')
    if prior_error is not None and (prior_error.shape!=(1,128)
            or prior_error.dtype!=jnp.uint32):
        raise ValueError('invalid bounded compaction error ABI')
    candidates=2*shards*capacity
    tile_width=128
    if candidates%tile_width:
        raise ValueError('final compaction candidates must have 128-wide tiles')

    # Stable nonzero returns only the bounded list of live source positions.
    # The previous path broadcast all eight metadata planes across both score
    # phases and concatenated an N-by-11 record matrix before scattering. At
    # the 4x-v5e K=1M geometry that temporary is 352 MiB per rank. Keep the
    # phase-major validity scan, but gather metadata only for selected slots.
    flat_live=valid.reshape((candidates,))!=0
    live_count=jnp.sum(flat_live.astype(jnp.uint32),dtype=jnp.uint32)
    bad=(live_count>jnp.uint32(n))
    if max_live_count is not None:
        bad|=live_count>jnp.uint32(max_live_count)
    if runtime_keep is not None:
        bad|=(runtime_keep[1,0]!=0)|(runtime_keep[0,0]>jnp.uint32(n))
        bad|=live_count>runtime_keep[0,0]
    if prior_error is not None:
        bad|=(prior_error[0,0]!=0)
    selected=jnp.nonzero(flat_live,size=n,fill_value=0)[0]
    per_phase=shards*capacity
    phase=(selected//per_phase).astype(jnp.int32)
    phase_position=(selected%per_phase).astype(jnp.int32)
    shard=(phase_position//capacity).astype(jnp.int32)
    slot=(phase_position%capacity).astype(jnp.int32)
    selected_meta=meta[:,shard,slot]
    selected_low=indices[phase,0,shard,slot]
    selected_high=indices[phase,1,shard,slot]
    output_live=((jnp.arange(n,dtype=jnp.uint32)<live_count)&(~bad))
    packed=jnp.concatenate((
        jnp.where(output_live[None,:],selected_meta,jnp.uint32(0)),
        jnp.where(output_live,selected_low,jnp.uint32(0))[None,:],
        jnp.where(output_live,selected_high,jnp.uint32(0))[None,:],
        output_live.astype(jnp.uint32)[None,:]),axis=0)
    error=jnp.zeros((1,128),jnp.uint32).at[0,0].set(bad.astype(jnp.uint32))
    return packed,error
