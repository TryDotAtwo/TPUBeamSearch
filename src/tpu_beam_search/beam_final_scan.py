"""Ordered tiled phase ordinals; local count contract is uint32."""
import jax
from jax import lax
import jax.numpy as jnp


def pallas_final_phase_scan(masks,*,interpret=False):
    """Return same-shape ordinals and phase counts [2,128] in lane0.

    Input is binary uint32[2,shards,capacity]. Unselected ordinals are
    UINT32_MAX. Per-tile scans are followed by an exact prefix over tile
    counts in shard-major order. Counts are local, not global.
    """
    if (masks.ndim != 3 or masks.shape[0] != 2 or not masks.shape[1]
            or not masks.shape[2] or masks.shape[2]%128
            or masks.shape[1]*masks.shape[2] >= 0xffffffff or masks.dtype != jnp.uint32):
        raise ValueError('invalid final phase scan ABI')
    values_per_tile = 128
    tiles = masks.shape[2] // values_per_tile
    tiled = masks.reshape((2,masks.shape[1],tiles,values_per_tile))
    local_prefix = lax.associative_scan(jnp.add,tiled,axis=3)
    local_ordinals = jnp.where(tiled != 0,local_prefix-jnp.uint32(1),
                               jnp.uint32(0xffffffff))
    tile_counts = jnp.sum(tiled,axis=3,dtype=jnp.uint32)
    flat_counts = tile_counts.reshape((2,-1))
    inclusive = lax.associative_scan(jnp.add,flat_counts,axis=1)
    exclusive = inclusive-flat_counts
    offsets = jnp.repeat(exclusive,values_per_tile,axis=1).reshape(
        (2,masks.shape[1],masks.shape[2]))
    ordinals = jnp.where(masks != 0,
        local_ordinals.reshape(masks.shape)+offsets,jnp.uint32(0xffffffff))
    counts = jnp.zeros((2,128),jnp.uint32).at[:,0].set(inclusive[:,-1])
    return ordinals,counts
