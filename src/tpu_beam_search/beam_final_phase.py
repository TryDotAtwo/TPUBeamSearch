"""Source-ordered final score phase marking over clean shard prefixes."""
import jax.numpy as jnp


def pallas_final_phase_masks(scores,clean,threshold,*,interpret=False):
    """uint32[shards,capacity] -> uint32[2,shards,capacity] masks.

    Clean counts are padded [1,ceil(shards/128)*128], each <=capacity.
    Caller freezes clean shards and supplies exact uint32 score keys, not
    floating scores or histogram bins. XLA broadcasts each clean prefix over
    candidate positions; this metadata-heavy phase avoids a large per-program
    Mosaic tile. No selection, compaction or cap here.
    """
    if (scores.ndim != 2 or not scores.shape[0] or not scores.shape[1]
            or scores.shape[1]%128
            or clean.shape != (1,((scores.shape[0]+127)//128)*128)
            or threshold.shape != (1,)
            or any(x.dtype != jnp.uint32 for x in (scores,clean,threshold))):
        raise ValueError('invalid final phase ABI')
    shard_counts = clean[0,:scores.shape[0]]
    slots = jnp.arange(scores.shape[1],dtype=jnp.uint32)
    live = slots[None,:] < shard_counts[:,None]
    less = (live & (scores < threshold[0])).astype(jnp.uint32)
    equal = (live & (scores == threshold[0])).astype(jnp.uint32)
    return jnp.stack((less,equal),axis=0)
