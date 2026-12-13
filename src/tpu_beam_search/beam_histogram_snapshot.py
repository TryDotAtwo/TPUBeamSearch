"""Rank-local snapshots of frozen histogram publications."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_histogram_pair_sum import add_count_pairs, inclusive_count_pairs


def pallas_sum_committed_histograms(a,b,active,*,interpret=False):
    """Histograms [physical_shards,bins_padded], active lane per physical shard.

    Exact only for disjoint rows (for example, after final A/B deduplication).
    Returns [low32/high32,bins_padded]. Caller freezes selected versions through
    snapshot completion; this call is not a concurrent-writer snapshot protocol.
    At most128 physical shards in this control ABI. No local host count read.
    """
    if (a.ndim != 2 or not 1 <= a.shape[0] <= 128 or not a.shape[1] or a.shape[1]%128
            or b.shape != a.shape or active.shape != (1,128)
            or any(x.dtype != jnp.uint32 for x in (a,b,active))):
        raise ValueError('invalid committed histogram geometry')
    shards,width = a.shape
    def kernel(ha,hb,index,out):
        low = jnp.zeros((128,),jnp.uint32)
        high = jnp.zeros((128,),jnp.uint32)
        for shard in range(shards):
            value = jnp.where((index[0,shard]&jnp.uint32(1)) == 0,ha[shard],hb[shard])
            next_low = low+value
            high += (next_low < low).astype(jnp.uint32)
            low = next_low
        out[...] = jnp.stack((low,high))
    tile = pl.BlockSpec((shards,128),lambda i:(0,i))
    return pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((2,width),jnp.uint32),
        in_specs=(tile,tile,pl.BlockSpec((1,128))),
        out_specs=pl.BlockSpec((2,128),lambda i:(0,i)),
        grid=(width//128,),interpret=interpret,name='beam_committed_histogram_uint64_pair')(a,b,active)


def pallas_conservative_union_histogram(a, b, active, *, interpret=False):
    """Online lower bound for adjacent physical survivor rows A0,B0,A1,B1,...

    Inputs a/b are the two *publication versions* for each physical row.
    Choose each committed version independently. Per logical shard, take the
    maximum of the two cumulative counts, difference it back into bins, and
    sum only across disjoint logical shards. Result is [low32/high32, bins].
    """
    if (a.ndim != 2 or not 2 <= a.shape[0] <= 128 or a.shape[0] % 2
            or not a.shape[1] or a.shape[1] % 128 or b.shape != a.shape
            or active.shape != (1, 128)
            or any(x.dtype != jnp.uint32 for x in (a, b, active))):
        raise ValueError("expected committed versions for complete physical A/B pairs")
    physical, width = a.shape
    shards = physical // 2

    def max_sibling_low(low, high):
        # Compare both halves of the CDF even though only the low word is
        # needed for the per-bin difference.
        lo = low.reshape(shards, 2, -1)
        hi = high.reshape(shards, 2, -1)
        take_a = ((hi[:, 0] > hi[:, 1]) |
                  ((hi[:, 0] == hi[:, 1]) & (lo[:, 0] >= lo[:, 1])))
        return jnp.where(take_a, lo[:, 0], lo[:, 1])

    def kernel(ha, hb, versions, out, carry_low, carry_high):
        @pl.when(pl.program_id(0) == 0)
        def initialize():
            carry_low[...] = jnp.zeros((physical, 128), jnp.uint32)
            carry_high[...] = jnp.zeros((physical, 128), jnp.uint32)

        old_low = carry_low[:, :1]
        old_high = carry_high[:, :1]
        live = (versions[0, :physical] & jnp.uint32(1))[:, None]
        values = jnp.where(live == 0, ha[...], hb[...])
        low, high = inclusive_count_pairs(values, jnp.zeros_like(values))
        low, high = add_count_pairs(low, high, old_low, old_high)

        lower = max_sibling_low(low, high)
        before = jnp.concatenate((max_sibling_low(old_low, old_high),
                                  lower[:, :-1]), axis=1)
        # Each increase is bounded by max(A_bin,B_bin) and fits a uint32,
        # including when the cumulative maximum crosses a word boundary.
        delta = lower - before
        # Each halfword sum spans at most 64 shards and fits signed int32.
        mask = jnp.uint32(0xffff)
        low16 = jnp.sum((delta & mask).astype(jnp.int32), axis=0).astype(jnp.uint32)
        high16 = jnp.sum((delta >> 16).astype(jnp.int32), axis=0).astype(jnp.uint32)
        high16 += low16 >> 16
        out[0] = (low16 & mask) | (high16 << 16)
        out[1] = high16 >> 16
        carry_low[...] = jnp.broadcast_to(low[:, -1:], (physical, 128))
        carry_high[...] = jnp.broadcast_to(high[:, -1:], (physical, 128))

    tile = pl.BlockSpec((physical, 128), lambda i: (0, i))
    carry = pl.BlockSpec((physical, 128), lambda i: (0, 0))
    state = jax.ShapeDtypeStruct((physical, 128), jnp.uint32)
    histogram, _, _ = pl.pallas_call(
        kernel, grid=(width // 128,),
        in_specs=(tile, tile, pl.BlockSpec((1, 128))),
        out_specs=(pl.BlockSpec((2, 128), lambda i: (0, i)), carry, carry),
        out_shape=(jax.ShapeDtypeStruct((2, width), jnp.uint32), state, state),
        interpret=interpret, name="beam_conservative_logical_histogram",
    )(a, b, active)
    return histogram
