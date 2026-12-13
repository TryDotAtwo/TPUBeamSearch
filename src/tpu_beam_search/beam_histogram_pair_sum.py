"""Exact addition and prefix sums of beam counts stored as low/high uint32."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def add_count_pairs(low, high, other_low, other_high):
    total = low + other_low
    return total, high + other_high + (total < low).astype(jnp.uint32)


def inclusive_count_pairs(low, high):
    """Inclusive uint64 prefix sum along the last 128 lanes of a TPU tile."""
    # Keep all intermediates nonempty. A tuple associative_scan produces
    # zero-size slices that the TPU Mosaic lowering rejects.
    for distance in (1, 2, 4, 8, 16, 32, 64):
        zeros = jnp.zeros_like(low[..., :distance])
        shifted_low = jnp.concatenate((zeros, low[..., :-distance]), axis=-1)
        shifted_high = jnp.concatenate((zeros, high[..., :-distance]), axis=-1)
        low, high = add_count_pairs(low, high, shifted_low, shifted_high)
    return low, high


def pallas_sum_histogram_pairs(pairs,*,interpret=False):
    """Rows are rank0 low/high, rank1 low/high, etc. Total must fit uint64.

    Zero padding is a caller contract. Each rank's high plane contributes to
    the result in addition to carries from adding the low planes.
    """
    if (pairs.ndim != 2 or pairs.shape[0]%2 or not 2 <= pairs.shape[0] <= 256
            or not pairs.shape[1] or pairs.shape[1]%128 or pairs.dtype != jnp.uint32):
        raise ValueError('histogram pairs require uint32 [2*ranks,128-aligned bins]')
    planes,width = pairs.shape
    def kernel(source,out):
        low = jnp.zeros((128,),jnp.uint32)
        high = jnp.zeros((128,),jnp.uint32)
        for rank in range(planes//2):
            low,high = add_count_pairs(low, high, source[2*rank], source[2*rank+1])
        out[...] = jnp.stack((low,high))
    return pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((2,width),jnp.uint32),
        in_specs=(pl.BlockSpec((planes,128),lambda i:(0,i)),),
        out_specs=pl.BlockSpec((2,128),lambda i:(0,i)),grid=(width//128,),
        interpret=interpret,name='beam_global_histogram_pair_sum')(pairs)
