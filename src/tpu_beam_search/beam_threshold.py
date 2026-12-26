"""Exact carry-aware threshold scan over device-resident score histograms."""
import jax
from jax import lax
import jax.numpy as jnp


def _pair_prefix_rows(low,high):
    """Inclusive uint64-pair prefix for rows of exactly128 bins."""
    if low.shape != high.shape or low.ndim != 2 or low.shape[1] != 128:
        raise ValueError('threshold tile scan requires matching 128-bin rows')
    for distance in (1,2,4,8,16,32,64):
        prior_low = jnp.concatenate((jnp.zeros((low.shape[0],distance),low.dtype),
                                     low[:,:-distance]),axis=1)
        prior_high = jnp.concatenate((jnp.zeros((high.shape[0],distance),high.dtype),
                                      high[:,:-distance]),axis=1)
        next_low = low+prior_low
        high = high+prior_high+(next_low < low).astype(high.dtype)
        low = next_low
    return low,high


def _pair_prefix_vector(low,high):
    """Inclusive uint64-pair prefix for the bounded tile totals."""
    if low.shape != high.shape or low.ndim != 1:
        raise ValueError('threshold tile totals must be matching vectors')
    distance = 1
    while distance < low.shape[0]:
        prior_low = jnp.concatenate((jnp.zeros((distance,),low.dtype),low[:-distance]))
        prior_high = jnp.concatenate((jnp.zeros((distance,),high.dtype),high[:-distance]))
        next_low = low+prior_low
        high = high+prior_high+(next_low < low).astype(high.dtype)
        low = next_low
        distance *= 2
    return low,high


def _periodic_threshold_result(candidate, enough, prior):
    initialized = prior[1,0] != 0
    value = jnp.where(enough,
        jnp.where(initialized,jnp.minimum(prior[0,0],candidate),candidate),
        jnp.where(initialized,prior[0,0],jnp.uint32(0xffffffff)))
    selected = jnp.stack((value,(initialized|enough).astype(jnp.uint32)))[:,None]
    lanes = jnp.arange(128,dtype=jnp.int32)[None,:] == 0
    return jnp.where(lanes,selected,jnp.uint32(0))


@jax.named_call
def distributed_exact_threshold(histogram, beam, prior, *, bins, ranks):
    """Choose an exact cutoff from the bounded A/B winner histograms.

    The high plane is zero. The resident capacity plan bounds the combined
    record count across ranks, shards and both A/B banks below 2**31.
    """
    if (not 1 <= ranks <= 128 or histogram.ndim != 2 or histogram.shape[0] != 2
            or histogram.shape[1] % 128 or not 0 < bins <= histogram.shape[1] < 0x7fffffff
            or beam.shape != (2, 128) or prior.shape != (2, 128)
            or any(x.dtype != jnp.uint32 for x in (histogram, beam, prior))):
        raise ValueError('invalid exact threshold ABI')
    width = histogram.shape[1]
    values = histogram[0].astype(jnp.int32)
    rank = jnp.int32(0)
    if ranks > 1:
        # Give each rank a contiguous range of complete 128-bin tiles.
        values = jnp.pad(values, (0, -width % (ranks * 128)))
        values = lax.psum_scatter(values, 'core', scatter_dimension=0, tiled=True)
        rank = lax.axis_index('core')
    tiles = values.reshape((-1, 128))
    tile_totals = tiles.sum(axis=1, dtype=jnp.int32)
    tile_ends = jnp.cumsum(tile_totals, dtype=jnp.int32)
    if ranks > 1:
        totals = lax.all_gather(tile_ends[-1], 'core')
        earlier = jnp.arange(ranks, dtype=jnp.int32) < rank
        tile_ends += jnp.sum(jnp.where(earlier, totals, 0), dtype=jnp.int32)

    tile_ids = jnp.arange(tiles.shape[0], dtype=jnp.int32)
    beam_low, beam_high = beam[:, 0]
    eligible = (tile_ends.astype(jnp.uint32) >= beam_low) & (beam_high == 0)
    first = jnp.min(jnp.where(eligible, tile_ids, tiles.shape[0]))
    tile = jnp.minimum(first, tiles.shape[0] - 1)
    before_tile = tile_ends[tile] - tile_totals[tile]
    counts = jnp.cumsum(tiles[tile], dtype=jnp.int32) + before_tile
    tile_start = (rank.astype(jnp.uint32) * jnp.uint32(values.size)
                  + tile.astype(jnp.uint32) * 128)
    keys = tile_start + jnp.arange(128, dtype=jnp.uint32)
    reached = (first < tiles.shape[0]) & (counts.astype(jnp.uint32) >= beam_low)
    missing = jnp.int32(0x7fffffff)
    candidate = jnp.min(jnp.where(reached & (keys < jnp.uint32(bins)), keys.astype(jnp.int32),
                                  missing))
    if ranks > 1:
        candidate = lax.pmin(candidate, 'core')
    return _periodic_threshold_result(candidate.astype(jnp.uint32), candidate != missing, prior)


def distributed_exact_score_threshold(indices, beam, prior, *, bins, ranks):
    """Find the exact integer cutoff from one valid score per Hash128 winner.

    Missing entries carry a value >= bins. For 0 <= p <= bins, the number
    of entries < p equals the histogram prefix through p - 1. For positive
    K the largest p whose prefix is still short is the Kth score, or bins
    for insufficient winners. A zero beam retains the dense scan's bin 0.
    """
    if (type(bins) is not int or not 0 < bins < 1 << 31
            or not 1 <= ranks <= 128 or indices.dtype != jnp.int32
            or ranks * indices.size >= 1 << 31
            or beam.shape != (2, 128) or prior.shape != beam.shape
            or beam.dtype != jnp.uint32 or prior.dtype != jnp.uint32):
        raise ValueError('invalid distributed score prefix geometry')

    bits = bins.bit_length()

    def refine(step, lower):
        stride = jnp.int32(1) << jnp.int32(bits - 1 - step)
        probe = lower + stride
        count = jnp.sum(indices < probe, dtype=jnp.int32)
        if ranks > 1:
            count = lax.psum(count, 'core')
        short = (beam[1, 0] != 0) | (count.astype(jnp.uint32) < beam[0, 0])
        return jnp.where((probe <= bins) & short, probe, lower)

    with jax.named_scope('request2_exact_score_cdf'):
        key = lax.fori_loop(0, bits, refine, jnp.int32(0))
    return _periodic_threshold_result(key.astype(jnp.uint32), key < bins, prior)


def pallas_periodic_threshold(histogram,beam,prior,*,bins,interpret=False):
    """Return the first score whose exact prefix reaches ``beam``.

    Histogram and beam counts use uint64 as low/high uint32 pairs. The scan is
    expressed in JAX/XLA on the accelerator: the old multi-program Pallas scan
    had all histogram tiles writing one shared output scratch region, so its
    cross-tile carry was not ordered. ``interpret`` remains accepted for API
    compatibility but does not change execution placement.
    """
    if (histogram.ndim != 2 or histogram.shape[0] != 2 or histogram.shape[1]%128
            or not 0 < bins <= histogram.shape[1] < 0x7fffffff
            or beam.shape != (2,128) or prior.shape != (2,128)
            or any(x.dtype != jnp.uint32 for x in (histogram,beam,prior))):
        raise ValueError('invalid periodic threshold ABI')
    width = histogram.shape[1]
    tiles = width//128
    low = histogram[0].reshape((tiles,128))
    high = histogram[1].reshape((tiles,128))
    local_low,local_high = _pair_prefix_rows(low,high)
    tile_low,tile_high = _pair_prefix_vector(local_low[:,-1],local_high[:,-1])
    if tiles == 1:
        offset_low = jnp.zeros((1,),jnp.uint32)
        offset_high = jnp.zeros((1,),jnp.uint32)
    else:
        offset_low = jnp.concatenate((jnp.zeros((1,),jnp.uint32),tile_low[:-1]))
        offset_high = jnp.concatenate((jnp.zeros((1,),jnp.uint32),tile_high[:-1]))
    cdf_low = local_low+offset_low[:,None]
    cdf_high = local_high+offset_high[:,None]+(cdf_low < local_low).astype(jnp.uint32)
    indices = jnp.arange(width,dtype=jnp.uint32).reshape((tiles,128))
    valid = indices < jnp.uint32(bins)
    reached = (cdf_high > beam[1,0])|((cdf_high == beam[1,0])&(cdf_low >= beam[0,0]))
    candidate = jnp.min(jnp.where(valid&reached,indices,jnp.uint32(0x7fffffff)))
    return _periodic_threshold_result(candidate,candidate != jnp.uint32(0x7fffffff),prior)
