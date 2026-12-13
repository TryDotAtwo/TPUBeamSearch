"""Bounded S2-slot to whole-ring S3 deduplication correctness path.

This path preserves the ring-wide duplicate boundary and native payload IDs.
It is connected to the opt-in serialized search path, does not overlap producer
slots, and uses the existing HBM bitonic baseline rather than a tuned TPU sort.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_external_sort import pallas_sort_unique_candidates


def pallas_ring_stream3_dedup(words, parent_counts, slot_errors, threshold, *,
                              parent_batch, move_count, interpret=False):
    """Threshold and deduplicate one whole S3 ring across padded S2 slots.

    ``words`` is [slots,8,padded_candidates_per_slot]. Each slot contributes
    its parent-major prefix, ``parent_counts[0,slot] * move_count`` records;
    parent and move metadata are already present in the words. Ring payload
    IDs use slot * (parent_batch * move_count) + local candidate, without TPU
    padding. Invalid counts or any slot error reject the complete ring.

    Returns unique words, their original ring payload IDs, a padded count and
    fatal flag. The result is private; coordinating errors and publishing to
    S3/S4 and other ranks remains the caller's responsibility.
    """
    if (words.ndim != 3 or words.shape[1] != 8 or words.dtype != jnp.uint32
            or type(parent_batch) is not int or parent_batch <= 0
            or type(move_count) is not int or not 1 <= move_count <= 256
            or parent_counts.shape != (1, 128) or slot_errors.shape != (1, 128)
            or threshold.shape != (1,)
            or any(value.dtype != jnp.uint32 for value in (parent_counts, slot_errors, threshold))):
        raise ValueError('invalid S3 ring inputs')
    slot_count, _, padded_slot = words.shape
    candidates_per_slot = parent_batch * move_count
    if (not 1 <= slot_count <= 128 or padded_slot < 128 or padded_slot % 128
            or candidates_per_slot > padded_slot or candidates_per_slot > 0xffffffff):
        raise ValueError('invalid S3 ring slot geometry')
    capacity = 1 << (slot_count * padded_slot - 1).bit_length()
    if capacity > 16384:
        raise ValueError('S3 ring exceeds bounded external-sort capacity')
    slot_tiles = padded_slot // 128

    def check(counts, errors, out):
        lanes = jnp.arange(128, dtype=jnp.int32)[None]
        failed = jnp.any((lanes < slot_count)
                         & ((counts[...] > jnp.uint32(parent_batch)) | (errors[...] != 0)))
        out[...] = jnp.where(lanes == 0, failed.astype(jnp.uint32), jnp.uint32(0))

    status = pl.pallas_call(check, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
        interpret=interpret, name='beam_ring_slot_preflight')(parent_counts, slot_errors)

    def prepare(src, counts, cutoff, failure, out):
        tile = pl.program_id(0)
        slot = tile // slot_tiles
        lane = (tile % slot_tiles) * 128 + jnp.arange(128, dtype=jnp.int32)
        ctl_lanes = jnp.arange(128, dtype=jnp.int32)
        parents = jnp.sum(jnp.where(ctl_lanes == slot, counts[0], jnp.uint32(0))
                          .astype(jnp.int32)).astype(jnp.uint32)
        safe_parents = jnp.where(parents <= jnp.uint32(parent_batch), parents, jnp.uint32(0))
        value = src[0]
        valid = ((slot < slot_count) & (lane.astype(jnp.uint32) < safe_parents * jnp.uint32(move_count))
                 & (value[6] <= cutoff[0]) & (failure[0, 0] == 0))
        payload = (slot * candidates_per_slot + lane).astype(jnp.uint32)
        position = (tile * 128 + jnp.arange(128, dtype=jnp.int32)).astype(jnp.uint32)
        out[...] = jnp.concatenate((value, payload[None], valid[None].astype(jnp.uint32),
                                     position[None]), axis=0)

    src_spec = pl.BlockSpec((1, 8, 128),
        lambda tile: (jnp.minimum(tile // slot_tiles, slot_count - 1), 0, tile % slot_tiles))
    tile_spec = pl.BlockSpec((11, 128), lambda tile: (0, tile))
    data = pl.pallas_call(prepare, out_shape=jax.ShapeDtypeStruct((11, capacity), jnp.uint32),
        in_specs=(src_spec, pl.BlockSpec((1, 128)), pl.BlockSpec((1,)), pl.BlockSpec((1, 128))),
        out_specs=tile_spec, grid=(capacity // 128,), interpret=interpret,
        name='beam_ring_prepare')(words, parent_counts, threshold, status)
    unique = pallas_sort_unique_candidates(data, mode='stream3', interpret=interpret)

    def finish(records, result, payload, counts):
        value = records[...]
        valid = value[9] != 0
        neutral = jnp.where(jnp.arange(8, dtype=jnp.int32)[:, None] == 6,
                            jnp.uint32(0xffffffff), jnp.uint32(0))
        result[...] = jnp.where(valid[None], value[:8], neutral)
        payload[...] = jnp.where(valid[None], value[8:9], jnp.uint32(0))
        amount = jnp.sum(valid.astype(jnp.int32)).astype(jnp.uint32)
        counts[...] = jnp.where(jnp.arange(128)[None] == 0, amount, jnp.uint32(0))

    result, payload, tile_counts = pl.pallas_call(finish,
        out_shape=(jax.ShapeDtypeStruct((8, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32)),
        in_specs=(tile_spec,),
        out_specs=(pl.BlockSpec((8, 128), lambda tile: (0, tile)),
                   pl.BlockSpec((1, 128), lambda tile: (0, tile)),
                   pl.BlockSpec((1, 128), lambda tile: (0, tile))),
        grid=(capacity // 128,), interpret=interpret, name='beam_ring_unique_finish')(unique)

    def total(counts, out):
        amount = jnp.sum(counts[...].astype(jnp.int32)).astype(jnp.uint32)
        out[...] = jnp.where(jnp.arange(128)[None] == 0, amount, jnp.uint32(0))

    count = pl.pallas_call(total, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
        in_specs=(pl.BlockSpec(tile_counts.shape),), out_specs=pl.BlockSpec((1, 128)),
        interpret=interpret, name='beam_ring_unique_count')(tile_counts)
    return result, payload, count, status
