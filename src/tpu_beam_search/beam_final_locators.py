"""Compact final A/B winners retain packed provenance or a source address."""

import jax
from jax import lax
import jax.numpy as jnp

from .beam_external_sort import _first_sorted_group, _survivor_ranks


_SENTINEL = 0xffffffff
_ADDRESS_BIT = 1 << 31
_PARENT_BITS = 19


def _ordered_locators(a, b, a_count, b_count, cutoff, shard):
    capacity = a.shape[1]
    lane = jnp.arange(capacity, dtype=jnp.int32)
    from_a = lane < a_count
    b_row = jnp.maximum(0, lane - a_count.astype(jnp.int32))
    records = jnp.where(from_a[None], a, b[:, b_row])
    score = records[6]
    sentinel = jnp.uint32(_SENTINEL)
    live = (lane < a_count + b_count) & (score <= cutoff) & (score != sentinel)
    location = jnp.where(from_a, lane, b_row + capacity).astype(jnp.uint32)
    location += shard * jnp.uint32(2 * capacity)
    location = jnp.where(live, location, sentinel)
    hash_score = tuple(jnp.where(live, records[i], sentinel) for i in (3, 2, 1, 0, 6))
    parent, high, route = records[4], records[5], records[7]
    narrow = ((high == 0) & (parent < 1 << _PARENT_BITS)
              & ((route & jnp.uint32(0xfffcfc00)) == 0))

    def ordered(provenance, *, packed_payload):
        keys = (*hash_score, *(jnp.where(live, key, sentinel) for key in provenance), location)
        result = lax.sort(keys, num_keys=len(keys), is_stable=False)
        first = _first_sorted_group(jnp.stack(result[:4]))
        keep = first & (result[-1] != sentinel)
        payload = result[5] if packed_payload else result[-1] | jnp.uint32(_ADDRESS_BIT)
        return result[4], payload, keep

    def packed():
        packed_route = ((route >> 6) & jnp.uint32(0xc00)) | (route & jnp.uint32(0x3ff))
        # The sorted provenance key already has the three output fields.
        return ordered(((parent << 12) | packed_route,), packed_payload=True)

    return lax.cond(jnp.all(~live | narrow), packed,
                    lambda: ordered((high, parent, route), packed_payload=False))


def compact_final_locators(a, b, controls, rejected, cutoff, *, bins, preserve_positions=False):
    """Read-only union for a globally admitted compact span (A+B <= span).

    With ``preserve_positions``, counts bound each shard's last live position
    and sentinel-marked duplicate holes remain within that extent.
    """
    shards, _, capacity = a.shape
    if 2 * shards * capacity > _ADDRESS_BIT:
        raise ValueError('compact locator addresses exceed signed32')
    width = ((bins + 127) // 128) * 128
    neutral = jnp.full((2, capacity), _SENTINEL, jnp.uint32)
    initial_histogram = jnp.zeros((width,), jnp.uint32)
    raw = controls[:, :2, 0] + controls[:, 2:4, 0]
    invalid = jnp.any(raw[:, 0] + raw[:, 1] > jnp.uint32(capacity))
    failed = (rejected[0, 0] != 0) | invalid

    def merge(histogram, pair):
        first, second, amounts, shard = pair

        def sort_pair():
            score, source, keep = _ordered_locators(first, second, *amounts, cutoff[0], shard)
            if preserve_positions:
                lane = jnp.arange(1, capacity + 1, dtype=jnp.uint32)
                count = jnp.max(jnp.where(keep, lane, jnp.uint32(0)))
                values = jnp.where(keep[None, :], jnp.stack((score, source)), neutral)
            else:
                prior, count = _survivor_ranks(keep, 128)
                lane = jnp.arange(capacity, dtype=jnp.int32)
                position = jnp.where(keep, prior, capacity + lane)
                values = neutral.at[:, position].set(jnp.stack((score, source)), mode='drop',
                                                      unique_indices=True)
            in_bins = keep & (score < jnp.uint32(bins))
            destination = jnp.where(in_bins, score, jnp.uint32(width)).astype(jnp.int32)
            hist = histogram.at[destination].add(in_bins.astype(jnp.uint32), mode='drop')
            return hist, (values, count.astype(jnp.uint32))

        return lax.cond(jnp.any(amounts != 0), sort_pair,
                        lambda: (histogram, (neutral, jnp.uint32(0))))

    # Each pair fits in virtual sibling A. Omitting all empty B siblings
    # leaves the donor's shard/Hash128 order unchanged.
    histogram, (records, counts) = lax.cond(
        failed,
        lambda: (initial_histogram, (jnp.broadcast_to(neutral, (shards, 2, capacity)),
                                     jnp.zeros((shards,), jnp.uint32))),
        lambda: lax.scan(merge, initial_histogram, (a, b, raw, jnp.arange(shards, dtype=jnp.uint32))),
    )
    counts = jnp.pad(counts[None], ((0, 0), (0, (-shards) % 128)))
    error = rejected.at[0, 0].set(failed.astype(jnp.uint32))
    return records, counts, error, jnp.stack((histogram, jnp.zeros_like(histogram)))


def read_selected_provenance(packed, a, b, controls, error):
    """Decode packed winners and resolve source addresses for wide records."""
    shards, _, capacity = a.shape
    payload = packed[0]
    live = packed[3] != 0
    wide = (payload & jnp.uint32(_ADDRESS_BIT)) != 0
    route = ((payload & jnp.uint32(0xc00)) << 6) | (payload & jnp.uint32(0x3ff))
    decoded = jnp.stack((payload >> 12, jnp.zeros_like(payload), route))
    rejected = error[0, 0] != 0

    def restore_wide():
        source = payload & jnp.uint32(_ADDRESS_BIT - 1)
        bank = source // jnp.uint32(capacity)
        row = source % jnp.uint32(capacity)
        shard = jnp.minimum(bank >> 1, jnp.uint32(shards - 1))
        sibling = bank & jnp.uint32(1)
        limit = controls[shard, sibling, 0] + controls[shard, sibling + 2, 0]
        valid = (bank < 2 * shards) & (row < limit)
        failed = jnp.any(live & wide & ~valid)
        active = live & wide & valid & ~failed
        shard = jnp.where(active, shard, 0)
        row = jnp.where(active, row, 0)
        plane = jnp.array((4, 5, 7), jnp.int32)[:, None]
        metadata = jnp.where(sibling[None] == 0, a[shard, plane, row], b[shard, plane, row])
        return jnp.where(wide[None], metadata, decoded), failed

    metadata, invalid = lax.cond(~rejected & jnp.any(live & wide), restore_wide,
                                 lambda: (decoded, jnp.bool_(False)))
    restored = jnp.concatenate((metadata, packed[1:]))
    failed = rejected | invalid
    return jnp.where(live[None] & ~failed, restored, jnp.uint32(0)), error.at[0, 0].set(
        failed.astype(jnp.uint32))
