"""Stable rank grouping with 128-record XLA prefixes and bounded scatter."""
import jax.numpy as jnp
from jax import lax


def _rank_bucket_capacity(world_size):
    """Small power-of-two prefix width; never expands to 128 on four ranks."""
    return 1 << (world_size - 1).bit_length()


def _group_final_positions(payload, ranks, valid, world_size):
    if (payload.ndim != 2 or not payload.shape[0] or payload.shape[1] < 128
            or payload.shape[1] & (payload.shape[1] - 1)
            or payload.shape[1] >= 1 << 31
            or ranks.shape != (1, payload.shape[1])
            or valid.shape != ranks.shape
            or not isinstance(world_size, int) or not 1 <= world_size <= 128
            or any(x.dtype != jnp.uint32 for x in (payload, ranks, valid))):
        raise ValueError('invalid final grouping ABI')

    n = payload.shape[1]
    tiles = n // 128
    bucket_capacity = _rank_bucket_capacity(world_size)
    tile_ranks = ranks.reshape((tiles, 128))
    tile_live = valid.reshape((tiles, 128)) != 0
    owner = jnp.arange(bucket_capacity, dtype=jnp.uint32)
    routed = tile_live & (tile_ranks < world_size)
    hits = routed[None, :, :] & (tile_ranks[None, :, :] == owner[:, None, None])
    prefixes = lax.cumsum(hits.astype(jnp.uint32), axis=2)
    rank_local = jnp.sum(jnp.where(hits, prefixes, jnp.uint32(0)), axis=0)
    invalid = tile_live & ~routed
    bad_prefixes = lax.cumsum(invalid.astype(jnp.uint32), axis=1)
    local_ordinals = jnp.where(
        tile_live,
        jnp.where(routed, rank_local, bad_prefixes) - jnp.uint32(1),
        jnp.uint32(0),
    ).reshape((1, n))
    rank_counts = prefixes[:, :, -1]
    rank_prefix = lax.associative_scan(jnp.add, rank_counts, axis=1)
    rank_tile_bases = rank_prefix - rank_counts
    rank_totals = rank_prefix[:, -1]
    rank_base_prefix = lax.associative_scan(jnp.add, rank_totals, axis=0)
    rank_bases = rank_base_prefix - rank_totals

    bad_counts = bad_prefixes[:, -1]
    bad_prefix = lax.associative_scan(jnp.add, bad_counts, axis=0)
    bad_tile_bases = bad_prefix - bad_counts
    total_valid_routes = rank_base_prefix[-1]

    rank = ranks[0, :]
    in_range = rank < jnp.uint32(world_size)
    safe_rank = jnp.where(in_range, rank, jnp.uint32(0)).astype(jnp.int32)
    source_tile = jnp.arange(n, dtype=jnp.int32) // 128
    route_base = rank_bases[safe_rank] + rank_tile_bases[
        safe_rank, source_tile]
    invalid_base = total_valid_routes + bad_tile_bases[source_tile]
    prefix = jnp.where(in_range, route_base, invalid_base)
    destination = prefix + local_ordinals[0, :]
    return destination, rank_bases[:world_size], rank_totals[:world_size], bad_prefix[-1]


def scatter_final_payload(payload, destinations, valid, *, fill_value=0):
    """Write stable prefix positions and drop all inactive records."""
    n = payload.shape[1]
    if n < 128 or n & (n - 1) or n >= 1 << 31:
        raise ValueError('invalid final grouping capacity')
    # Each live route has its own prefix position. Dropped lanes also have
    # distinct indices, all outside the output and within signed int32.
    lane = jnp.arange(n, dtype=jnp.int32)
    indices = jnp.where(valid[0] != 0, destinations.astype(jnp.int32), n + lane)
    return jnp.full_like(payload, fill_value).at[:, indices].set(
        payload, mode='drop', unique_indices=True)


def final_interval_table(starts, counts, bad):
    """Pack exclusive starts, counts and bad-route count for the chunk reader."""
    routes = jnp.pad(jnp.stack((starts, counts)), ((0, 0), (0, 128 - counts.shape[0])))
    errors = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(bad)
    return jnp.concatenate((routes, errors))


def group_final_payload(payload, ranks, valid, *, world_size):
    """Group payload and derive the transport intervals from the same prefix."""
    positions, starts, counts, bad = _group_final_positions(payload, ranks, valid, world_size)
    return scatter_final_payload(payload, positions, valid), final_interval_table(starts, counts, bad)


def pallas_group_final_records(payload, ranks, valid, *, world_size,
                               interpret=False):
    """Return payload planes followed by rank, source ordinal, and validity.

    Live records are stably bucketed by rank. Invalid live routes remain after
    valid records so interval diagnostics can report them. ``interpret`` is
    retained for caller compatibility.
    """
    positions, _, _, _ = _group_final_positions(payload, ranks, valid, world_size)
    source_ordinal = jnp.arange(payload.shape[1], dtype=jnp.uint32)
    records = jnp.concatenate((
        payload,
        ranks,
        source_ordinal[None, :],
        (valid != 0).astype(jnp.uint32),
    ), axis=0)
    return scatter_final_payload(records, positions, valid)
