"""Donor final placement that keeps selected states on their parent rank."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .beam_final_history import pallas_final_history_records
from .beam_final_live_tiles import OWNED_ORDINAL_PAD
from .beam_final_request import pallas_final_requests, pallas_reuse_final_request_rows


class FinalRequestPlacement(NamedTuple):
    """Birth-major positions, total counts and the surplus tail per birth."""

    positions: jax.Array
    counts: jax.Array
    balance_counts: jax.Array | None = None


def _birth_order(world_size):
    birth = jnp.arange(world_size, dtype=jnp.int32)[:, None]
    slot = jnp.arange(world_size, dtype=jnp.int32)[None, :]
    return jnp.where(slot == 0, birth, slot - (slot <= birth))


def plan_final_birth_routes(winners, quotas):
    """Map phase/owner/birth counts to birth/target counts and target bases.

    Counts must agree with the quotas and fit the search's signed32 beam
    limit. All ranks are on one node. Each birth keeps its diagonal quota
    first, then surplus and room are paired in ascending rank order.
    """
    world_size = quotas.shape[0]
    if (not 1 <= world_size <= 127 or quotas.shape != (world_size,)
            or winners.shape != (2, world_size, world_size)
            or winners.dtype != jnp.uint32 or quotas.dtype != jnp.uint32):
        raise ValueError('invalid final birth count geometry')
    total = jnp.sum(winners, axis=(0, 1), dtype=jnp.uint32)
    diagonal = jnp.minimum(total, quotas)
    routes = jnp.diag(diagonal)

    def assign(pair, state):
        surplus, room, routes = state
        birth, target = pair // world_size, pair % world_size
        count = jnp.minimum(surplus[birth], room[target])
        return (surplus.at[birth].add(-count), room.at[target].add(-count),
                routes.at[birth, target].add(count))

    _, _, routes = lax.fori_loop(
        0, world_size * world_size, assign,
        (total - diagonal, quotas - diagonal, routes))
    order = _birth_order(world_size)
    lengths = jnp.take_along_axis(routes, order, axis=1)
    ends = lax.cumsum(lengths, axis=1)
    rows = winners.reshape((2 * world_size, world_size))
    row_ends = lax.cumsum(rows, axis=0)
    # Intersect each phase/owner/birth cell with that birth's target spans.
    lo = jnp.maximum((row_ends - rows)[:, :, None], (ends - lengths)[None, :, :])
    hi = jnp.minimum(row_ends[:, :, None], ends[None, :, :])
    overlaps = jnp.maximum(hi, lo) - lo
    birth = jnp.arange(world_size, dtype=jnp.int32)[:, None]
    target = jnp.arange(world_size, dtype=jnp.int32)[None, :]
    slot = jnp.where(birth == target, 0, target + (target < birth))
    by_target = jnp.take_along_axis(overlaps, slot[None, :, :], axis=2)
    row_counts = jnp.sum(by_target, axis=1, dtype=jnp.uint32)
    bases = lax.cumsum(row_counts, axis=0) - row_counts
    return routes, bases.reshape(winners.shape)


def _tiled_inclusive_prefix(mask):
    tiles = mask.reshape((-1, 128))
    within = lax.cumsum(tiles.astype(jnp.uint32), axis=1)
    totals = within[:, -1]
    before = lax.cumsum(totals, axis=0) - totals
    return (within + before[:, None]).reshape(mask.shape)


def place_final_birth_rows(packed, counts, keep, quotas, prior_error, *, world_size,
                           history_from_requests=False, reuse_packed=False, interpret=False):
    """Place exact packed winners before the existing checked delivery path.

    The only new collective carries two counts per birth plus one error flag.
    Parent source remains in the packed route. Target order restricts the
    original phase/owner/shard/key order to records assigned to that target.
    """
    rank = lax.axis_index('core')
    u32 = jnp.uint32
    total_less = jnp.sum(counts[0, :world_size], dtype=u32)
    if packed.shape[0] == 4:
        route, index_low = packed[2], packed[3]
        # INVALID remains live and fails the runtime keep bound on every rank.
        valid = index_low != u32(OWNED_ORDINAL_PAD)
        less = index_low < total_less
        bad_index = index_low >= keep[0, 0]
    else:
        if reuse_packed:
            route = packed[-4]
        else:
            metadata = packed[:-3]
            route = metadata[-1]
        index_low, index_high, validity = packed[-3:]
        valid = validity != 0
        less = (index_high == 0) & (index_low < total_less)
        bad_index = (index_high != 0) | (index_low >= keep[0, 0])
    birth = route >> u32(16)
    selected_count = jnp.sum(valid, dtype=u32)
    local_less = jnp.where(valid & less, birth, u32(world_size))
    local_equal = jnp.where(valid & ~less, birth, u32(world_size))

    def count_birth(source, rows):
        return rows.at[:, source].set(jnp.stack((
            jnp.sum(local_less == source, dtype=u32),
            jnp.sum(local_equal == source, dtype=u32),
        )))

    local = lax.fori_loop(0, world_size, count_birth,
                         jnp.zeros((2, world_size), dtype=u32))
    bad_local = ((prior_error[0, 0] != 0)
                 | (keep[1, 0] != 0) | (keep[0, 0] >= u32(1 << 31))
                 | (jnp.sum(local, dtype=u32) != selected_count)
                 | jnp.any(valid & bad_index)
                 | (jnp.sum(local[0], dtype=u32) != counts[0, rank])
                 | (jnp.sum(local[1], dtype=u32) > counts[1, rank]))
    if history_from_requests:
        # The selecting rank will be recovered from the request's ICI source.
        owner = (route >> u32(8)) & u32(255)
        bad_local |= jnp.any(valid & (owner != rank))
    wire = jnp.concatenate((local.reshape(-1), bad_local[None].astype(u32)))
    wire = lax.all_gather(wire, 'core')
    winners = wire[:, :-1].reshape((world_size, 2, world_size)).transpose(1, 0, 2)
    bad = jnp.any(wire[:, -1] != 0) | (jnp.sum(winners, dtype=u32) != keep[0, 0])
    # Every rank uses the same counts, destination table and validity decision.
    winners = jnp.where(bad, u32(0), winners)
    routes, bases = plan_final_birth_routes(winners, jnp.where(bad, u32(0), quotas))
    prior = lax.cumsum(winners.reshape((2 * world_size, world_size)), axis=0)
    prior = prior.reshape(winners.shape) - winners
    order = _birth_order(world_size)
    ordered_routes = jnp.take_along_axis(routes, order, axis=1)
    route_ends = lax.cumsum(ordered_routes, axis=1)
    empty = jnp.zeros(birth.shape, dtype=u32)
    if history_from_requests:
        my_winners = winners[:, rank]
        request_counts = jnp.sum(my_winners, axis=0, dtype=u32)
        request_starts = lax.cumsum(request_counts, axis=0) - request_counts
        # A birth keeps the first diagonal span of the global phase/owner
        # order. Within this owner's requests it is still a prefix, possibly
        # ending inside the less or equal phase.
        my_prior = prior[:, rank]
        diagonal = route_ends[:, 0]
        local_rows = jnp.minimum(my_winners, jnp.maximum(diagonal, my_prior) - my_prior)
        balance_counts = request_counts - jnp.sum(local_rows, axis=0, dtype=u32)

    def place_birth(source, state):
        destination, request_positions = state
        live = valid & (birth == source)
        # Local records are already less then equal. The combined local
        # ordinal excludes this rank's less contribution from the equal row.
        local_ordinal = _tiled_inclusive_prefix(live) - u32(1)
        if history_from_requests:
            request_positions = jnp.where(live, local_ordinal + request_starts[source],
                                          request_positions)
        offset = jnp.where(less, prior[0, rank, source],
                           prior[1, rank, source] - winners[0, rank, source])
        ordinal = local_ordinal + offset
        if world_size <= 8:
            # Count the right-biased boundaries before the last slot. This
            # skips empty slots and keeps out-of-range padding in bounds.
            slot = jnp.zeros_like(ordinal, dtype=jnp.int32)
            for boundary in range(world_size - 1):
                slot += (ordinal >= route_ends[source, boundary]).astype(jnp.int32)
            target = jnp.where(slot == 0, source, slot - (slot <= source)).astype(u32)
        else:
            slot = jnp.searchsorted(route_ends[source], ordinal, side='right')
            target = order[source, jnp.minimum(slot, world_size - 1)].astype(u32)
        return jnp.where(live, target, destination), request_positions

    destination, request_positions = lax.fori_loop(
        0, world_size, place_birth, (empty, empty if history_from_requests else None))
    valid = valid & ~bad

    def index_target(target, indices):
        live = valid & (destination == target)
        ordinal = _tiled_inclusive_prefix(live) - u32(1)
        # The equal row needs the preceding local less count removed, not
        # the global target prefix. Keep that count on device.
        local_less_count = jnp.sum(live & less, dtype=u32)
        offset = jnp.where(less, bases[0, rank, target],
                           bases[1, rank, target] - local_less_count)
        return jnp.where(live, ordinal + offset, indices)

    indices = lax.fori_loop(0, world_size, index_target, empty)[None, :]
    destinations = jnp.where(valid, destination, u32(0))[None, :]
    live = valid[None, :].astype(u32)
    if reuse_packed:
        requests = pallas_reuse_final_request_rows(packed, indices, destinations, live, interpret=interpret)
        sources = history = None
    else:
        meta = jnp.where(live != 0, metadata, u32(0))
        requests, sources = pallas_final_requests(meta, indices, destinations, interpret=interpret)
        history = None if history_from_requests else pallas_final_history_records(
            meta, indices, live, interpret=interpret)
    error = jnp.zeros((1, 128), dtype=u32).at[0, 0].set(bad.astype(u32))
    placement = (FinalRequestPlacement(request_positions, request_counts, balance_counts)
                 if history_from_requests else None)
    return requests, sources, live, history, destinations, error, placement
