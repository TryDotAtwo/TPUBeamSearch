"""Exact final selection and birth placement for the TorchTPU engine."""

from functools import lru_cache
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .torch_transport import pack_by_destination


class TorchFinal(NamedTuple):
    frontier: torch.Tensor
    count: torch.Tensor
    history_parent: torch.Tensor
    history_route: torch.Tensor
    cutoff: torch.Tensor
    moved: torch.Tensor
    error: torch.Tensor


def _placement(winners, quotas):
    """Plan single-host placement in phase, dedup-owner and birth order."""
    world = quotas.shape[0]
    ranks = torch.arange(world, device=quotas.device, dtype=torch.int32)
    births = winners.sum(dim=0, dtype=torch.int32)
    kept = torch.minimum(births, quotas)
    surplus, deficit = births - kept, quotas - kept
    surplus_end = surplus.cumsum(0, dtype=torch.int32)
    deficit_end = deficit.cumsum(0, dtype=torch.int32)
    # Pair ordered surplus and deficit intervals, equivalent to the donor's
    # nested ascending rank traversal after retaining each diagonal quota.
    overlap = (torch.minimum(surplus_end[:, None], deficit_end)
               - torch.maximum((surplus_end - surplus)[:, None], deficit_end - deficit))
    routes = overlap.clamp(min=0) + torch.diag(kept)
    order = torch.where(ranks == 0, ranks[:, None],
                        ranks - (ranks <= ranks[:, None]).to(torch.int32))
    lengths = routes.gather(1, order.long())
    route_ends = lengths.cumsum(1, dtype=torch.int32)
    cell_end = winners.cumsum(0, dtype=torch.int32)
    cell_start = cell_end - winners
    overlaps = (torch.minimum(cell_end[:, :, None], route_ends)
                - torch.maximum(cell_start[:, :, None], route_ends - lengths)).clamp(min=0)
    slot = torch.where(ranks == ranks[:, None], 0,
                       ranks + (ranks < ranks[:, None]).to(torch.int32))
    by_target = overlaps.gather(2, slot.long().expand(winners.shape[0], -1, -1))
    cell_counts = by_target.sum(1, dtype=torch.int32)
    cell_bases = cell_counts.cumsum(0, dtype=torch.int32) - cell_counts
    return order, route_ends, cell_start, cell_bases, surplus.sum(dtype=torch.int32)


def _ordinal_by_group(group, valid, ranks):
    applies = (group == ranks[:, None]) & valid
    counts = applies.sum(1, dtype=torch.int32)
    prefix = applies.cumsum(1, dtype=torch.int32) - 1
    ordinal = torch.where(applies, prefix, 0).sum(0, dtype=torch.int32)
    return ordinal, counts


def _place_selected(meta, selected, less_count, winners, quotas, rank):
    world = quotas.shape[0]
    ranks = torch.arange(world, device=meta.device, dtype=torch.int32)
    lane = torch.arange(meta.shape[0], device=meta.device, dtype=torch.int32)
    less = lane < less_count
    birth = torch.where(selected, meta[:, 2] >> 16, 0)
    ordinal, _ = _ordinal_by_group(birth, selected, ranks)
    order, route_ends, cell_start, cell_bases, moved = _placement(winners, quotas)
    # The local prefix already includes the less phase. Use the prefix of
    # earlier less/equal owners, subtracting the overlap in the equal phase.
    prior = torch.where(less, cell_start[rank][birth.long()],
                        cell_start[world + rank][birth.long()] - winners[rank][birth.long()])
    spans = route_ends.index_select(0, birth.long())
    route_slot = ((ordinal + prior)[:, None] >= spans).sum(1).clamp(max=world - 1)
    targets = order[birth.long(), route_slot]
    target_ordinal, _ = _ordinal_by_group(targets, selected, ranks)
    local_less = ((targets == ranks[:, None]) & selected & less).sum(1, dtype=torch.int32)
    target_prior = torch.where(less, cell_bases[rank][targets.long()],
                              cell_bases[world + rank][targets.long()] - local_less[targets.long()])
    requests = torch.cat((meta, targets[:, None], (target_ordinal + target_prior)[:, None]), dim=1)
    return requests, birth, moved


def _wire_bytes(states):
    # Tensor collectives use int32. Four byte lanes form one wire word.
    width = states.shape[1]
    states = F.pad(states, (0, (-width) % 4)).to(torch.int32).reshape(states.shape[0], -1, 4)
    shifts = torch.arange(4, device=states.device, dtype=torch.int32) * 8
    return ((states & 255) << shifts).sum(2, dtype=torch.int32)


def _unwire_bytes(words, width, dtype):
    shifts = torch.arange(4, device=words.device, dtype=torch.int32) * 8
    return (((words[:, :, None] >> shifts) & 255).flatten(1)[:, :width]).to(dtype)


def _received_prefix(rows, counts):
    lane = torch.arange(rows.shape[0], device=rows.device, dtype=torch.int32)
    ends = counts.cumsum(0, dtype=torch.int32)
    return lane < ends[-1], (lane[:, None] >= ends).sum(1, dtype=torch.int32)


def _children(requests, valid, owners, parents, parent_count, moves, quotas, rank):
    parent, high, route, target, slot = requests.unbind(1)
    move = route & 255
    good_parent = (parent >= 0) & (parent < parent_count) & (high == 0)
    good_move = move < moves.shape[0]
    good_target = (target >= 0) & (target < quotas.shape[0])
    safe_target = target.clamp(min=0, max=quotas.shape[0] - 1).long()
    good_slot = (slot >= 0) & (slot < quotas[safe_target])
    good_route = (route >> 16 == rank) & (((route >> 8) & 255) == owners)
    valid_request = good_parent & good_move & good_target & good_slot & good_route
    use = valid & valid_request
    p = torch.where(use, parent, 0).long()
    m = torch.where(use, move, 0).long()
    child = parents.index_select(0, p).gather(1, moves.index_select(0, m).long())
    child = F.pad(child, (0, parents.shape[1] - moves.shape[1]))
    return child, use, (valid & ~valid_request).any()


def _write(frontier, parents, routes, coverage, slots, states, parent_low, route, valid):
    sink = frontier.shape[0] - 1
    indices = torch.where(valid, slots, sink).long()
    # This generation starts zero. Real slots receive one row and padding
    # sends zero to the sink; coverage detects any illegal repeated slot.
    frontier.index_add_(0, indices, torch.where(valid[:, None], states, 0))
    parents.index_add_(0, indices, torch.where(valid, parent_low, 0))
    routes.index_add_(0, indices, torch.where(valid, route, 0))
    coverage.index_add_(0, indices, valid.to(torch.int32))


def _compact(records, less, equal, local_count, less_count, equal_prefix, winners,
             quotas, rank, error, padded):
    less_prefix = less.cumsum(0, dtype=torch.int32)
    ordinal = torch.where(less, less_prefix - 1, equal_prefix + less_count - 1)
    selected = (less | equal) & ~error
    destination = torch.where(selected, ordinal, padded).long()
    local_ids = torch.arange(records.shape[0], device=records.device, dtype=torch.int32)
    index = records.new_zeros(padded + 1)
    index.scatter_add_(0, destination, torch.where(selected, local_ids, 0))
    chosen = records.index_select(0, index[:-1].long())
    active = (torch.arange(padded, device=records.device, dtype=torch.int32) < local_count) & ~error
    metadata = torch.stack((chosen[:, 4], chosen[:, 5], chosen[:, 7]), dim=1)
    requests, birth, moved = _place_selected(metadata, active, less_count, winners, quotas, rank)
    return requests, birth, active, moved


def _request_pack(stripe, birth, live, rank, world):
    return pack_by_destination(stripe, live & (birth != rank), birth,
                               world_size=world, send_pitch=stripe.shape[0])


def _materialize(stripe, own, incoming, counts, parents, parent_count, moves, quotas, rank,
                 frontier, history_parent, history_route, coverage, *, deliver_remote):
    receive_live, owners = _received_prefix(incoming, counts)
    work = torch.cat((stripe, incoming))
    live = torch.cat((own, receive_live))
    owners = torch.cat((torch.full_like(own, rank, dtype=torch.int32), owners))
    states, live, invalid = _children(work, live, owners, parents, parent_count, moves, quotas, rank)
    states = _wire_bytes(states)
    parent, _, route, target, slot = work.unbind(1)
    local = live & (target == rank)
    _write(frontier, history_parent, history_route, coverage, slot, states, parent, route, local)
    remote = live & ~local
    if not deliver_remote:
        return None, invalid | remote.any()
    response = torch.cat((slot[:, None], parent[:, None], route[:, None], states), 1)
    return (response, target, remote), invalid


def _response_pack(response, targets, live, world):
    return pack_by_destination(response, live, targets,
                               world_size=world, send_pitch=response.shape[0])


def _response_write(delivered, source_counts, quota, frontier, history_parent,
                    history_route, coverage):
    live, births = _received_prefix(delivered, source_counts)
    slot, parent, route = delivered[:, :3].unbind(1)
    good = (slot >= 0) & (slot < quota) & (parent >= 0) & (births == route >> 16)
    _write(frontier, history_parent, history_route, coverage, slot, delivered[:, 3:],
           parent, route, live & good)
    return (live & ~good).any()


@lru_cache(maxsize=5)
def _compile_local(fn):
    # Leave rank-local specialization outside collective graphs. Reuse each
    # static chunk executable over the entire layer and across depths.
    return torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)


def finalize_depth(rows, live, beam_width, parents, parent_count, moves, collectives, *,
                   chunk_size=4096, score_bins, prior_error=None):
    """Select exact top-K, then materialize rank-owned frontier and history.

    Each rank supplies its drained A/B union as `[shard, width, 8]` int32
    words, each shard ordered by unsigned Hash128. The final selection
    order is score phase, owner rank, shard and Hash128. The most any one
    owner can select is K, which only bounds its private metadata index.
    Exchange capacity is bounded independently by the materialization chunk.
    The method returns private outputs. All ranks see an error together,
    with empty output and no history to publish on any error.
    """
    rank, world = collectives.rank, collectives.world_size
    if (rows.ndim != 3 or rows.shape[2] != 8 or rows.dtype != torch.int32
            or live.shape != rows.shape[:2] or live.dtype != torch.bool
            or not rows.shape[0] * rows.shape[1]
            or not 0 < beam_width < 1 << 31 or not 0 < score_bins < 1 << 31
            or world * rows.shape[0] * rows.shape[1] >= 1 << 31
            or not 0 < chunk_size < (1 << 31) // world
            or not 1 <= world <= 256 or not 0 <= rank < world
            or parents.ndim != 2 or not parents.shape[0] or not parents.shape[1]
            or parents.dtype not in (torch.int8, torch.uint8)
            or moves.ndim != 2 or not 0 < moves.shape[1] <= parents.shape[1]
            or moves.dtype not in (torch.int32, torch.int64)
            or not 1 <= moves.shape[0] <= 256):
        raise ValueError("invalid TorchTPU finalization geometry")
    dev = rows.device
    compile_local = _compile_local if dev.type == "tpu" else lambda fn: fn
    compact = compile_local(_compact)
    materialize = compile_local(_materialize)
    request_pack = compile_local(_request_pack)
    response_pack = compile_local(_response_pack)
    response_write = compile_local(_response_write)
    records = rows.flatten(0, 1)
    valid = live.flatten()
    scores, routes = records[:, 6], records[:, 7]
    birth = routes >> 16
    good = ((scores >= 0) & (scores < score_bins) & (birth >= 0) & (birth < world)
            & (((routes >> 8) & 255) == rank) & ((routes & 255) < moves.shape[0]))
    error = (valid & ~good).any()
    if prior_error is not None:
        error = error | prior_error.reshape(()).bool()
    error = error | (parent_count < 0) | (parent_count > parents.shape[0])
    error = collectives.all_reduce_max(error.to(torch.int32)) != 0
    valid = valid & good & ~error

    histogram = torch.zeros(score_bins, device=dev, dtype=torch.int32)
    histogram.scatter_add_(0, torch.where(valid, scores, 0).long(), valid.to(torch.int32))
    global_histogram = collectives.all_reduce_sum(histogram)
    cumulative = global_histogram.cumsum(0, dtype=torch.int32)
    keep = cumulative[-1].clamp(max=beam_width)
    bins = torch.arange(score_bins, device=dev, dtype=torch.int32)
    key = torch.where(cumulative >= beam_width, bins, score_bins).amin()
    cutoff = torch.where(key < score_bins, key.long(), 0xffffffff)

    less = valid & (scores < key)
    equal = valid & (scores == key)
    less_local = less.sum(dtype=torch.int32)
    phase_counts = collectives.all_gather(torch.stack((less_local, equal.sum(dtype=torch.int32))))
    equal_before = phase_counts[:rank, 1].sum(dtype=torch.int32)
    equal_room = (keep - phase_counts[:, 0].sum(dtype=torch.int32) - equal_before).clamp(min=0)
    equal_prefix = equal.cumsum(0, dtype=torch.int32)
    equal = equal & (equal_prefix <= equal_room)
    local_count = less_local + equal.sum(dtype=torch.int32)
    ranks = torch.arange(world, device=dev, dtype=torch.int32)
    matches = birth == ranks[:, None]
    local_winners = torch.stack(((matches & less).sum(1, dtype=torch.int32),
                                 (matches & equal).sum(1, dtype=torch.int32)))
    winners = collectives.all_gather(local_winners).transpose(0, 1).reshape(2 * world, world)
    error = error | (winners.sum(dtype=torch.int32) != keep)
    remainder = keep % world
    small = (torch.arange(world + 1, device=dev, dtype=torch.int32) * remainder + world - 1) // world
    quotas = keep // world + small[1:] - small[:-1]

    bound = min(beam_width, records.shape[0])
    chunk = min(chunk_size, bound)
    padded = ((bound + chunk - 1) // chunk) * chunk
    # Compact once, preserving less and equal order independently. There is
    # no full-state workspace at selection owners and no global-K peer pad.
    requests, selected_birth, active, moved = compact(
        records, less, equal, local_count, less_local, equal_prefix, winners, quotas, rank, error, padded)
    # Agree once on which stripes have any full-state balance traffic. The
    # active stripe bound and response mask share one host schedule read.
    owner_counts = winners.reshape(2, world, world).sum((0, 2), dtype=torch.int32)
    max_selected = torch.where(error, 0, owner_counts.amax())
    if world > 1:
        remote = active & (requests[:, 3] != selected_birth)
        has_response = collectives.all_reduce_max(remote.reshape(-1, chunk).any(1).to(torch.int32))
        max_selected, *response_epochs = torch.cat((max_selected[None], has_response)).cpu().tolist()
    else:
        max_selected = int(max_selected.item())
        response_epochs = ()

    # One private next generation plus a padding sink. Occupancy verifies
    # exact response coverage before either the frontier or history escapes.
    width = parents.shape[1]
    physical = (beam_width + world - 1) // world + 1
    frontier = rows.new_zeros((physical, (width + 3) // 4))
    history_parent = rows.new_zeros(physical)
    history_route = rows.new_zeros(physical)
    coverage = rows.new_zeros(physical)
    for epoch, start in enumerate(range(0, max_selected, chunk)):
        # Dynamo specializes view storage offsets. These are only the bounded
        # request stripes, so normalize their layout before local JIT calls.
        stripe = requests[start : start + chunk].clone()
        born = selected_birth[start : start + chunk].clone()
        emit = active[start : start + chunk].clone()
        own = emit & (born == rank)
        received = stripe[:0]
        counts = rows.new_zeros(world)
        if world > 1:
            packed, amounts = request_pack(stripe, born, emit, rank, world)
            received, counts, request_error = collectives.exchange(
                packed, amounts, receive_capacity=(world - 1) * chunk)
            error = error | request_error
        deliver_remote = world > 1 and bool(response_epochs[epoch])
        response, request_invalid = materialize(
            stripe, own, received, counts, parents, parent_count, moves, quotas, rank,
            frontier, history_parent, history_route, coverage, deliver_remote=deliver_remote)
        error = error | request_invalid
        if deliver_remote:
            response_rows, targets, remote = response
            packed, amounts = response_pack(response_rows, targets, remote, world)
            # At most world*chunk requests exist in this epoch globally.
            delivered, source_counts, response_error = collectives.exchange(
                packed, amounts, receive_capacity=world * chunk)
            invalid = response_write(delivered, source_counts, quotas[rank], frontier,
                                     history_parent, history_route, coverage)
            error = error | response_error | invalid

    expected = torch.arange(physical - 1, device=dev, dtype=torch.int32) < quotas[rank]
    error = error | (coverage[:-1] != expected.to(torch.int32)).any()
    error = collectives.all_reduce_max(error.to(torch.int32)) != 0
    frontier = _unwire_bytes(frontier[:-1], width, parents.dtype)
    return TorchFinal(torch.where(error, 0, frontier),
                      torch.where(error, 0, quotas[rank]),
                      torch.where(error, 0, history_parent[:-1].long()),
                      torch.where(error, 0, history_route[:-1]),
                      torch.where(error, 0xffffffff, cutoff),
                      torch.where(error, 0, moved), error)
