"""Paired resident banks and transactional Stream3/Stream4 tensor operations."""

from typing import NamedTuple

import torch

from .torch_candidates import shard_for, unique_rows


class Resident(NamedTuple):
    # The final row is a sink for masked append lanes.
    words: torch.Tensor
    used: torch.Tensor
    clean: torch.Tensor
    writing: torch.Tensor
    committed_histograms: torch.Tensor


def empty_resident(shards, capacity, bins, device):
    words = torch.zeros((2 * shards * capacity + 1, 8), dtype=torch.int32, device=device)
    counts = torch.zeros((2, shards), dtype=torch.int32, device=device)
    committed = torch.zeros((2, shards, bins), dtype=torch.int32, device=device)
    return Resident(words, counts, counts.clone(), counts[0].clone(), committed)


def reserve(used, writing, *, capacity, required):
    """Choose one bank per owner shard for the complete local+receive bound."""
    fits = (used >= 0) & (used <= capacity - required)
    a, b = fits.unbind()
    selected = torch.where(torch.where(writing == 0, a, b), writing, b.to(torch.int32))
    return selected, torch.all(a | b)


def _live_prefix(count, width):
    return torch.arange(width, dtype=torch.int32, device=count.device) < count[..., None]


class _AppendGroup(NamedTuple):
    words: torch.Tensor
    live: torch.Tensor
    slots: torch.Tensor
    used: torch.Tensor
    writing: torch.Tensor
    error: torch.Tensor


def _plan_group(words, live, used, writing, *, capacity, blocked=None):
    shard_count = writing.shape[0]
    shards = shard_for(words, shard_count)
    sort_key = torch.where(live, shards, shard_count)
    order = torch.argsort(sort_key, stable=True)
    ordered_shards = shards[order].long()
    ordered_live = live[order]
    added = torch.zeros_like(writing).scatter_add(0, shards.long(), live.to(torch.int32))
    unavailable = None
    if blocked is not None:
        fits_a, fits_b = ((used <= capacity - added) & ~blocked).unbind()
        has_rows = added != 0
        current_fits = torch.where(writing == 0, fits_a, fits_b)
        switch = has_rows & ~current_fits & (fits_a | fits_b)
        writing = torch.where(switch, writing ^ 1, writing)
        unavailable = (has_rows & ~(fits_a | fits_b)).any()
    begin = added.cumsum(0, dtype=torch.int32) - added
    bank = writing[ordered_shards].long()
    offsets = (torch.arange(words.shape[0], dtype=torch.int32, device=words.device)
               - begin[ordered_shards] + used[bank, ordered_shards])
    target = (bank * shard_count + ordered_shards) * capacity + offsets
    next_used = used + torch.stack((added * (writing == 0), added * (writing == 1)))
    error = (next_used > capacity).any()
    if unavailable is not None:
        error = error | unavailable
    return _AppendGroup(words[order], ordered_live, target, next_used, writing, error)


def plan_append(local, local_live, incoming, incoming_live, used, writing, *, capacity):
    """Plan one stable append to the already reserved banks."""
    group = _plan_group(torch.cat((local, incoming)), torch.cat((local_live, incoming_live)),
                        used, writing, capacity=capacity)
    return group.words, group.live, group.slots, group.used, group.error


def append(resident_words, records, live, slots, accepted):
    """Install admitted records. All masked lanes add zero to the dead row."""
    live = live & accepted
    indices = torch.where(live, slots, resident_words.shape[0] - 1)
    delta = torch.where(live[:, None], records - resident_words[indices], 0)
    resident_words.scatter_add_(0, indices[:, None].expand(-1, 8), delta)


def ready_banks(used, clean, writing, *, capacity, dirty_trigger,
                clean_ready, receive_reserve):
    """Return donor S4 claim selectors and the resulting write sides."""
    dirty = used - clean
    dirty_ready = (dirty > 0) & ((dirty >= dirty_trigger) | (used >= clean_ready))
    ready = dirty_ready | ((dirty == 0) & (clean > 0) & (clean >= clean_ready))
    ready = ready & (used.flip(0) <= capacity - receive_reserve)
    tie_b = writing == 0
    prefer_b = ((dirty_ready[1] & ~dirty_ready[0])
                | ((dirty_ready[1] == dirty_ready[0])
                   & ((used[1] > used[0]) | ((used[1] == used[0]) & tie_b))))
    choose_b = ready[1] & (~ready[0] | prefer_b)
    selected = choose_b.to(torch.int32)
    healthy = ready.any(dim=0)
    sibling_space = torch.where(choose_b, used[0], used[1]) < capacity
    next_write = torch.where(healthy & sibling_space, selected ^ 1, writing)
    return torch.where(healthy, selected, -1), next_write


def plan_distributed_append(local, local_live, incoming, incoming_live, used, clean,
                            writing, has_source_ring, *, capacity, dirty_trigger,
                            clean_ready, receive_reserve):
    """Plan the donor's local append, S4 claim, and aggregate peer append."""
    local_group = _plan_group(local, local_live, used, writing, capacity=capacity,
                              blocked=torch.zeros_like(used, dtype=torch.bool))
    claimed, next_write = ready_banks(
        local_group.used, clean, local_group.writing, capacity=capacity,
        dirty_trigger=dirty_trigger, clean_ready=clean_ready, receive_reserve=receive_reserve)
    # An exhausted source joins the exchange without launching its local graph.
    claimed = torch.where(has_source_ring, claimed, -1)
    next_write = torch.where(has_source_ring, next_write, local_group.writing)
    if incoming.shape[0] == 0:
        return (local_group.words, local_group.live, local_group.slots, local_group.used,
                next_write, claimed, local_group.error)
    banks = torch.arange(2, dtype=torch.int32, device=used.device)[:, None]
    peer_group = _plan_group(incoming, incoming_live, local_group.used, next_write,
                             capacity=capacity, blocked=banks == claimed)
    return (torch.cat((local_group.words, peer_group.words)),
            torch.cat((local_group.live, peer_group.live)),
            torch.cat((local_group.slots, peer_group.slots)),
            peer_group.used, peer_group.writing, claimed, local_group.error | peer_group.error)


def clean_bank(words, count, cutoff, *, bins):
    """Sort and prune one bank, producing the histogram of its clean prefix."""
    valid = _live_prefix(count, words.shape[0]) & (words[:, 6] <= cutoff)
    ordered, winners = unique_rows(words, valid)
    indices = torch.argsort(~winners, stable=True)
    counts = histogram(ordered[:, 6], winners, bins=bins)
    return ordered[indices], winners.sum(dtype=torch.int32), counts


def _rows_and_masks(state, *, capacity):
    counts = state.used
    return state.words[:-1].reshape(2, counts.shape[1], capacity, 8), _live_prefix(counts, capacity)


def logical_union(state, cutoff, *, capacity):
    records, live = _rows_and_masks(state, capacity=capacity)
    records = torch.cat(records.unbind(), dim=1)
    live = torch.cat(live.unbind(), dim=1) & (records[..., 6] <= cutoff)
    return unique_rows(records, live)


def histogram(keys, live, *, bins):
    safe = torch.where(live, keys, bins)
    counts = torch.zeros(bins + 1, dtype=torch.int32, device=keys.device)
    return counts.scatter_add(0, safe.flatten().long(), live.flatten().to(torch.int32))[:-1]


def exact_histogram(state, cutoff, *, capacity, bins):
    winners, live = logical_union(state, cutoff, capacity=capacity)
    return histogram(winners[..., 6], live, bins=bins)


def periodic_prefix(state):
    """Conservative per-shard max(A/B cumulative committed populations).

    Stream4's two banks can overlap. Taking the max before the shard sum
    avoids crediting the same candidate twice in the periodic threshold.
    """
    prefixes = state.committed_histograms.cumsum(-1, dtype=torch.int32)
    return torch.maximum(prefixes[0], prefixes[1]).sum(dim=0, dtype=torch.int32)


def lower_cutoff(cumulative, prior, beam):
    values = torch.arange(cumulative.shape[0], dtype=torch.int32, device=cumulative.device)
    threshold = torch.where(cumulative >= beam, values, cumulative.shape[0] - 1).amin()
    return torch.minimum(prior, threshold)
