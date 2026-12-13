"""ATen scoring keys, candidate identities and Hash128 routing for TorchTPU."""

from typing import NamedTuple

import torch
from torch.nn import functional as F


class CandidateRing(NamedTuple):
    rows: torch.Tensor
    live: torch.Tensor
    found: torch.Tensor
    error: torch.Tensor


class SparseHash(NamedTuple):
    source: torch.Tensor
    deltas: torch.Tensor
    old_goal: torch.Tensor
    new_goal: torch.Tensor
    active: torch.Tensor


def prepare_sparse_hash(moves, goal, zobrist):
    """Prepare immutable per-action corrections for the byte-domain table."""
    moves_host = moves.cpu().long()
    positions = torch.arange(goal.numel())
    if not torch.equal(moves_host.sort(dim=1).values, positions.expand_as(moves_host)):
        raise ValueError('sparse S2 requires permutations of the full logical state')
    destination = moves_host.argsort(dim=1)
    changed = destination != positions
    support = max(1, int(changed.sum(dim=1).amax()))
    source = (~changed).to(torch.int32).argsort(dim=1, stable=True)[:, :support]
    active = changed.gather(1, source).to(moves.device)
    dest = destination.gather(1, source).to(moves.device)
    source = source.to(moves.device)
    deltas = torch.where(active[..., None, None], zobrist[dest] ^ zobrist[source], 0)
    return SparseHash(source, deltas, goal[source], goal[dest], active)


def score_keys(scores, *, scale: int, max_q: float):
    """Apply the donor's float32 clamp, scale and nearest-even conversion."""
    scores = scores.float()
    return torch.round(torch.clamp(scores, 0, max_q) * scale).to(torch.int32)


def _xor_positions(words):
    extent = words.shape[-2]
    padded = 1 << (extent - 1).bit_length()
    if padded != extent:
        words = F.pad(words, (0, 0, 0, padded - extent))
    while padded > 1:
        padded //= 2
        words = words[..., :padded, :] ^ words[..., padded:, :]
    return words.squeeze(-2)


def _position_words(table, values):
    classes = table.shape[-2]
    positions = torch.arange(table.numel() // (classes * 4), device=values.device)
    address = values.long() + positions.reshape(table.shape[:-2]) * classes
    return table.reshape(-1, 4)[address]


def _sparse_hash_goal(parents, goal, zobrist, plan):
    base = _xor_positions(_position_words(zobrist, parents))
    missed = (parents != goal).sum(dim=-1, dtype=torch.int32)
    changed = parents[:, plan.source]
    corrections = _xor_positions(_position_words(plan.deltas, changed))
    old_matches = (changed == plan.old_goal) & plan.active
    new_matches = (changed == plan.new_goal) & plan.active
    missed = (missed[:, None] + old_matches.sum(-1, dtype=torch.int32)
              - new_matches.sum(-1, dtype=torch.int32))
    return base[:, None, :] ^ corrections, missed == 0


def candidate_ring(parents, count, parent_base, rank, moves, goal, zobrist, values,
                   *, bins: int, score_scale: int, score_max_q: float, fixed_keys: bool,
                   sparse: SparseHash | None = None):
    """S2 on one source ring. Keep only hashes, flags and 32-byte records.

    ``zobrist`` is [position, 256, 4], in lo-low, lo-high, hi-low,
    hi-high order. ``moves`` is [move, position] over logical state bytes.
    Device scalar controls keep the graph identical on every physical rank.
    """
    capacity = parents.shape[0]
    move_count, width = moves.shape
    device = parents.device
    parent = torch.arange(capacity, device=device, dtype=torch.int64)
    move = torch.arange(move_count, device=device, dtype=torch.int32)
    count_ok = (count >= 0) & (count <= capacity)
    parent_live = (parent < count) & count_ok
    live = parent_live[:, None].expand(-1, move_count)
    keys = values if fixed_keys else score_keys(values, scale=score_scale, max_q=score_max_q)
    good = (keys >= 0) & (keys < bins)
    if not fixed_keys:
        good = good & torch.isfinite(values)
    error = ~count_ok | torch.any(live & ~good)
    live = live & ~error

    if sparse is None:
        child = parents[:, moves]
        hash_words = _xor_positions(_position_words(zobrist, child))
        found = (child == goal).all(dim=-1)
    else:
        hash_words, found = _sparse_hash_goal(parents[:, :width], goal, zobrist, sparse)
    found = found & live
    absolute = parent_base + parent
    lo = absolute[:, None].expand(-1, move_count).to(torch.int32)
    hi = (absolute[:, None] >> 32).expand(-1, move_count).to(torch.int32)
    route = ((rank << 16) | move[None, :]).expand(capacity, -1)
    tail = torch.stack((lo, hi, keys, route), dim=-1)
    rows = torch.cat((hash_words, tail), dim=-1)
    return CandidateRing(rows.reshape(-1, 8), live.flatten(), found.flatten(), error)


def unsigned_key(value):
    """Sort signed storage as the underlying unsigned 32-bit word."""
    return value ^ -0x80000000


def _signed_word(value):
    return (value + 0x80000000) % 0x100000000 - 0x80000000


def _right(value, shift):
    return (value >> shift) & ((1 << (32 - shift)) - 1)


def _shift_pair(words, shift):
    lo, hi = words
    return _right(lo, shift) | (hi << (32 - shift)), _right(hi, shift)


def _mul_pair(words, constant):
    lo, hi = words
    const_lo, const_hi = _signed_word(constant), _signed_word(constant >> 32)
    x0, x1 = lo & 65535, _right(lo, 16)
    y0, y1 = const_lo & 65535, _right(const_lo, 16)
    p0 = x0 * y0
    t = x1 * y0 + _right(p0, 16)
    t2 = x0 * y1 + (t & 65535)
    low = (t2 << 16) | (p0 & 65535)
    high = x1 * y1 + _right(t, 16) + _right(t2, 16) + lo * const_hi + hi * const_lo
    return low, high


def _xor_pair(words, other):
    return words[0] ^ other[0], words[1] ^ other[1]


def _mix(words):
    words = _mul_pair(_xor_pair(words, _shift_pair(words, 30)), 0xBF58476D1CE4E5B9)
    words = _mul_pair(_xor_pair(words, _shift_pair(words, 27)), 0x94D049BB133111EB)
    return _xor_pair(words, _shift_pair(words, 31))


def _distribution(rows, salt):
    low, high = (rows[..., 0], rows[..., 1]), (rows[..., 2], rows[..., 3])
    constant = 0x9E3779B97F4A7C15
    added = high[0] + _signed_word(constant)
    carry = (unsigned_key(added) < unsigned_key(high[0])).to(torch.int32)
    mixed = _mix((added, high[1] + _signed_word(constant >> 32) + carry))
    salt_pair = _signed_word(salt), _signed_word(salt >> 32)
    return _mix(_xor_pair(_xor_pair(_xor_pair(low, high[::-1]), salt_pair), mixed))[0]


def owner_for(rows, world_size):
    # The initial single-host backend covers 1, 2 and 4 TPU chips.
    return _distribution(rows, 0x243F6A8885A308D3) & (world_size - 1)


def shard_for(rows, shard_count):
    return _distribution(rows, 0x13198A2E03707344) & (shard_count - 1)


def unique_rows(rows, live, *, source_ring=False):
    """First winner per unsigned Hash128; keep holes marked until compaction.

    S3 input is parent/move ordered, so stable equal-score ties retain the
    original candidate ordinal. S4 and the exact A/B union order equal-score
    ties by unsigned parent64 and packed route.
    """
    order = torch.arange(rows.shape[-2], device=rows.device).expand(live.shape)
    tie = () if source_ring else (7, 4, 5)
    # Make validity the most significant key, physical high hash word next.
    for word in (*tie, 6, 0, 1, 2, 3):
        values = torch.gather(rows[..., word], -1, order)
        index = torch.argsort(unsigned_key(values), dim=-1, stable=True)
        order = torch.gather(order, -1, index)
    index = torch.argsort(~torch.gather(live, -1, order), dim=-1, stable=True)
    order = torch.gather(order, -1, index)
    ordered = torch.gather(rows, -2, order[..., None].expand(*order.shape, 8))
    live = torch.gather(live, -1, order)
    repeats = (ordered[..., 1:, :4] == ordered[..., :-1, :4]).all(dim=-1)
    return ordered, live & ~F.pad(repeats, (1, 0), value=False)
