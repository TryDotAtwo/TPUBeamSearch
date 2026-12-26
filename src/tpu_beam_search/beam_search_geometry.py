"""Host-side sizing for the ordinary permutation search."""

from dataclasses import dataclass
from math import gcd

from .beam_cube555_frontier_codec import CUBE555_PACKED_BYTES
from .beam_final_depth import uses_split_paged_selection_geometry
from .beam_final_materialization_round import _ROW_DMA_FRONTIER_LIMIT, use_indexed_final_rows
from .beam_final_response import final_response_history_offset
from .beam_frontier_ring import validate_rings_per_consume
from .beam_history import (
    compact_final_history_allowed, compact_final_history_parent_capacity, compact_paged_history_enabled,
)
from .beam_s4_ready import clean_ready_threshold
from .beam_stream3_capacity import (
    MAX_BANK_CAPACITY, MAX_LOGICAL_SHARDS, SIGNED_HISTOGRAM_LIMIT,
    make_stream3_capacity_plan,
)

_MAX_BEAM_WIDTH = (1 << 31) - 1


def next_power_of_two(value):
    return 1 << (value - 1).bit_length()


def _resident_bytes(shards, bank):
    # Two record banks (eight planes each) and two histogram versions, each
    # with an A and a B row per shard and a trailing 128-lane count tile.
    return 2 * shards * (8 * bank + 2 * (bank + 128)) * 4


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _record_bank_limit(rank_count, shards):
    return min(MAX_BANK_CAPACITY, SIGNED_HISTOGRAM_LIMIT // (2 * rank_count * shards))


def _fixed_array_bytes(rank_count, move_count, state_width, frontier_capacity, reuse_frontier):
    """Return frontier bytes and the total excluding weights and resident banks."""
    if reuse_frontier:
        frontier_bytes = frontier_capacity * (CUBE555_PACKED_BYTES + 4) + frontier_capacity // 128 * 4
        # Target history, local birth descriptors and the sorted schedule.
        history_planes = 1 if compact_paged_history_enabled(rank_count, move_count, frontier_capacity) else 3
        return frontier_bytes, frontier_bytes + frontier_capacity * (history_planes + 3 + 2) * 4
    frontier_bytes = 2 * frontier_capacity * state_width
    history_planes = 1 if compact_final_history_allowed(rank_count, move_count, frontier_capacity) else 5
    publication_bytes = frontier_capacity * (history_planes + 2) * 4
    # DMA may stage one extra aligned parent arena. Indexed delivery stages
    # only a chunk instead. The full stored state width bounds the wire.
    kernel_width = _ceil_div(state_width, 128) * 128
    joint_history = (rank_count > 1
                     and final_response_history_offset(state_width) + 3 <= kernel_width // 4)
    indexed = use_indexed_final_rows(frontier_capacity, direct_local=True, history_from_requests=joint_history)
    materialize_source_bytes = frontier_capacity * kernel_width if state_width % 128 and not indexed else 0
    return frontier_bytes, frontier_bytes + publication_bytes + materialize_source_bytes


def _device_array_phases(*, rank_count, move_count, state_width, frontier_capacity,
                         beam_width, shards, bank, weights_bytes, reuse_frontier):
    """Source-visible arrays by phase, excluding additional compiler scratch.

    These are admission estimates, not an allocator upper bound. In particular,
    a small named total does not prove that the compiled program fits HBM.
    """
    frontier, fixed = _fixed_array_bytes(
        rank_count, move_count, state_width, frontier_capacity, reuse_frontier)
    resident = _resident_bytes(shards, bank)
    phases = [('named_arrays', fixed + weights_bytes + resident)]
    if bank > 1 << 20:
        # One shard at a time: ordinary S4 retains original words while a
        # nine-plane network ping-pongs. Unsorted exact A/B can additionally
        # concatenate both siblings before its network. Do not multiply this
        # workspace by S or extrapolate an unmatched compiled temp measurement.
        union = 2 * bank
        s4_core = 4 * max(24 * bank, 26 * bank, 17 * bank, 9 * bank + 512)
        pressure_core = 4 * max(24 * union + 8 * bank, 26 * union)
        phases.append(('resident_work', frontier + weights_bytes + resident
                       + max(s4_core, pressure_core)))
    if reuse_frontier and uses_split_paged_selection_geometry(shards, bank, beam_width):
        n = min(next_power_of_two(beam_width), next_power_of_two(2 * shards * bank))
        if n >= 1 << 31:
            raise ValueError('bounded selection capacity exceeds resident selection geometry')
        base = frontier + weights_bytes
        table = _ceil_div(2 * shards * bank // 128, 128) * 128
        plan = _ceil_div(n // 128, 128) * 128
        clean = _ceil_div(2 * shards, 128) * 128
        # Histograms are parked before freeze; raw A/B are retired afterwards.
        phases.append(('final_freeze', base + 96 * shards * bank))
        phases.append(('final_compact', base + 32 * shards * bank + 16 * n
                       + 8 * table + 24 * plan + 4 * clean + 24))
        # Frozen metadata dies BEFORE routing. Packed -> requests aliases;
        # target indices, live, destination and retained positions add 4N each.
        phases.append(('final_route', base + 32 * n))
        # Prepared payload is four words plus one grouped ordinal. Stage
        # preserves it and the accepted arena, returning history, two
        # row vectors and four page vectors. Sort/copy temporaries are extra.
        history_planes = 1 if compact_paged_history_enabled(rank_count, move_count, frontier_capacity) else 3
        phases.append(('final_stage', base + 20 * n + 4 * (history_planes + 2) * frontier_capacity
                       + 16 * (frontier_capacity // 128)))
    return tuple(phases)


def _maximum_named_beam_width(*, rank_count, move_count, state_width, minimum_parents,
                              shard_count, hbm_budget_bytes, weights_bytes, reuse_frontier):
    """Invert each layout and bank profile in aligned rank-local tiles."""
    local_and_peer_reserve = rank_count * move_count * minimum_parents
    if move_count * minimum_parents > 16384:
        raise ValueError('no aligned parent ring fits the candidate capacity')
    shards = range(1, MAX_LOGICAL_SHARDS + 1) if shard_count is None else (shard_count,)
    largest_tiles = _ceil_div(_MAX_BEAM_WIDTH, rank_count * 128)
    boundaries = {0, largest_tiles}
    # Either publication layout can switch history ABI at the parent limit.
    limits = [compact_final_history_parent_capacity(rank_count)]
    if not reuse_frontier:
        limits.append(_ROW_DMA_FRONTIER_LIMIT)
    for capacity in limits:
        if 0 < capacity // 128 < largest_tiles:
            boundaries.add(capacity // 128)
    bounds = sorted(boundaries)
    best_tiles = 0
    for lower, upper in zip(bounds, bounds[1:]):
        first_tile = lower + 1
        _, fixed_bytes = _fixed_array_bytes(rank_count, move_count, state_width, 128 * first_tile, reuse_frontier)
        fixed_tile_bytes = fixed_bytes // first_tile
        for count in shards:
            bank_limit = _record_bank_limit(rank_count, count)
            for exponent in range(7, bank_limit.bit_length()):
                bank = 1 << exponent
                resident_tiles = (bank - local_and_peer_reserve) * count // 128
                available_bytes = hbm_budget_bytes - weights_bytes - _resident_bytes(count, bank)
                capacity_tiles = min(upper, resident_tiles, available_bytes // fixed_tile_bytes)
                if reuse_frontier and 2 * count * bank > 1 << 30:
                    # The bounded compact output is signed32-addressed. A
                    # power-of-two carrier may not round up to 2**31 slots.
                    capacity_tiles = min(capacity_tiles, (1 << 30) // (rank_count * 128))
                # Only this fixed bank/layout interval is monotone. Global
                # bisection would miss the indexed-delivery discontinuity.
                left, right = first_tile, capacity_tiles
                while left <= right:
                    middle = (left + right) // 2
                    phases = _device_array_phases(
                        rank_count=rank_count, move_count=move_count, state_width=state_width,
                        frontier_capacity=128 * middle,
                        beam_width=min(_MAX_BEAM_WIDTH, rank_count * 128 * middle),
                        shards=count, bank=bank, weights_bytes=weights_bytes,
                        reuse_frontier=reuse_frontier)
                    if max(size for _, size in phases) <= hbm_budget_bytes:
                        left = middle + 1
                    else:
                        right = middle - 1
                capacity_tiles = right
                if capacity_tiles >= first_tile:
                    best_tiles = max(best_tiles, capacity_tiles)
    if best_tiles == 0:
        raise ValueError('no beam fits the named device arrays within hbm_budget_bytes')
    return min(_MAX_BEAM_WIDTH, best_tiles * rank_count * 128)


def _large_geometry_cost(*, ranks, beam, frontier, moves, shards, bank, parents, resident):
    """Rank feasible shapes by estimated per-depth lane work on one chip."""
    rings = _ceil_div(frontier, parents)
    live_per_ring = parents * moves
    pitch = next_power_of_two(live_per_ring)
    # Each S3 ring exchanges a count tile with every peer. The S3 directory
    # uses one entry per owner/shard and S4 groups up to four ready shards.
    peer_tiles = ranks - 1
    directory_tiles = _ceil_div(ranks * shards, 128)
    ready_groups = _ceil_div(shards, 4)
    ring_work = rings * (pitch + 128 * (peer_tiles + directory_tiles + ready_groups))
    # The ordinary S4 dirty trigger is at least the 1024-aligned logical
    # shard size, but a nearly full bank can become ready sooner. Estimate
    # using a balanced A/B split and an unpruned wave of candidates.
    dirty_trigger = max(_ceil_div(resident, 1024) * 1024,
                        1 << (max(resident, live_per_ring).bit_length() - 2))
    ready = clean_ready_threshold(capacity=bank, logical_shards=shards,
                                  stream3_batch=live_per_ring)
    dirty = max(1, min(dirty_trigger, ready - resident // 2))
    jobs = shards * _ceil_div(_ceil_div(frontier * moves, shards), dirty)
    merge_width = next_power_of_two(min(bank, resident + dirty))
    merge_tiles = _ceil_div(merge_width, 128)
    s4_work = jobs * (merge_width + merge_tiles * merge_tiles.bit_length())
    final_scan = 2 * shards * bank
    delivery = next_power_of_two(min(beam, final_scan))
    # Non-power-of-two routing hashes use serial remainder, and large
    # directories fall back to repartitioning the received owner segments.
    slow_route = int(bool(shards & (shards - 1))) + int(ranks * shards > 512)
    # These lane counts are a heuristic, not measured per-depth seconds.
    return (slow_route, ring_work + s4_work + final_scan + delivery,
            _resident_bytes(shards, bank), rings)


def _paged_eight_rank_cost(work, *, shards, bank, parents):
    """Prefer the v5e-8 bulk layouts before comparing estimated lane work.

    The packed runs in TPU_PORT_LEDGER used 256 parents with 512K siblings
    and then 1M siblings on 64 shards. A 2M sibling on 32 shards extended
    capacity; 4M failed at consumer load. The estimator counts lanes but
    cannot price that program/scratch jump. Do not extrapolate across it
    just because fewer shards reduce the directory work.
    """
    slow_route, *lane_cost = work
    beyond_measured_banks = max(0, bank - (1 << 21))
    # S32/B512K and S64/B1M are established families. Allow S32/B1M
    # between them, but avoid assigning the same total A/B storage to
    # fewer, much wider sibling sorts. Keep the 2M tier available when a
    # full P256 ring no longer fits. The ordinary reserve still decides fit.
    ordinary_bank = (1 << 20) if shards >= 32 else (1 << 19)
    return (beyond_measured_banks, slow_route, abs(parents - 256),
            bank > ordinary_bank, *lane_cost)


@dataclass(frozen=True)
class PermutationSearchGeometry:
    rank_count: int
    beam_width: int
    frontier_capacity: int
    shard_count: int
    parents_per_slot: int
    rings_per_consume: int
    final_chunk_width: int
    candidate_capacity: int
    max_live_candidates: int
    bank_capacity: int
    resident_reserve: int
    receive_capacity: int
    known_device_bytes_per_rank: int
    device_memory_budget_bytes: int | None
    frontier_storage_bytes_per_row: int = 160
    frontier_arena_count: int = 2
    estimated_device_peak_bytes_per_rank: int = 0
    device_memory_phases: tuple[tuple[str, int], ...] = ()


def plan_permutation_search_geometry(
        *, rank_count, beam_width, move_count, state_width, parents_per_slot=None,
        shard_count=None, rings_per_consume=None, final_chunk_width=None,
        hbm_budget_bytes=None, weights_bytes=0, reuse_frontier=False):
    """Plan balanced storage, with the full local and peer envelope per slot.

    The reserve sizes storage for a balanced beam. The runtime still checks
    actual owner/shard skew and runs request 2 before admitting an overflow.
    ``beam_width='max'`` requires an explicit ``hbm_budget_bytes`` and returns
    the largest width under the named-array and source-phase estimates.
    Additional XLA scratch, allocation peaks and full-depth execution remain
    outside this estimate; fitting it is not physical capacity verification.
    """
    maximum_requested = type(beam_width) is str and beam_width == 'max'
    if rings_per_consume is not None:
        validate_rings_per_consume(rings_per_consume)
    for name, value, maximum in (
            ('rank_count', rank_count, 128), ('beam_width', beam_width, _MAX_BEAM_WIDTH),
            ('move_count', move_count, 256), ('state_width', state_width, 272)):
        if name == 'beam_width' and maximum_requested:
            continue
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f'{name} must be in [1, {maximum}]')
    if hbm_budget_bytes is not None and (type(hbm_budget_bytes) is not int or hbm_budget_bytes <= 0):
        raise ValueError('hbm_budget_bytes must be a positive integer')
    if maximum_requested and hbm_budget_bytes is None:
        raise ValueError("beam_width='max' requires hbm_budget_bytes")
    if type(weights_bytes) is not int or weights_bytes < 0:
        raise ValueError('weights_bytes must be a nonnegative integer')
    if type(reuse_frontier) is not bool or (reuse_frontier and (state_width != 160 or move_count != 30)):
        raise ValueError('frontier reuse requires the 160-byte Cube555 permutation ABI')

    alignment = 128 // gcd(128, move_count)
    if parents_per_slot is not None and (type(parents_per_slot) is not int
            or parents_per_slot < alignment or parents_per_slot % alignment
            or parents_per_slot * move_count > 16384):
        raise ValueError('parents_per_slot * move_count must be a multiple of 128 in [128, 16384]')
    if shard_count is not None and (type(shard_count) is not int or not 1 <= shard_count <= MAX_LOGICAL_SHARDS):
        raise ValueError(f'shard_count must be in [1, {MAX_LOGICAL_SHARDS}]')
    minimum_parents = parents_per_slot if parents_per_slot is not None else alignment
    if maximum_requested:
        beam_width = _maximum_named_beam_width(
            rank_count=rank_count, move_count=move_count, state_width=state_width,
            minimum_parents=minimum_parents, shard_count=shard_count,
            hbm_budget_bytes=hbm_budget_bytes, weights_bytes=weights_bytes, reuse_frontier=reuse_frontier)

    local_beam = _ceil_div(beam_width, rank_count)
    frontier_capacity = _ceil_div(local_beam, 128) * 128
    arena_count = 1 if reuse_frontier else 2
    storage_width = CUBE555_PACKED_BYTES if reuse_frontier else state_width
    frontier_bytes, fixed_array_bytes = _fixed_array_bytes(
        rank_count, move_count, state_width, frontier_capacity, reuse_frontier)
    fixed_bytes = fixed_array_bytes + weights_bytes
    if hbm_budget_bytes is not None and frontier_bytes + weights_bytes > hbm_budget_bytes:
        layout = 'the packed frontier' if reuse_frontier else 'the two padded frontiers'
        raise ValueError(
            f'beam {beam_width} needs at least {frontier_bytes + weights_bytes:,} bytes per '
            f'rank for {layout} and weights, budget {hbm_budget_bytes:,}')

    if shard_count is None:
        initial_shards = min(64, (frontier_capacity + 4095) // 4096)
        shard_options = (initial_shards, *range(initial_shards - 1, 0, -1),
                         *range(initial_shards + 1, MAX_LOGICAL_SHARDS + 1))
    else:
        shard_options = (shard_count,)

    # Only rank alternative shards for the large, single-arena Cube555
    # profile. The planner is arithmetic-only; this is a v5e-derived prior,
    # not a claim that the caller's device or executable has been measured.
    paged_bulk = (reuse_frontier and rank_count == 8 and shard_count is None
                  and shard_options[0] == 64 and rings_per_consume in (None, 16)
                  and final_chunk_width in (None, 4096))

    large = local_beam >= 4096
    wave_per_parent = rank_count * move_count
    target_parents = 448 if large else (min(local_beam, 128) + alignment - 1) // alignment * alignment
    target_parents = min(target_parents, 16384 // move_count)
    preferred_parents = min(128, target_parents) // alignment * alignment
    if parents_per_slot is not None:
        preferred_parents = target_parents = parents_per_slot

    best = None
    best_cost = None
    phase_refusal = None

    def phase_fits(shards, bank):
        nonlocal phase_refusal
        phases = _device_array_phases(
            rank_count=rank_count, move_count=move_count, state_width=state_width,
            frontier_capacity=frontier_capacity, beam_width=beam_width,
            shards=shards, bank=bank, weights_bytes=weights_bytes,
            reuse_frontier=reuse_frontier)
        peak = max(phases, key=lambda phase: phase[1])
        if hbm_budget_bytes is not None and peak[1] > hbm_budget_bytes:
            if phase_refusal is None or peak[1] < phase_refusal[1]:
                phase_refusal = peak
            return False
        return True

    def work(count, capacity, parents, reserve):
        return _large_geometry_cost(
            ranks=rank_count, beam=beam_width, frontier=frontier_capacity,
            moves=move_count, shards=count, bank=capacity, parents=parents,
            resident=reserve)

    for shards in shard_options:
        resident = (frontier_capacity + shards - 1) // shards
        max_bank = _record_bank_limit(rank_count, shards)
        if hbm_budget_bytes is not None:
            available = hbm_budget_bytes - fixed_bytes
            bytes_per_bank_entry = _resident_bytes(shards, 1) - _resident_bytes(shards, 0)
            max_bank = min(max_bank, (available - _resident_bytes(shards, 0)) // bytes_per_bank_entry)
        minimum_bank = next_power_of_two(resident + wave_per_parent * minimum_parents)
        if minimum_bank > max_bank:
            continue
        preferred_bank = next_power_of_two(resident + wave_per_parent * preferred_parents)
        physical_limit = 1 << (max_bank.bit_length() - 1)
        bank_limit = min(physical_limit, max(preferred_bank, 65536) if large else preferred_bank)
        largest = min(target_parents, (bank_limit - resident) // wave_per_parent)
        parents = largest // alignment * alignment
        bank = next_power_of_two(resident + wave_per_parent * parents)
        if (shards == shard_options[0] and (shard_count is not None or bank <= 65536)
                and phase_fits(shards, bank)):
            best = shards, resident, parents, bank
            # For paged Cube555, two directory tiles can leave less than
            # one lane tile free after reserving an unpruned eight-rank wave.
            # Compare one directory tile at the same ring size before
            # accepting that small-bank shortcut. Keep manual axes intact.
            if (reuse_frontier and 128 % rank_count == 0 and not maximum_requested
                    and shard_count is None and parents_per_slot is None
                    and 128 < rank_count * shards <= 256
                    and bank - resident - wave_per_parent * parents < 128):
                compact = 128 // rank_count
                rows = _ceil_div(frontier_capacity, compact)
                needed = rows + wave_per_parent * parents
                deeper = next_power_of_two(needed)
                # The compact directory is already power-of-two. Require
                # its lane work to fit even without a slow-route penalty.
                if (needed + 128 <= deeper <= _record_bank_limit(rank_count, compact)
                        and phase_fits(compact, deeper)):
                    # The measured deeper-bank tradeoff exchanges padded work
                    # for fewer launches. At the same S2 pitch, widen only if
                    # both window count and the number of scored slots improve
                    # or stay flat. Do not key the choice to a benchmark K.
                    window = rings_per_consume or (16 if large else 1)
                    candidate = parents
                    if rows + wave_per_parent * target_parents + 128 <= deeper:
                        candidate = target_parents
                    pitch = next_power_of_two(candidate * move_count)
                    upper = min(pitch // move_count, (deeper - rows) // wave_per_parent)
                    windows = _ceil_div(frontier_capacity, window * candidate)
                    for wider in range(upper // alignment * alignment, candidate, -alignment):
                        batches = _ceil_div(frontier_capacity, window * wider)
                        if batches < windows and batches * wider <= windows * candidate:
                            candidate = wider
                            break
                    baseline = work(shards, bank, parents, resident)[1]
                    # Compare the equal-ring directory change as well as the
                    # actual wider candidate. Either can justify a deeper bank.
                    if min(work(compact, deeper, p, rows)[1]
                           for p in (parents, candidate)) <= baseline:
                        best = compact, rows, candidate, deeper
            break
        largest = min(target_parents, (physical_limit - resident) // wave_per_parent)
        for parents in range(minimum_parents, largest + 1, alignment):
            bank = next_power_of_two(resident + wave_per_parent * parents)
            if not phase_fits(shards, bank):
                continue
            cost = work(shards, bank, parents, resident)
            if paged_bulk:
                cost = _paged_eight_rank_cost(cost, shards=shards, bank=bank, parents=parents)
            if best_cost is None or cost < best_cost:
                best = shards, resident, parents, bank
                best_cost = cost
    if best is None:
        budget = '' if hbm_budget_bytes is None else f' within {hbm_budget_bytes:,} bytes per rank'
        reason = (
            f'beam {beam_width:,} cannot fit its resident A/B and an aligned local and peer ring '
            f'with {min(shard_options)}..{max(shard_options)} shards per rank '
            f'and up to {MAX_BANK_CAPACITY:,} records per bank{budget}')
        if phase_refusal is not None:
            reason += (f'; source-phase {phase_refusal[0]} estimate '
                       f'{phase_refusal[1]:,} bytes per rank')
        if hbm_budget_bytes is not None and not maximum_requested:
            try:
                estimate = _maximum_named_beam_width(
                    rank_count=rank_count, move_count=move_count, state_width=state_width,
                    minimum_parents=minimum_parents, shard_count=shard_count,
                    hbm_budget_bytes=hbm_budget_bytes, weights_bytes=weights_bytes,
                    reuse_frontier=reuse_frontier)
            except ValueError:
                # Retain the original refusal when even the minimum layout cannot fit.
                pass
            else:
                axes = {'parents_per_slot': parents_per_slot, 'shard_count': shard_count}
                pinned = ', '.join(f'{name}={value}' for name, value in axes.items()
                                   if value is not None) or 'none'
                automatic = ', '.join(name for name, value in axes.items()
                                      if value is None) or 'none'
                reason += (f'; largest named-array estimate beam_width={estimate:,} '
                           f'(pinned axes: {pinned}; automatic axes: {automatic}; '
                           'excludes XLA scratch and execution peaks)')
        raise ValueError(reason)
    shard_count, resident_reserve, planned_parents, bank_capacity = best
    # The large-bank measurements favor fewer launches when the resident
    # prefix dominates the bank. Use space for a second unpruned wave as a
    # preference for widening, never as a requirement for a legal search.
    # Request 2 remains responsible for actual live skew in either layout.
    if (paged_bulk and not maximum_requested and parents_per_slot is None
            and bank_capacity // 2 < resident_reserve
            and planned_parents < target_parents
            and resident_reserve + 2 * wave_per_parent * target_parents <= bank_capacity):
        planned_parents = target_parents
    parents_per_slot = planned_parents
    max_live = parents_per_slot * move_count
    candidate_capacity = next_power_of_two(max_live)
    stream3 = make_stream3_capacity_plan(
        rank_count=rank_count, shard_count=shard_count, candidate_capacity=candidate_capacity,
        max_live_candidates=max_live, bank_capacity=bank_capacity,
        resident_reserve=resident_reserve)

    if rings_per_consume is None:
        rings_per_consume = 16 if large else 1
    if final_chunk_width is None:
        final_chunk_width = 4096 if large else 128
    if (type(final_chunk_width) is not int or final_chunk_width < 128
            or final_chunk_width & (final_chunk_width - 1)):
        raise ValueError('final_chunk_width must be a power of two of at least 128')

    core_bytes = fixed_bytes + _resident_bytes(shard_count, bank_capacity)
    phases = _device_array_phases(
        rank_count=rank_count, move_count=move_count, state_width=state_width,
        frontier_capacity=frontier_capacity, beam_width=beam_width,
        shards=shard_count, bank=bank_capacity, weights_bytes=weights_bytes,
        reuse_frontier=reuse_frontier)

    return PermutationSearchGeometry(
        rank_count=rank_count, beam_width=beam_width, frontier_capacity=frontier_capacity,
        shard_count=shard_count, parents_per_slot=parents_per_slot,
        rings_per_consume=rings_per_consume, final_chunk_width=final_chunk_width,
        candidate_capacity=candidate_capacity, max_live_candidates=max_live,
        bank_capacity=bank_capacity, resident_reserve=resident_reserve,
        receive_capacity=stream3.receive_capacity, known_device_bytes_per_rank=core_bytes,
        device_memory_budget_bytes=hbm_budget_bytes, frontier_storage_bytes_per_row=storage_width,
        frontier_arena_count=arena_count,
        estimated_device_peak_bytes_per_rank=max(size for _, size in phases),
        device_memory_phases=phases)
