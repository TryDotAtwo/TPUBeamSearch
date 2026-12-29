"""Host-side sizing for the ordinary permutation search."""

from dataclasses import dataclass
from math import isfinite
from .beam_adjacency import AdjacencyStructure
from .beam_decision import matched_horizons
from .beam_graph_structure import layer_bounds
from .beam_score_layout import SplitQLayout
from .beam_hash import modulo_lane_work

from .beam_cube555_frontier_codec import CUBE555_LOGICAL_BYTES, CUBE555_PACKED_BYTES
from .beam_final_depth import (
    paged_split_boundary, uses_split_paged_selection_geometry, uses_split_wide_selection_geometry,
)
from .beam_final_materialization_round import _ROW_DMA_FRONTIER_LIMIT, use_indexed_final_rows
from .beam_final_response import final_response_history_offset
from .beam_final_exchange import MAX_VARIABLE_CHUNK
from .beam_final_paged_delivery import (
    PENDING_ROW_BYTES, RESPONSE_WIRE_BYTES, deferred_response_rows,
)
from .beam_frontier_ring import MAX_RINGS_PER_CONSUME, validate_rings_per_consume, word_feature_window
from .beam_history import (
    compact_final_history_allowed, compact_final_history_parent_capacity, compact_paged_history_enabled,
)
from .beam_stream2 import PARENT_TILE_BYTES, generator_tile_bytes
from .beam_s4_commit import s4_sort_widths
from .beam_s4_ready import clean_ready_threshold
from .beam_stream3_capacity import (
    MAX_BANK_CAPACITY, MAX_CANDIDATE_CAPACITY, MAX_LOGICAL_SHARDS, SIGNED_HISTOGRAM_LIMIT,
    EXTENT_WORDS, directory_projection, fits_score_ordinal, make_stream3_capacity_plan,
    CollectorCachePlan, native_directory_pack, plan_collector_cache, uses_shard_directory,
)

_MAX_BEAM_WIDTH = (1 << 31) - 1


def next_power_of_two(value):
    return 1 << (value - 1).bit_length()


def _candidate_pitch(live):
    # S2 rounds to 128-lane tiles. S3 scans a power of two such tiles.
    return max(128, next_power_of_two(live))


def _resident_bytes(shards, bank):
    # Two record banks (eight planes each) and two histogram versions, each
    # with an A and a B row per shard and a trailing 128-lane count tile.
    return 2 * shards * (8 * bank + 2 * (bank + 128)) * 4


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _record_bank_limit(rank_count, shards):
    return min(MAX_BANK_CAPACITY, SIGNED_HISTOGRAM_LIMIT // (2 * rank_count * shards))


class GeometryCapacityError(ValueError):
    """A valid request does not fit the chosen representation."""


def _joint_history(rank_count, state_width, logical_width):
    # Standalone sizing can use storage width as a conservative upper bound.
    width = state_width if logical_width is None else logical_width
    return rank_count > 1 and final_response_history_offset(width) + 3 <= _ceil_div(state_width, 128) * 32


def _fixed_array_bytes(rank_count, move_count, state_width, frontier_capacity, reuse_frontier,
                       logical_width=None, *, graph_final=False):
    """Return frontier bytes and the total excluding weights and resident banks."""
    if reuse_frontier:
        frontier_bytes = frontier_capacity * (CUBE555_PACKED_BYTES + 4) + frontier_capacity // 128 * 4
        # Target history, local birth descriptors and the sorted schedule.
        history_planes = 1 if compact_paged_history_enabled(rank_count, move_count, frontier_capacity) else 3
        return frontier_bytes, frontier_bytes + frontier_capacity * (history_planes + 3 + 2) * 4
    frontier_bytes = 2 * frontier_capacity * state_width
    history_planes = 1 if compact_final_history_allowed(rank_count, move_count, frontier_capacity) else 5
    publication_bytes = frontier_capacity * (history_planes + 2) * 4
    # GraphFinal looks up compact parent rows directly, even on a single
    # rank. Its five-word surplus responses are chunk-local, not an expanded
    # parent arena. As elsewhere, this is not a compiler scratch estimate.
    if graph_final:
        return frontier_bytes, frontier_bytes + publication_bytes
    # DMA may stage one extra aligned parent arena. Indexed delivery stages
    # only a chunk instead. The full stored state width bounds the wire.
    kernel_width = _ceil_div(state_width, 128) * 128
    joint_history = _joint_history(rank_count, state_width, logical_width)
    indexed = use_indexed_final_rows(frontier_capacity, direct_local=True, history_from_requests=joint_history)
    materialize_source_bytes = frontier_capacity * kernel_width if state_width % 128 and not indexed else 0
    return frontier_bytes, frontier_bytes + publication_bytes + materialize_source_bytes


def _window_payload_bytes(parents, actions, width, *, window_scorer, immediate, score_layout=None,
                          retained_width=None):
    """Size the candidate planes across the producer/consumer boundary.

    Reserve both sets of slots in the ordinary pool. Batched Q emits
    implicit ordinals and reuses the candidate hash for immediate hits.
    Scalar and one-ring calls use the explicit S2 ABI. Error/count tiles
    and compiler temporaries remain outside this payload estimate.
    """
    pitch = _candidate_pitch(parents * actions)
    batched = width > 1 and window_scorer
    planes = 8 + 1 + 1  # record words, hit and live mask
    if not batched:
        planes += 1  # explicit ordinal
    if not (batched and immediate):
        planes += 4 + 1  # solution hash and suffix
    slot_bytes = width * pitch * planes * 4
    if score_layout is None:
        return 2 * slot_bytes
    # The producer can read the next labels while the consumer retains
    # one window. The hidden result dies before assembling the next S2.
    # The maximum keeps the two distinct lifetimes separate.
    rows = width * parents
    retained = score_layout.state_len if retained_width is None else retained_width
    score = score_layout.interface_bytes(rows, retained_width=retained)
    assembly = rows * (retained + actions * score_layout.element_bytes)
    return max(slot_bytes + score, 2 * slot_bytes + assembly)


def _device_array_phases(*, rank_count, move_count, state_width, frontier_capacity,
                         beam_width, shards, bank, weights_bytes, reuse_frontier,
                         window_bytes=0, logical_width=None, final_chunk_width=128,
                         edge_directory_bytes=0, graph_final=False):
    """Source-visible arrays by phase, excluding additional compiler scratch.

    These are admission estimates, not an allocator upper bound. In particular,
    a small named total does not prove that the compiled program fits HBM.
    """
    frontier, fixed = _fixed_array_bytes(
        rank_count, move_count, state_width, frontier_capacity, reuse_frontier, logical_width,
        graph_final=graph_final)
    resident = _resident_bytes(shards, bank)
    phases = [('named_arrays', fixed + weights_bytes + resident)]
    # The next frontier only becomes live at finalization.
    active = (frontier if reuse_frontier else frontier // 2) + weights_bytes + resident + window_bytes
    # A CSR stream has one directory entry per real parent. Its two
    # arrays are dead before finalization. Never allocate E padded rows.
    active += edge_directory_bytes * frontier_capacity
    phases.append(('candidate_windows', active))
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
        phases.append(('window_and_resident_work', active + max(s4_core, pressure_core)))
    capacity = max(128, next_power_of_two(beam_width))
    n = min(capacity, next_power_of_two(2 * shards * bank))
    if n >= 1 << 31:
        raise ValueError('bounded selection capacity exceeds resident selection geometry')
    if reuse_frontier:
        base = frontier + weights_bytes
        if uses_split_paged_selection_geometry(shards, bank, beam_width):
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
        else:
            # Histograms are parked. A/B cannot be retired until the separate
            # non-donating route returns four request planes plus ordinals.
            # Its six input planes stay live even on the small-prefix arm.
            raw_ab = 2 * shards * 8 * bank * 4
            phases.append(('final_route', base + raw_ab + (6 + 4 + 1) * n * 4))
        # Prepared payload is four words plus one grouped ordinal. Stage
        # preserves it and the accepted arena, returning history, two
        # row vectors and four page vectors. Sort/copy temporaries are extra.
        history_planes = 1 if compact_paged_history_enabled(rank_count, move_count, frontier_capacity) else 3
        stage = (base + 20 * n + 4 * (history_planes + 2) * frontier_capacity
                 + 16 * (frontier_capacity // 128))
        phases.append(('final_stage', stage))
        # One request tile per peer is live during source-major
        # compaction. The receive output includes the sender plane and
        # rounds to a power of two even on a non-power-of-two mesh.
        wave = rank_count * min(n, final_chunk_width)
        compacted = next_power_of_two(wave)
        if compacted >= 1 << 31:
            raise ValueError('final receive output width must fit signed int32')
        phases.append(('final_requests', base + 20 * n + 12 * frontier_capacity
                       + 4 * (4 * wave + 5 * compacted)))
        if rank_count > 1:
            # At the response compaction boundary the schedule, current
            # generation, wire snapshots and compacted response coexist.
            phases.append(('final_balance', stage + RESPONSE_WIRE_BYTES * (wave + compacted)))
    elif uses_split_wide_selection_geometry(shards, bank, capacity):
        # The wide driver retains the original frontier, both siblings
        # AND their histograms until prepare_epoch finishes its two JITs.
        # Joint: projected metadata, requests and ordinals. Separate:
        # complete selected rows, requests and the five-word history.
        joint = _joint_history(rank_count, state_width, logical_width)
        planes = (6 + 4 + 1) if joint else (11 + 4 + 5)
        phases.append(('final_route', frontier // 2 + weights_bytes + resident + planes * n * 4))
    return tuple(phases)


def _maximum_named_beam_width(*, rank_count, move_count, state_width, parents_per_slot,
                              shard_count, hbm_budget_bytes, weights_bytes, reuse_frontier,
                              window_payload, logical_width=None, final_chunk_width=128,
                              edge_directory_bytes=0, graph_final=False, allowed_shards=None,
                              table_options=((0, 0),)):
    """Invert actual bank intervals in global K, including partial local tiles.

    Within one bank and execution layout, raising K cannot shrink any
    source footprint. Crossing the row-DMA or bank-retirement boundary
    can reduce it. A selection carrier can also double *inside* a tile
    when the number of ranks does not divide its power-of-two width.
    """
    parents = (range(1, MAX_CANDIDATE_CAPACITY // move_count + 1)
               if parents_per_slot is None else (parents_per_slot,))
    shards = range(1, MAX_LOGICAL_SHARDS + 1) if shard_count is None else (shard_count,)
    tile = rank_count * 128
    available = hbm_budget_bytes - weights_bytes
    best = 0
    for count in shards:
        if allowed_shards is not None and count not in allowed_shards:
            continue
        for exponent in reversed(range(7, _record_bank_limit(rank_count, count).bit_length())):
            bank = 1 << exponent
            # An even smaller bank cannot extend the current best.
            if bank * count * rank_count <= best:
                break
            residual = available - _resident_bytes(count, bank)
            if residual <= 0:
                continue
            # These are the only downward layout steps. Costs also jump
            # *up* at powers of two and when compact history no longer fits.
            transition = (paged_split_boundary(count, bank) if reuse_frontier
                          else rank_count * _ROW_DMA_FRONTIER_LIMIT)
            row_floor = (CUBE555_PACKED_BYTES + 4 if reuse_frontier else 2 * state_width)
            ceiling = residual // (128 * row_floor) * tile
            for p in parents:
                reserve = rank_count * p * move_count
                upper = min(ceiling, (bank - reserve) * count // 128 * tile)
                if upper <= best:
                    break
                # Forward admission rounds the actual requirement up to
                # the next power of two. Never credit an unrealizable bank.
                lower = (max(0, (bank // 2 - reserve) * count // 128 * tile)
                         if bank > 128 else 0)
                if parents_per_slot is None:
                    lower = max(lower, (p - 1) * rank_count)
                # On overlapping intervals the smaller P already fits
                # this same bank with no larger window payload.
                ceiling = min(ceiling, lower)
                if upper <= lower:
                    continue
                payload = window_payload(p)

                def fits(k):
                    phases = _device_array_phases(
                        rank_count=rank_count, move_count=move_count, state_width=state_width,
                        frontier_capacity=128 * _ceil_div(k, tile), beam_width=k,
                        shards=count, bank=bank, weights_bytes=weights_bytes,
                        reuse_frontier=reuse_frontier, window_bytes=payload, logical_width=logical_width,
                        final_chunk_width=final_chunk_width, edge_directory_bytes=edge_directory_bytes,
                        graph_final=graph_final)
                    # Dense indices and a smaller permanent hash table
                    # need not reach their respective peaks in the same phase.
                    return any(all(
                        size + extra + (source if name in ('candidate_windows', 'window_and_resident_work') else 0)
                        <= hbm_budget_bytes for name, size in phases)
                        for extra, source in table_options)

                for left, right in ((max(transition, lower), upper), (lower, min(upper, transition))):
                    lo = max(left, best) + 1
                    if lo > right:
                        continue
                    if fits(right):
                        best = right
                        break
                    if not fits(lo):
                        continue
                    while lo + 1 < right:
                        middle = (lo + right) // 2
                        if fits(middle):
                            lo = middle
                        else:
                            right = middle
                    best = lo
                    break
    if best == 0:
        raise GeometryCapacityError('no beam fits the named device arrays within hbm_budget_bytes')
    return best


def _window_size(rings):
    """Fewest supported launches, then least padding at that launch count."""
    launches = _ceil_div(rings, MAX_RINGS_PER_CONSUME)
    return _ceil_div(rings, launches)


def _chunk_size(outputs, ranks):
    """Cover balanced requests with the fewest variable-transfer waves.

    For the same wave count prefer less padding. The target is a workload
    estimate. Actual peer counts determine the loop bounds under skew.
    """
    per_peer = _ceil_div(outputs, ranks * ranks)
    return min(MAX_VARIABLE_CHUNK, max(128, next_power_of_two(max(1, per_peer))))


@dataclass(frozen=True)
class LayoutWork:
    """Largest plausible balanced input on a critical rank, before pruning.

    Units are scalar positions in the named stages. This ranks cold
    proposals only. It estimates neither elapsed time nor hardware traffic.
    """
    rings: int
    windows: int
    padded_parents: int
    score_slots: int
    sort_planes: int
    sort_slots: int
    admission_words: int
    extent_words: int
    partition_slots: int
    route_slots: int
    s4_span: int
    s4_lane_passes: int
    final_slots: int
    sort_prefix_bits: int
    sort_retry_planes: int
    live_parents_upper_bound: int
    score_positions: int
    hash_positions: int = 0
    sparse_s2: bool | None = None
    edge_index_positions: int = 0
    live_edges_upper_bound: int | None = None
    scatter_plan_words: int = 0

    @property
    def order(self):
        touches = (self.score_positions + self.hash_positions + self.sort_slots * self.sort_planes +
                   self.admission_words + self.extent_words + self.partition_slots +
                   self.route_slots + self.s4_lane_passes + self.final_slots +
                   self.edge_index_positions + self.scatter_plan_words)
        return touches, self.windows, self.padded_parents, self.rings


def _s4_work(ranks, beam, live_rows, moves, shards, bank, resident, live, edges=None):
    logical = _ceil_div(beam, ranks * shards * 1024) * 1024
    trigger = max(logical, 1 << (max(logical, live).bit_length() - 2))
    ready = clean_ready_threshold(capacity=bank, logical_shards=shards, stream3_batch=live)
    dirty = max(1, min(trigger, ready - _ceil_div(resident, 2)))
    per_shard = _ceil_div(live_rows * moves if edges is None else edges, shards)
    jobs = _ceil_div(per_shard, dirty)
    live_prefix = min(bank, resident + min(per_shard, dirty))
    # Charge the actual static branch used by switch_s4_sort_width.
    # Not every intervening power of two has a compiled network.
    width = next(size for size in s4_sort_widths(bank) if size >= live_prefix)
    # A staged ordered merge has one pass per binary distance. This is a
    # proxy, not a model of the compiler's sort implementation or seconds.
    merge = jobs * shards * width * (width.bit_length() - 1)
    return width, merge


def _structural_parent_counts(*, maximum, live_rows, moves, ranks, beam, shards, frontier_capacity,
                              resident_floor=0, edges=None):
    """Descending representatives for the unsplit scorer's structural order.

    Keep pitch, bank and dirty trigger fixed. Within such a band a larger
    parent count can only reduce the available dirty span. The job count
    cannot fall, but crossing a smaller S4 sort width can still win.
    """
    resident = max(_ceil_div(frontier_capacity, shards), resident_floor)
    wave = ranks * moves
    limit = _record_bank_limit(ranks, shards)
    high = maximum
    while high > 0:
        live = moves * high
        raw_bank = next_power_of_two(resident + wave * high)
        bank = max(128, raw_bank)
        # The trigger changes AT powers of two, the pitch and bank just
        # AFTER them. Sub-tile splits are harmless when a minimum applies.
        low = max(_ceil_div(1 << (live.bit_length() - 1), moves),
                  (next_power_of_two(live) // 2) // moves + 1,
                  (raw_bank // 2 - resident) // wave + 1)
        if bank > limit:
            high = low - 1
            continue

        def span(parents):
            return _s4_work(ranks, beam, live_rows, moves, shards, bank, resident, moves * parents, edges)[0]

        if low < high:
            target = span(high)
            if span(low) > target:
                # Use the same ready threshold and compiled widths as the
                # cost function, including discontinuities in either.
                right = high
                while low < right:
                    mid = (low + right) // 2
                    if span(mid) > target:
                        low = mid + 1
                    else:
                        right = mid

        # Equal ring count and pitch imply the same window (including an
        # HBM fallback), transfer size and peak. Sort planes cannot decrease
        # with P. The score count strictly grows, so only the left endpoint
        # can win. Yield lazily to preserve the outer admission cutoff.
        while high >= low:
            rings = _ceil_div(live_rows, high)
            first = max(low, _ceil_div(live_rows, rings))
            yield first
            high = first - 1


def _csr_rings(structure, rows, moves, maximum):
    """Enumerate compact CSR rings by physical rows and logical ring count.

    One compact ring covers L consecutive parents using Q move groups,
    Q = ceil(U(L)/M). U counts all edges, including parallel arcs. At
    fixed Q and ring count only the smallest L can improve index work or
    memory. Visit each such intersection once. The input ordinal belongs
    to the original L*M rectangle, so must fit below the u32 sentinel.
    """
    high = min(rows, structure.parents_fitting(maximum * moves), 0xffffffff // moves)
    while high > 1:
        physical = max(1, _ceil_div(structure.max_edges(high), moves))
        if physical >= high:
            # The number of holes in an L*M rectangle cannot decrease
            # with L. No smaller prefix can save a whole physical row.
            return
        rings = _ceil_div(rows, high)
        first = max(_ceil_div(rows, rings), physical + 1,
                    structure.parents_fitting((physical - 1) * moves) + 1)
        yield physical, first
        high = first - 1


def _layout_work(*, ranks, beam, live_rows, moves, shards, bank, parents, window,
                 resident, bins=None, window_scorer=True, score_layout=None,
                 hash_positions=0, sparse_s2=None, hamming_comparisons=0,
                 logical_parents=None, edges=None, edge_index_positions=0, collector_cache=None):
    """Uncalibrated lane passes, solely for ordering unmeasured legal shapes.

    Include the last padded scorer window, S3 fan-out and directory tiles,
    bit-serial shard routing, the clean+dirty working set and the final scan.
    The balanced, unpruned traffic assumption never authorizes an append.
    """
    rings = _ceil_div(live_rows, logical_parents or parents)
    windows = _ceil_div(rings, window)
    # Scalar-child calls materialize only the live rings of a tail window.
    slots = (windows * window if window_scorer else rings) * parents
    # A general callback exposes only its scores. An explicit split
    # contract also exposes lookup and readout tile sizes and the
    # intermediate hidden matrix. Charge the output scores only once.
    score_positions = (slots * moves if score_layout is None else
                       windows * score_layout.output_positions(window * parents))
    # The built-in scorer also exposes the number of byte comparisons
    # after row reuse. Keep callback work opaque unless it has a contract.
    score_positions += slots * hamming_comparisons
    live = parents * moves
    pitch = _candidate_pitch(live)
    # S3 checks a complete [shard,8,128] control block on *each*
    # ring. The optional four-job S4 sort does not batch this check.
    admission = rings * shards * 8 * 128
    direct = uses_shard_directory(shards, ranks)
    cache = collector_cache or plan_collector_cache(shards, ranks)
    fused = direct and cache.coalesced
    extents = rings * ranks * shards * EXTENT_WORDS if fused else 0
    # The wire directory is independent of the coalesced scatter. The
    # fallback reads a full plan [S,4,128] and an offset tile per source,
    # without repeating the hash partition when the spans were supplied.
    plans = 0 if fused or ranks == 1 else rings * ranks * (shards * 4 + 1) * 128
    # A single rank also uses a local partition.
    partition = 0 if direct else rings * ranks * pitch
    # Charge the actual first pass. An ambiguous prefix triggers another
    # full sort. Report that bound without inventing a collision probability.
    implicit = window_scorer and window > 1
    native = direct and native_directory_pack(implicit, False, ranks, pitch)
    projection = directory_projection(bins, live, pitch, ranks * shards, native=native)
    prefix_bits = retry_planes = 0
    if projection is not None:
        planes, prefix_bits = projection
        retry_planes = 7  # route + full Hash128 + score + lane
    elif not direct:
        planes = 7  # Hash128 + score + explicit payload + input position
    elif logical_parents is not None and not implicit:
        # Explicit ordinals can have holes when the original row was
        # shorter than M. Price the checked generic payload order.
        planes = 8
    elif bins is not None and fits_score_ordinal(bins, live, pitch):
        planes = 6  # joint score/ordinal when the source is in lane order
    else:
        planes = 7 if implicit else 8
    directory = _ceil_div(ranks * shards, 128) if direct else 0
    # Count the reduction selected from the actual modulus, including
    # non-power-of-two meshes. Both salts use the same integer reducer.
    route_passes = modulo_lane_work(shards) + modulo_lane_work(ranks)
    route = rings * (pitch * route_passes + 128 * (ranks - 1 + directory))
    width, merge = _s4_work(ranks, beam, live_rows, moves, shards, bank, resident, live, edges)
    scan = 2 * shards * bank
    delivery = next_power_of_two(min(beam, scan))
    return LayoutWork(rings, windows, slots, slots * moves, planes, rings * pitch,
                      admission, extents, partition, route, width, merge, scan + delivery,
                      prefix_bits, retry_planes, live_rows, score_positions, hash_positions, sparse_s2,
                      edge_index_positions, edges, plans)


def _input_envelope(beam, moves, depth, structure=None):
    """Largest possible input and number of potentially full inputs from one root.

    Step D consumes depth D-1. The final output cannot increase work for
    this step. Saturate at the bound even for a very long horizon.
    """
    if depth == 0:
        return 0, 0
    inputs = layer_bounds(beam, moves, None if depth is None else depth - 1, structure)
    return inputs.last, inputs.full_layers


def _full_layer_limit(beam, moves, depth, structure=None):
    return _input_envelope(beam, moves, depth, structure)[1]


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
    work: LayoutWork | None = None
    retained_label_bytes_per_parent: int | None = None
    s3_peer_batch_size: int | None = None  # normalized override, None uses mesh coordinates
    deferred_response_rows: int = 0  # allowance for direct balance within the named peak
    clean_bucket_bound: int | None = None  # proven bound for one physical sibling after flush
    reserve_certified: bool | None = None
    # A compact CSR producer exposes Q physical score rows to S2/S3,
    # and L uncompressed consecutive parents to the scheduler.
    logical_parents_per_slot: int | None = None
    collector_cache: CollectorCachePlan | None = None
    # Set only when a checked quotient replaces the logical coordinates.
    projected_coordinates: int | None = None


@dataclass(frozen=True)
class GeometryTiming:
    """Matched, target-local ready timings for one previously admitted plan.

    Supply one comparison at a time, control first. Each observation is an
    untraced, compilation-free synchronized K -> K sample, ordered by input.
    Its identity covers the same live score keys, ordered states and history
    through replay. Charge the next use's non-steady costs once, including
    compilation/load, calibration, ramp and any paid change of plan. Do not
    charge a sunk compile again when its executable is already resident.
    """
    geometry: PermutationSearchGeometry
    startup_seconds: float
    layer_seconds: tuple[float, ...]
    sample_ids: tuple
    peak_bytes_by_rank: tuple[int, ...]
    target: object


def _measured_choice(timings, *, target, viable, forward_depth, moves, beam, exposure, structure=None):
    """Use paired evidence only. Never launch a speculative compilation here."""
    if not timings or target is None or forward_depth is None:
        return None
    limit = _full_layer_limit(beam, moves, forward_depth, structure)
    if not limit:
        return None
    # With unknown early termination, demand dominance for every horizon,
    # including a search stopping before saturation. Paired differences
    # are affine, so their two endpoints suffice. A caller with measured
    # exposure can instead supply its expectation conditional on this task.
    horizons = (0, limit) if exposure is None else (min(limit, exposure),)

    def eligible(t):
        return (t.target == target and t.sample_ids and all(t.sample_ids)
                and len(t.sample_ids) == len(t.layer_seconds)
                and isfinite(t.startup_seconds) and t.startup_seconds >= 0
                and all(isfinite(x) and x > 0 for x in t.layer_seconds)
                and len(t.peak_bytes_by_rank) == t.geometry.rank_count
                and all(type(x) is int and x > 0 for x in t.peak_bytes_by_rank)
                and viable(t))

    reference = timings[0]
    if not eligible(reference):
        return None
    # Require no expected loss against the control at either endpoint.
    # Among the remaining plans minimize the worst shortfall to the best
    # of them. Regret is the maximum of affine differences, so its maximum
    # occurs at an endpoint. With measured exposure (including zero) this
    # reduces to minimum posterior expected cost. Exact ties keep control.
    alternatives = [(reference, (0.0,) * len(horizons))]
    for trial in timings[1:]:
        if trial.sample_ids != reference.sample_ids or not eligible(trial):
            continue
        posterior = matched_horizons(reference, trial, horizons)
        gains = tuple(p.expected_gain_seconds for p in posterior)
        if min(gains) >= 0:
            alternatives.append((trial, gains))
    best = tuple(map(max, zip(*(gains for _, gains in alternatives), strict=True)))

    def loss(pair):
        return max(x - y for x, y in zip(best, pair[1], strict=True))

    return min(alternatives, key=loss)[0].geometry


def plan_permutation_search_geometry(
        *, rank_count, beam_width, move_count, state_width, parents_per_slot=None,
        shard_count=None, rings_per_consume=None, final_chunk_width=None,
        hbm_budget_bytes=None, weights_bytes=0, reuse_frontier=False,
        geometry_timings=(), timing_target=None, forward_depth=None, expected_full_layers=None,
        structure=None, window_scorer=True, immediate=True, score_bins=None, score_layout=None,
        direct_word_features=False, s3_peer_batch_size=None, _measured_only=False,
        _hash_tables=(), _hamming_comparisons=0, _resident_bounds=None,
        _logical_parents_per_slot=None, tensorcore_info=None):
    """Plan balanced storage, with the full local and peer envelope per slot.

    The reserve sizes storage for a balanced beam. The runtime still checks
    actual owner/shard skew and runs request 2 before admitting an overflow.
    ``beam_width='max'`` requires an explicit ``hbm_budget_bytes`` and returns
    the largest width under the named-array and source-phase estimates.
    Additional XLA scratch, allocation peaks and full-depth execution remain
    outside this estimate; fitting it is not physical capacity verification.
    """
    if score_bins is not None and (type(score_bins) is not int or score_bins < 1):
        raise ValueError("score_bins must be a positive integer")
    maximum_requested = type(beam_width) is str and beam_width == 'max'
    if rings_per_consume is not None:
        validate_rings_per_consume(rings_per_consume)
    for name, value, maximum in (
            ('rank_count', rank_count, 128), ('beam_width', beam_width, _MAX_BEAM_WIDTH),
            ('move_count', move_count, 256), ('state_width', state_width, PARENT_TILE_BYTES)):
        if name == 'beam_width' and maximum_requested:
            continue
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f'{name} must be in [1, {maximum}]')
    if hbm_budget_bytes is not None and (type(hbm_budget_bytes) is not int or hbm_budget_bytes <= 0):
        raise ValueError('hbm_budget_bytes must be a positive integer')
    def valid_peer_wave(value):
        return value is None or (type(value) is int and 1 <= value < rank_count)

    if not valid_peer_wave(s3_peer_batch_size):
        raise ValueError("s3_peer_batch_size must fit the remote peer count")
    if maximum_requested and hbm_budget_bytes is None:
        raise ValueError("beam_width='max' requires hbm_budget_bytes")
    if type(weights_bytes) is not int or weights_bytes < 0:
        raise ValueError('weights_bytes must be a nonnegative integer')
    if type(reuse_frontier) is not bool or (reuse_frontier and state_width != 160):
        raise ValueError('frontier reuse requires the 160-byte decoded permutation ABI')

    last_parent = MAX_CANDIDATE_CAPACITY // move_count
    if parents_per_slot is not None and (type(parents_per_slot) is not int
                                         or not 1 <= parents_per_slot <= last_parent):
        raise ValueError(f'parents_per_slot * move_count must be in [1, {MAX_CANDIDATE_CAPACITY}]')
    if shard_count is not None and (type(shard_count) is not int or not 1 <= shard_count <= MAX_LOGICAL_SHARDS):
        raise ValueError(f'shard_count must be in [1, {MAX_LOGICAL_SHARDS}]')
    logical_width = getattr(structure, "logical_width", None)
    if structure is not None and logical_width is None:
        logical_width = sum(map(len, structure.orbits))
    if score_layout is not None and (
            not isinstance(score_layout, SplitQLayout) or not window_scorer
            or score_layout.actions != move_count or score_layout.state_len > state_width
            or logical_width not in (None, score_layout.state_len)):
        raise ValueError("split Q layout does not match the parent scorer, state or actions")

    def label_bytes(parents, window):
        direct = word_feature_window(reuse_frontier and direct_word_features,
                                     state_width, parents, 1, window)
        return CUBE555_LOGICAL_BYTES if direct else state_width

    def payload(parents, window):
        return _window_payload_bytes(parents, move_count, window, score_layout=score_layout,
                                     retained_width=label_bytes(parents, window),
                                     window_scorer=window_scorer, immediate=immediate)

    def minimum_payload(parents):
        return payload(parents, rings_per_consume or 1)

    if final_chunk_width is not None and (
            type(final_chunk_width) is not int or final_chunk_width < 128
            or final_chunk_width & (final_chunk_width - 1)):
        raise ValueError('final_chunk_width must be a power of two of at least 128')
    # Both dense and CSR adjacency use GraphFinal. A zero directory
    # alone cannot distinguish dense graph lookup from permutations.
    graph_final = isinstance(structure, AdjacencyStructure)
    # Tables are live in every stage. Reserve the smallest legal
    # representation for inverse sizing. Re-admit alternatives with the
    # exact difference even if a narrower window or chunk is needed.
    tables = _hash_tables or ((None, 0),)
    min_table = min(size for _, size in tables)
    weights_bytes += min_table

    def generator_bytes(sparse):
        # Directed transitions have no permutation indices. A delta
        # table already includes its own source/destination arrays.
        if sparse is False and not graph_final:
            return generator_tile_bytes(state_width, move_count)
        return 0
    edge_directory_bytes = getattr(structure, "edge_directory_bytes_per_parent", 0)

    # Use the same explicit tiles for numeric, inverse and recorded plans.
    # Unknown local capacities leave the shared-slot implementation available.
    shard_counts = range(1, MAX_LOGICAL_SHARDS + 1) if shard_count is None else (shard_count,)
    shard_options = {}
    for count in shard_counts:
        cache = plan_collector_cache(count, rank_count, tensorcore_info)
        if cache.fits(tensorcore_info):
            shard_options[count] = cache
    if not shard_options:
        raise GeometryCapacityError("S3 scatter tiles exceed available TensorCore VMEM or SMEM")

    def maximum_named_width():
        # Use the same representation for a 'max' query and a numeric
        # refusal. An unpinned transfer can start at one wire tile.
        return _maximum_named_beam_width(
            rank_count=rank_count, move_count=move_count, state_width=state_width,
            parents_per_slot=parents_per_slot, shard_count=shard_count,
            hbm_budget_bytes=hbm_budget_bytes, weights_bytes=weights_bytes, reuse_frontier=reuse_frontier,
            window_payload=minimum_payload, logical_width=logical_width,
            final_chunk_width=final_chunk_width or 128, edge_directory_bytes=edge_directory_bytes,
            graph_final=graph_final, allowed_shards=shard_options,
            table_options=tuple((size - min_table, generator_bytes(sparse)) for sparse, size in tables))

    if maximum_requested:
        beam_width = maximum_named_width()

    local_beam = _ceil_div(beam_width, rank_count)
    # Estimate work from a common-depth frontier. Do not narrow K, its
    # storage or any admission check. This bound applies after exact final
    # dedup and balancing, never to the raw candidate or hit streams.
    if forward_depth is not None and (type(forward_depth) is not int or forward_depth < 0):
        raise ValueError('forward_depth must be a nonnegative integer')
    # Bare geometries can size prefilled multi-root replays. Only a
    # graph-aware single-root call supplies this growth certificate.
    possible = (beam_width if structure is None else
                _input_envelope(beam_width, move_count, forward_depth, structure)[0])
    # Keep one legal runner shape for a zero-step query.
    live_rows = max(1, _ceil_div(possible, rank_count))
    edges = structure.max_edges(live_rows) if graph_final else None
    narrow_csr = (graph_final and not structure.extended_edges and structure.layout == "csr"
                  and move_count == structure.action_images)
    if getattr(structure, 'extended_edges', False):
        # Work scales with live edges; K, storage and balance continue
        # to count vertices. The two quantities can differ in either direction.
        live_rows = max(1, structure.producer_rows(live_rows))
    frontier_capacity = _ceil_div(local_beam, 128) * 128
    arena_count = 1 if reuse_frontier else 2
    storage_width = CUBE555_PACKED_BYTES if reuse_frontier else state_width
    frontier_bytes, fixed_array_bytes = _fixed_array_bytes(
        rank_count, move_count, state_width, frontier_capacity, reuse_frontier, logical_width,
        graph_final=graph_final)
    fixed_bytes = fixed_array_bytes + weights_bytes
    if hbm_budget_bytes is not None and frontier_bytes + weights_bytes > hbm_budget_bytes:
        layout = 'the packed frontier' if reuse_frontier else 'the two padded frontiers'
        raise GeometryCapacityError(
            f'beam {beam_width} needs at least {frontier_bytes + weights_bytes:,} bytes per '
            f'rank for {layout} and weights, budget {hbm_budget_bytes:,}')

    if expected_full_layers is not None and (
            type(expected_full_layers) not in (int, float)
            or not isfinite(expected_full_layers) or expected_full_layers < 0):
        raise ValueError('expected_full_layers must be finite and nonnegative')

    # Any whole number of parents can fill the physical scan. Wider
    # than a complete input buys no further ring reduction here. Explicit
    # and measured shapes can keep additional rows for scorer tiling.
    largest_useful = min(last_parent, live_rows)

    # A request refers to the OUTPUT of this depth, one level beyond
    # the parent scorer. No padded row or impossible graph state needs
    # to drive the automatic balanced transfer width.
    outputs = (beam_width if structure is None else _input_envelope(
        beam_width, move_count, None if forward_depth is None else forward_depth + 1, structure)[0])
    preferred_chunk = _chunk_size(outputs, rank_count)
    wave_per_parent = rank_count * move_count
    phase_refusal = None
    peaks = {}

    def compact_legal(parents, logical):
        if logical is None:
            return _logical_parents_per_slot is None
        return (narrow_csr and type(logical) is int and parents < logical <= local_beam
                and logical * move_count <= 0xffffffff
                and structure.max_edges(logical) <= parents * move_count
                and _logical_parents_per_slot in (None, logical)
                and (parents_per_slot is None or _logical_parents_per_slot is not None))

    if _logical_parents_per_slot is not None and (
            parents_per_slot is None or not compact_legal(parents_per_slot, _logical_parents_per_slot)):
        raise GeometryCapacityError("incompatible CSR edge group for the requested parent range")

    def working_bytes(parents, window, logical):
        # Narrow CSR scans one ring at a time in lax.map. Include the
        # gathered parent tile and its two i32 prefix arrays while live.
        return payload(parents, window) + (logical or 0) * (state_width + 2 * 4)

    def admitted(shards, parents, window, transfer=final_chunk_width, *, extra=0, logical=None, source=0):
        nonlocal phase_refusal
        resident = max(_ceil_div(frontier_capacity, shards),
                       0 if _resident_bounds is None else _resident_bounds[shards])
        bank = max(128, next_power_of_two(resident + wave_per_parent * parents))
        if bank > _record_bank_limit(rank_count, shards):
            return None
        if (reuse_frontier and uses_split_paged_selection_geometry(shards, bank, beam_width)
                and min(beam_width, 2 * shards * bank) > 1 << 30):
            return None
        window_bytes = working_bytes(parents, window, logical) + source
        chunk = transfer or preferred_chunk
        while True:
            key = (shards, bank, window_bytes, chunk)
            if key not in peaks:
                phases = _device_array_phases(
                    rank_count=rank_count, move_count=move_count, state_width=state_width,
                    frontier_capacity=frontier_capacity, beam_width=beam_width,
                    shards=shards, bank=bank, weights_bytes=weights_bytes,
                    reuse_frontier=reuse_frontier, window_bytes=window_bytes,
                    logical_width=logical_width, final_chunk_width=chunk,
                    edge_directory_bytes=edge_directory_bytes, graph_final=graph_final)
                peaks[key] = max(phases, key=lambda phase: phase[1])
            phase, base = peaks[key]
            peak = phase, base + extra
            if hbm_budget_bytes is None or peak[1] <= hbm_budget_bytes:
                return resident, bank, peak[1], chunk
            # Only these two phase estimates can shrink with the transfer.
            # A measurement or explicit pin must be checked at its real width.
            if (transfer is None and chunk > 128
                    and peak[0] in ('final_requests', 'final_balance')):
                chunk //= 2
                continue
            if phase_refusal is None or peak[1] < phase_refusal[1]:
                phase_refusal = peak
            return None

    def size_window(shards, parents, extra, logical=None, source=0):
        rings = _ceil_div(live_rows, logical or parents)
        window = rings_per_consume or _window_size(rings)
        bounds = admitted(shards, parents, window, extra=extra, logical=logical, source=source)
        if bounds is None and rings_per_consume is None and window > 1:
            # Within one bank the reserved payload is monotone in W.
            # Keep as few dispatches and as little padding as possible.
            if admitted(shards, parents, 1, extra=extra, logical=logical, source=source) is not None:
                lo, hi = 1, window - 1
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if admitted(shards, parents, mid, extra=extra, logical=logical, source=source) is None:
                        hi = mid - 1
                    else:
                        lo = mid
                window = _ceil_div(rings, _ceil_div(rings, lo))
                bounds = admitted(shards, parents, window, extra=extra, logical=logical, source=source)
        return window, bounds

    def work_for(shards, bank, parents, window, resident, sparse, logical=None):
        rings = _ceil_div(live_rows, logical or parents)
        edge_index = 0
        if graph_final:
            # One lookup per byte of an encoded vertex, on the actual
            # 128-rounded producer width, before masking absent edges.
            calls = _ceil_div(rings, window) * window if window_scorer else rings
            positions = calls * _ceil_div(parents * move_count, 128) * 128 * logical_width
            if structure.layout == "csr":
                # Two offsets per row. Segment inversion adds the inclusive
                # prefix and a binary search per physical candidate. Extended
                # CSR scans the stored parent rank once, narrow CSR only L.
                if structure.extended_edges or logical:
                    span = logical or frontier_capacity
                    prefix_rows = calls * logical if logical else span
                    edge_index = (3 * prefix_rows +
                                  calls * parents * move_count * span.bit_length())
                else:
                    edge_index = 2 * calls * parents
        elif sparse is not None:
            positions = structure.s2_positions(
                state_width, parents, window, window_scorer=window_scorer, rings=rings)[int(sparse)]
        else:
            positions = 0
        return _layout_work(
            ranks=rank_count, beam=beam_width, live_rows=live_rows, moves=move_count,
            shards=shards, bank=bank, parents=parents, window=window, resident=resident,
            bins=score_bins, window_scorer=window_scorer, score_layout=score_layout,
            hash_positions=positions, sparse_s2=sparse, hamming_comparisons=_hamming_comparisons,
            logical_parents=logical, edges=edges, edge_index_positions=edge_index,
            collector_cache=shard_options[shards])

    def viable(timing):
        plan = timing.geometry
        if (plan.rank_count != rank_count or plan.beam_width != beam_width
                or plan.frontier_capacity != frontier_capacity
                or plan.frontier_arena_count != arena_count
                or plan.frontier_storage_bytes_per_row != storage_width
                or not valid_peer_wave(plan.s3_peer_batch_size)
                or (s3_peer_batch_size is not None and plan.s3_peer_batch_size != s3_peer_batch_size)
                or plan.shard_count not in shard_options
                or (plan.collector_cache is not None and plan.collector_cache != shard_options[plan.shard_count])
                or not 1 <= plan.parents_per_slot <= last_parent
                or not compact_legal(plan.parents_per_slot, plan.logical_parents_per_slot)
                or plan.max_live_candidates != plan.parents_per_slot * move_count
                or not 1 <= plan.rings_per_consume <= MAX_RINGS_PER_CONSUME
                or plan.final_chunk_width < 128 or plan.final_chunk_width & (plan.final_chunk_width - 1)
                or parents_per_slot not in (None, plan.parents_per_slot)
                or rings_per_consume not in (None, plan.rings_per_consume)
                or final_chunk_width not in (None, plan.final_chunk_width)
                or (hbm_budget_bytes is not None and max(timing.peak_bytes_by_rank) > hbm_budget_bytes)):
            return False
        bounds = admitted(plan.shard_count, plan.parents_per_slot, plan.rings_per_consume,
                          plan.final_chunk_width, logical=plan.logical_parents_per_slot,
                          source=generator_bytes(tables[0][0]))
        return bounds is not None and bounds[:2] == (plan.resident_reserve, plan.bank_capacity)

    chosen = _measured_choice(
        geometry_timings, target=timing_target, viable=viable, forward_depth=forward_depth,
        moves=move_count, beam=beam_width, exposure=expected_full_layers, structure=structure)
    if chosen is None and _measured_only:
        return None
    best = None
    best_cost = None
    if chosen is not None:
        # A timing target is bound to one hash mode at preparation.
        if len(tables) != 1:
            raise ValueError("measured geometry requires a bound S2 representation")
        best_extra = 0
        best_logical = chosen.logical_parents_per_slot
        best_work = work_for(chosen.shard_count, chosen.bank_capacity, chosen.parents_per_slot,
                             chosen.rings_per_consume, chosen.resident_reserve, tables[0][0], best_logical)
        s3_peer_batch_size = chosen.s3_peer_batch_size
        best = (chosen.shard_count, chosen.resident_reserve, chosen.parents_per_slot,
                chosen.bank_capacity, chosen.rings_per_consume, chosen.final_chunk_width)
    else:
        compact = ()
        if narrow_csr and parents_per_slot is None:
            compact = tuple(_csr_rings(structure, live_rows, move_count, last_parent))
        for shards in shard_options:
            if parents_per_slot is not None:
                parents_options = (parents_per_slot,)
            elif score_layout is not None:
                # Split lookup/head buffers vary with the exact parent count
                # and retained label width, even at constant pitch.
                parents_options = range(largest_useful, 0, -1)
            else:
                parents_options = _structural_parent_counts(
                    maximum=largest_useful, live_rows=live_rows, moves=move_count, ranks=rank_count,
                    beam=beam_width, shards=shards, frontier_capacity=frontier_capacity,
                    resident_floor=0 if _resident_bounds is None else _resident_bounds[shards],
                    edges=edges)
            ordinary = ((p, _logical_parents_per_slot) for p in parents_options)
            # Each list is separately ordered by nondecreasing ring count.
            # A rectangular lower bound must never prune compact CSR.
            for options in (ordinary, compact):
                for parents, logical in options:
                    rings = _ceil_div(live_rows, logical or parents)
                    if best_cost is not None:
                        admission = rings * shards * 8 * 128
                        required = live_rows * move_count if logical is None else edges
                        if admission + required > best_cost[0]:
                            break
                    for sparse, size in tables:
                        extra = size - min_table
                        window, bounds = size_window(shards, parents, extra, logical, generator_bytes(sparse))
                        if bounds is None:
                            continue
                        resident, bank, peak, chunk = bounds
                        work = work_for(shards, bank, parents, window, resident, sparse, logical)
                        cost = (*work.order, peak, shards, parents)
                        if best_cost is None or cost < best_cost:
                            best = shards, resident, parents, bank, window, chunk
                            best_cost = cost
                            best_extra, best_work, best_logical = extra, work, logical
    if best is None:
        budget = '' if hbm_budget_bytes is None else f' within {hbm_budget_bytes:,} bytes per rank'
        reason = (
            f'beam {beam_width:,} cannot fit its resident A/B and an aligned local and peer ring '
            f'with {min(shard_options)}..{max(shard_options)} shards per rank '
            f'and up to {MAX_BANK_CAPACITY:,} records per bank{budget}')
        # The histogram counts both A and B and the resident portion
        # of each sibling cannot exceed B after local and peer reserve.
        if beam_width > SIGNED_HISTOGRAM_LIMIT // 2:
            reason += (f'. The signed histogram counts both siblings: 2*R*S*B <= '
                       f'{SIGNED_HISTOGRAM_LIMIT:,}, so K cannot exceed '
                       f'{SIGNED_HISTOGRAM_LIMIT // 2:,} even before the ring reserve')
        if phase_refusal is not None:
            reason += (f'; source-phase {phase_refusal[0]} estimate '
                       f'{phase_refusal[1]:,} bytes per rank')
        if hbm_budget_bytes is not None and not maximum_requested:
            try:
                estimate = maximum_named_width()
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
        raise GeometryCapacityError(reason)
    (shard_count, resident_reserve, parents_per_slot, bank_capacity,
     rings_per_consume, final_chunk_width) = best
    max_live = parents_per_slot * move_count
    candidate_capacity = _candidate_pitch(max_live)
    stream3 = make_stream3_capacity_plan(
        rank_count=rank_count, shard_count=shard_count, candidate_capacity=candidate_capacity,
        max_live_candidates=max_live, bank_capacity=bank_capacity,
        resident_reserve=resident_reserve)

    core_bytes = fixed_bytes + best_extra + _resident_bytes(shard_count, bank_capacity)
    phases = _device_array_phases(
        rank_count=rank_count, move_count=move_count, state_width=state_width,
        frontier_capacity=frontier_capacity, beam_width=beam_width,
        shards=shard_count, bank=bank_capacity, weights_bytes=weights_bytes + best_extra,
        reuse_frontier=reuse_frontier,
        window_bytes=(working_bytes(parents_per_slot, rings_per_consume, best_logical)
                      + generator_bytes(best_work.sparse_s2)),
        logical_width=logical_width,
        final_chunk_width=final_chunk_width, edge_directory_bytes=edge_directory_bytes,
        graph_final=graph_final)
    deferred = 0
    if reuse_frontier and rank_count > 1:
        # Deficit ranks can postpone retirement without increasing the
        # admitted peak. Larger deficits use the same stream with early
        # retirement. Never require this optimization to fit a beam.
        balance = dict(phases)['final_balance']
        spare = max(size for _, size in phases) - balance
        requests = next_power_of_two(min(beam_width, 2 * shard_count * bank_capacity))
        wire_chunk = min(final_chunk_width, max(128, requests))
        if wire_chunk <= MAX_VARIABLE_CHUNK:
            deferred = deferred_response_rows(frontier_capacity, rank_count, wire_chunk,
                                              spare_bytes=spare)
        if deferred:
            phases += (('final_deferred', balance + 2 * PENDING_ROW_BYTES * deferred),)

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
        device_memory_phases=phases, deferred_response_rows=deferred,
        retained_label_bytes_per_parent=label_bytes(parents_per_slot, rings_per_consume),
        s3_peer_batch_size=s3_peer_batch_size,
        clean_bucket_bound=None if _resident_bounds is None else _resident_bounds[shard_count],
        reserve_certified=None if _resident_bounds is None else True,
        work=best_work, logical_parents_per_slot=best_logical, collector_cache=shard_options[shard_count])
