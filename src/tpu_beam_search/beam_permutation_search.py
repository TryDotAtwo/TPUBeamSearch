"""Prepare ordinary logical permutation graphs for the Pallas search driver."""

from copy import copy
from dataclasses import dataclass, replace
import os
from weakref import ref

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from . import beam_search_observations as _observations
from .beam_adjacency import AdjacencyGraph, AdjacencyStructure, GraphTransitions, successor_codes
from .beam_frontier_ring import MAX_RINGS_PER_CONSUME
from .beam_depth_driver import (
    BeamSearchResult,
    ReplayedSolution,
    ShardedSearchSession,
    SolvedExtraction,
    extract_solved_records,
    make_sharded_search_calls,
    make_sharded_search_state_templates,
    plan_sharded_search_budget,
    prepare_sharded_search_session,
    replay_sharded_search_result,
)
from .beam_k1_neighborhood import check_touch_budget, prepare_k1_neighborhood
from .beam_graph_structure import GraphStructure, analyse_permutations
from .beam_search_geometry import (
    GeometryCapacityError,
    PermutationSearchGeometry,
    _full_layer_limit,
    _record_bank_limit,
    next_power_of_two,
    plan_permutation_search_geometry,
)
from .beam_stream2 import PARENT_TILE_BYTES
from .beam_stream3_capacity import MAX_LOGICAL_SHARDS
from .beam_s4_histogram import score_histogram_width
from .beam_s4_ready import clean_ready_threshold
from .stream1_reference import apply_all_moves


class _ModelRef:
    """Compare live model objects without retaining another copy of their buffers."""

    def __init__(self, obj):
        self.ref = ref(obj)

    def __eq__(self, other):
        return isinstance(other, _ModelRef) and self.ref() is not None and self.ref() is other.ref()


def _available_plan_bytes(snapshots, resident_weight_bytes, requested):
    """Budget for a plan which already includes its replicated model.

    Count current allocations outside the model on *each* device. A user cap
    remains an independent upper limit. bytes_reserved is pool capacity, and
    peak_bytes_in_use can describe an earlier search, so neither is a live debit.
    """
    limits = [requested] if requested is not None else []
    for stats in snapshots:
        limit = int(stats.get("bytes_limit") or 0)
        if limit <= 0:
            continue
        used = int(stats.get("bytes_in_use") or 0)
        available = limit - max(0, used - resident_weight_bytes)
        if available <= 0:
            raise ValueError("no device bytes left for a new search on at least one rank")
        limits.append(available)
    return min(limits, default=None)


def _geometry_target(mesh, generators, goal, score_ring, weights, options):
    # Timings are process-local and tied to the loaded program and model.
    # Be conservative when a custom scorer or a mutable leaf cannot be bound.
    leaves, tree = jax.tree.flatten(weights)
    if any(not isinstance(leaf, jax.Array) for leaf in leaves):
        return None
    try:
        model = (_ModelRef(score_ring), tree, tuple(map(_ModelRef, leaves)))
    except TypeError:
        return None
    switches = sorted((k, v) for k, v in os.environ.items() if k.startswith("TPUBS_EXPERIMENTAL_"))
    graph = generators.identity() if isinstance(generators, AdjacencyGraph) else generators.tobytes()
    if graph is None:
        return None  # No stable, caller-independent identity for executable transitions.
    return (tuple(mesh.devices.flat), model, graph, goal.tobytes(),
            options, tuple(switches))


def _byte_state(values, name):
    state = np.asarray(values)
    if (state.ndim != 1 or not np.issubdtype(state.dtype, np.integer)
            or np.any(state < 0) or np.any(state > 255)):
        raise ValueError(f'{name} must be a one-dimensional state of integer bytes')
    return state.astype(np.uint8)


def _validated_start(start, goal, structure, codec=None):
    start = _byte_state(start, 'start')
    if start.shape != goal.shape:
        raise ValueError('start must match the logical goal width')
    if not np.array_equal(np.sort(start), np.sort(goal)):
        raise ValueError('start byte multiset must match the goal')
    if structure is not None:
        structure.check_start(start, goal)
    if codec is not None:
        from .beam_cube555_frontier_codec import padded_orbit_state, validate_cube555_frontier_state

        validate_cube555_frontier_state(padded_orbit_state(start), codec)
    return start


def _collected_solution_order(solution):
    hit = solution.path.hit
    lo0, lo1, hi0, hi1 = hit.solution_hash
    return (len(solution.path.moves), hit.rank, hit.depth, hit.parent.parent_idx,
            hit.parent.route_packed, lo0 | (lo1 << 32), hi0 | (hi1 << 32), hit.suffix_id)


def _select_first_hit(result, neighborhood):
    """Apply the native single-winner order, distinct from bucket collection."""
    solved = result.solved
    if result.status != 'stop':
        # Keep diagnostic counts and the device arena on fatal/overflow, but
        # never publish a path from the rejected attempt.
        return result._replace(solved=solved._replace(hits=()))
    if not solved.hits:
        raise ValueError('first-solution stop without a solved record')

    def order(hit):
        # This entry supports immediate and K1 hits. A K2 suffix needs a
        # separate table and must not silently receive a zero-length score.
        if hit.suffix_id != 0:
            raise ValueError('a nonempty suffix ID requires the K2 suffix table')
        total = hit.depth
        if neighborhood is not None:
            try:
                total += len(neighborhood.suffix_by_hash[hit.solution_hash])
            except KeyError as exc:
                raise ValueError('solved touch hash is absent from the K1 neighborhood') from exc
        return (total, hit.parent.parent_idx, hit.parent.route_packed,
                hit.solution_hash[::-1], hit.suffix_id, hit.rank)

    winner = min(solved.hits, key=order)
    return result._replace(solved=solved._replace(hits=(winner,)))


class _BoundedSolutionCollection:
    """Host policy for one search. Hits from an uncommitted depth are staged."""

    def __init__(self, *, extra_depths, max_solutions, rank_count, move_count, replay):
        self.extra_depths = extra_depths
        self.max_solutions = max_solutions
        self.move_count = move_count
        self.replay = replay
        self.first_hit_depth = None
        self.attempted = (0,) * rank_count
        self.overflow = (False,) * rank_count
        self.accepted = {}
        self.pending = {}

    def record_attempts(self, controls):
        self.attempted = tuple(total + int(row[0]) for total, row in zip(self.attempted, controls, strict=True))
        self.overflow = tuple(prior or bool(row[1]) for prior, row in zip(self.overflow, controls, strict=True))

    def stage_depth(self, current, state, controls):
        depth = current.depth + 1
        if np.any(controls[:, 2]):
            self.record_attempts(controls)
            solved = extract_solved_records(state, max_solution_depth=depth, move_count=self.move_count)
            result = BeamSearchResult(current, state, 'stop', current.depth, solved)
            solutions = sorted(self.replay(result), key=_collected_solution_order)
            if self.first_hit_depth is None:
                self.first_hit_depth = depth
            for solution in solutions:
                moves = solution.path.moves
                if moves not in self.accepted:
                    self.pending.setdefault(moves, solution)
                if len(self.accepted) + len(self.pending) == self.max_solutions:
                    return 'collection_capacity'
        if self.first_hit_depth is not None and depth - self.first_hit_depth >= self.extra_depths:
            return 'collection_window'
        return None

    def finish_depth(self, status):
        if status in ('published', 'exhausted', 'collection_capacity', 'collection_window'):
            self.accepted.update(self.pending)
        self.pending.clear()

    @property
    def solutions(self):
        return tuple(self.accepted.values())

    def extraction(self):
        return SolvedExtraction(tuple(solution.path.hit for solution in self.accepted.values()),
                                self.attempted, self.overflow)


@dataclass(frozen=True, eq=False, repr=False)
class PermutationSearchSession:
    """Reusable preparation for serial searches from independent host states."""

    _session: ShardedSearchSession
    _generators: np.ndarray | AdjacencyGraph
    _goal: np.ndarray
    _max_steps: int
    geometry: PermutationSearchGeometry
    _collect_limits: tuple[int, int] | None = None
    _first: bool = False
    geometry_timing_target: object = None
    _first_request: object = None
    structure: GraphStructure | AdjacencyStructure | None = None
    sparse_s2: bool = False
    frontier_reader: str | None = None
    reader_intermediate_bytes_per_rank: int = 0
    coordinate_projection: object = None
    hamming_work: dict | None = None

    def tune_paged_gather(self, published, *, apply=True):
        """Choose a reader for subsequent windows of this prepared session.

        Call on a live, accepted full frontier between serial searches or
        before advancing a depth. Calibration reads one window and neither
        donates storage nor invokes the scorer. No tuning runs at startup.
        """
        from .beam_timing import paired_interleaved_measure

        block = self._session.calls.frontier_calls.consumer_block
        tune = getattr(block, 'tune_gather', None)
        if tune is None:
            return dict(selected='configured', reason='fixed_or_ineligible')
        storage = getattr(published, 'storage', None)
        if (storage is None or storage.locator.shape != (
                self.geometry.rank_count, self.geometry.frontier_capacity)):
            raise ValueError('expected paged frontier with the prepared mesh and capacity')
        if sum(published.counts) != self.geometry.beam_width:
            return dict(selected='configured', reason='frontier_not_full')
        if self._first_request is not None:
            self._first_request.take()  # A live calibration changes the prepared reader.
        return tune(storage, published.counts, paired_interleaved_measure, apply=apply)

    def verify_frontier(self, start, published):
        """Check links and replay every live final row, outside the timed search.

        This explicitly reads the accepted frontier. It verifies consistency
        and surplus placement, not optimality of the selected score keys.
        """
        from .beam_history import decode_extended_edge, replay_history_slice

        root = (self._generators.encode(start) if isinstance(self._generators, AdjacencyGraph)
                else _byte_state(start, 'start'))
        if root.shape != self._goal.shape:
            raise ValueError('start must match the logical goal width')
        if hasattr(published, 'root') and not np.array_equal(root, published.root):
            raise ValueError('wrong root for this published frontier')
        ranks = self.geometry.rank_count
        history = published.history
        history.wait_for_transfers()
        lengths = history._published_lengths()
        if (len(lengths) != ranks or any(len(row) != published.depth for row in lengths)):
            raise ValueError('history length does not match publication')
        root_rank = getattr(published, 'root_rank', 0)
        previous = np.arange(ranks) == root_rank
        checks = []
        for depth, counts in enumerate(zip(*lengths, strict=True), start=1):
            if sum(counts) > self.geometry.beam_width or max(counts) - min(counts) > 1:
                raise ValueError(f'invalid publication counts at depth {depth}')
            births = np.zeros(ranks, dtype=np.int64)
            moved = 0

            def visit(rank, parents, routes):
                nonlocal moved
                sources = routes >> 16
                if isinstance(self._generators, AdjacencyGraph) and self._generators.structure.extended_edges:
                    parents, _ = decode_extended_edge(parents, routes, move_count=len(self._generators))
                if (np.any(sources >= ranks) or np.any(((routes >> 8) & 255) >= ranks)
                        or np.any((routes & 255) >= len(self._generators))
                        or np.any(parents >= previous[sources])):
                    raise ValueError(f'invalid parent or route at depth {depth}, rank {rank}')
                births[:] += np.bincount(sources, minlength=ranks)
                moved += int(np.count_nonzero(sources != rank))

            digest = history.ordered_link_digest(depth, counts, visit=visit)
            if moved != int(np.maximum(births - counts, 0).sum()):
                raise ValueError(f'non-surplus balance at depth {depth}')
            previous = np.asarray(counts, dtype=np.uint64)
            checks.append(dict(depth=depth, count=int(sum(counts)), moved=moved,
                               history_sha256=digest))
        if not np.array_equal(previous, published.counts):
            raise ValueError('last history layer does not match the final frontier')
        # Match a delivery chunk to bound host replay and device readback.
        # Follow the host's original operation table, independently of
        # the chosen device encoding. When IDs are sparse, sort one
        # uint32 per accepted row instead of allocating a bit per vertex.
        live = int(sum(published.counts))
        seen = accepted = None
        directed = isinstance(self._generators, AdjacencyGraph)
        if directed:
            vertices = self._generators.structure.vertex_count
            bitmap_bytes = (vertices + 7) // 8
            if live * np.dtype(np.uint32).itemsize < bitmap_bytes:
                accepted = np.empty(live, np.uint32)
                offset = 0
            else:
                seen = np.zeros(bitmap_bytes, np.uint8)
            smallest, greatest = vertices, -1
        width = self.geometry.final_chunk_width
        if self.coordinate_projection is not None:
            # Limit logical replay scratch to the bytes in one physical
            # chunk, or one row when even that is larger.
            width = max(1, width * self.geometry.frontier_storage_bytes_per_row // root.size)
        for rank, count in enumerate(published.counts):
            for first in range(0, count, width):
                stop = min(count, first + width)
                expected = replay_history_slice(
                    history, root, root_rank, self._generators, published.depth,
                    ranks, rank, first, stop)
                if hasattr(published, 'read_rank'):
                    actual = published.read_rank(rank, np.arange(first, stop, dtype=np.int32))
                else:
                    actual = published.frontiers[rank][first:stop]
                actual = np.asarray(actual)[:, :root.size]
                if not np.array_equal(expected, actual):
                    offset, column = np.argwhere(expected != actual)[0]
                    raise ValueError(f'frontier mismatch at depth {published.depth}, rank {rank}, '
                                     f'row {first + offset}, byte {column}')
                if directed:
                    ids = np.ascontiguousarray(expected).view("<u4").reshape(-1) - np.uint32(1)
                    if accepted is not None:
                        accepted[offset:offset + len(ids)] = ids
                        offset += len(ids)
                    else:
                        index = ids >> 3
                        bit = (np.uint32(1) << (ids & 7)).astype(np.uint8)
                        if len(np.unique(ids)) != len(ids) or (seen[index] & bit).any():
                            raise ValueError('duplicate vertex in the published frontier')
                        np.bitwise_or.at(seen, index, bit)
                    smallest = min(smallest, int(ids.min()))
                    greatest = max(greatest, int(ids.max()))
        if accepted is not None:
            accepted.sort()
            for first in range(1, live, width):
                stop = min(live, first + width)
                if np.any(accepted[first:stop] == accepted[first - 1:stop - 1]):
                    raise ValueError('duplicate vertex in the published frontier')
        report = dict(final_rows=live, logical_bytes_per_row=int(root.size),
                      checked_links=sum(item["count"] for item in checks), layers=checks)
        if directed:
            report.update(distinct_vertices=report["final_rows"],
                          vertex_range=[smallest, greatest] if greatest >= 0 else None)
        return report

    def search(self, start, *, history_directory=None, on_depth=None,
               on_gather_choice=None, _gather_prior=None,
               _packed_ram=None) -> tuple[BeamSearchResult, tuple[ReplayedSolution, ...]]:
        """Return the ordinary search result and byte-verified logical paths.

        ``history_directory`` optionally retains accepted history in unique
        file-backed storage beneath that directory, instead of accumulating
        the preceding generations in anonymous host RAM. It is a runtime
        storage choice and does not change compiled search shapes. If wide
        links exceed available RAM, the same five-byte format used for
        bounded files can retain the complete horizon in RAM when it fits.
        A callback in ``on_depth`` requests synchronized per-depth timings,
        including the pending history copy. Such runs are not training
        observations for untouched searches. An explicit on_gather_choice callback
        requests one paired reader calibration before the first saturated input.
        Its build and verification are outside the layer timer and inside search.
        """
        if on_depth is not None and not callable(on_depth):
            raise TypeError("on_depth must be callable")
        if self.coordinate_projection is not None:
            start = _byte_state(start, 'start')
            compact = self.coordinate_projection.encode(start)
            device_start = _validated_start(compact, self.coordinate_projection.goal, self.structure,
                                            self._session.frontier_codec)
        else:
            start = (self._generators.encode(start) if isinstance(self._generators, AdjacencyGraph)
                     else _validated_start(start, self._goal, self.structure, self._session.frontier_codec))
            device_start = start

        def replay(result):
            solutions = replay_sharded_search_result(
                result, start, self._generators, self._goal,
                k1_neighborhood=self._session.k1_neighborhood)
            if any(not item.replay.reached_goal or len(item.path.moves) > self._max_steps
                   for item in solutions):
                raise ValueError('solution failed exact logical replay or exceeded max_steps')
            return solutions

        collection = None
        if self._collect_limits is not None:
            extra_depths, max_solutions = self._collect_limits
            collection = _BoundedSolutionCollection(
                extra_depths=extra_depths, max_solutions=max_solutions, rank_count=self.geometry.rank_count,
                move_count=self._session.calls.frontier_calls.move_count, replay=replay)
        clock = self._first_request.take() if self._first_request is not None else None
        extra = {} if on_depth is None else {'on_depth': on_depth}
        if _packed_ram is None and history_directory is None:
            from .beam_history_budget import plan_history
            _packed_ram = plan_history(
                self.geometry, actions=len(self._generators), depth=self._max_steps,
                structure=self.structure).mode == 'packed_ram'
        if _packed_ram:
            # Storage now includes synchronous validation and packing. Such
            # a request cannot teach the asynchronous transfer selector.
            clock = None
            extra['packed_ram'] = True
        restore = None
        if on_depth is not None or on_gather_choice is not None or _gather_prior is not None:
            clock = None
        if on_gather_choice is not None or _gather_prior is not None:
            if on_gather_choice is not None and not callable(on_gather_choice):
                raise TypeError('on_gather_choice must be callable')
            pending = True

            def before_depth(current):
                nonlocal pending, restore
                if pending and sum(current.counts) == self.geometry.beam_width:
                    pending = False
                    if on_gather_choice is not None:
                        on_gather_choice(dict(self.tune_paged_gather(current),
                                              input_depth=int(current.depth)))
                    else:
                        block = self._session.calls.frontier_calls.consumer_block
                        activate = getattr(block, 'activate_alternative', None)
                        if activate is not None:
                            choose = _gather_prior(int(current.depth))
                            if callable(choose):
                                # No reader is changed by the comparison. Only
                                # install the posterior decision for this task.
                                choose = choose(lambda: self.tune_paged_gather(current, apply=False))
                            if choose:
                                restore = activate()

            extra['before_depth'] = before_depth
        try:
            result = self._session._search_from_root(
                device_start, at_goal=np.array_equal(start, self._goal), history_directory=history_directory,
                solution_collection=collection, stop_on_depth_hit=self._first and self.geometry.rank_count > 1,
                **extra)
        finally:
            # Evidence on this request's full inputs does not cover a later
            # root or the next ramp, even when the session is reused.
            if restore is not None:
                restore()
        if self._first:
            result = _select_first_hit(result, self._session.k1_neighborhood)
        solutions = (replay(result) if collection is None or result.status == 'already_at_goal'
                     else collection.solutions)
        if self.coordinate_projection is not None:
            from .beam_final_publication import ProjectedBeamDepth
            root = start.copy()
            root.flags.writeable = False
            result = result._replace(published=ProjectedBeamDepth(
                result.published, self.coordinate_projection, root, getattr(result.published, "root_rank", 0)))
        _observations.remember(self, clock, start, result, solutions)
        return result, solutions


def local_tpu_mesh():
    """Use all TPU chips of a single host. Publication requires addressable ranks."""
    devices = tuple(jax.devices())
    if not devices or any(device.platform != 'tpu' for device in devices):
        raise RuntimeError('No TPU backend. Use a TPU runtime or pass an explicit interpreter mesh.')
    if jax.process_count() != 1 or len(devices) != jax.local_device_count():
        raise ValueError('This search requires a single host with all TPU ranks addressable.')
    return Mesh(np.asarray(devices), ('core',))


@dataclass(frozen=True)
class PermutationCapacityEstimate:
    """Static admission bound. There are no device calls or search state here."""
    geometry: PermutationSearchGeometry
    structure: GraphStructure | AdjacencyStructure
    sparse_s2: bool
    full_input_layers_upper_bound: int
    coordinate_projection: object = None
    hamming_work: dict | None = None


@dataclass(frozen=True)
class _PreparedLayout:
    """Host plan. Do not stage parameters or create JITs for a losing layout."""
    geometry: PermutationSearchGeometry
    structure: object
    hamming_work: dict | None
    launch: object


def _smaller_projection(full, compact):
    """A structural preference only. Never equate HBM or comparisons with elapsed time."""
    wide, small = full.geometry, compact.geometry
    if wide.work is None or small.work is None:
        return False
    return (small.frontier_storage_bytes_per_row < wide.frontier_storage_bytes_per_row
            and small.estimated_device_peak_bytes_per_rank <= wide.estimated_device_peak_bytes_per_rank
            and small.work.hash_positions <= wide.work.hash_positions
            and small.work.score_positions <= wide.work.score_positions
            and small.work.order <= wide.work.order
            and all(compact.hamming_work[k] <= full.hamming_work[k]
                    for k in ("comparisons", "state_operands", "table_bytes")))


def prepare_graph_search(graph, goal, *args, **options):
    """Prepare an AdjacencyGraph, an ImplicitGraph or permutation actions.

    For directed graphs, call session.search(vertex_id). The returned
    moves index outgoing rows in original order. Use graph.vertex_path
    to recover the vertex list. For permutations use a logical byte root.
    A directed graph defaults to a single answer unless a caller requested
    raw hits, a different stop rule or an explicit collection policy.
    """
    if isinstance(graph, AdjacencyGraph) and not any(
            key in options for key in ("solution_mode", "stop_on_found", "solved_capacity")):
        options["solution_mode"] = "first"
    return prepare_permutation_search(graph, goal, *args, **options)


def estimate_permutation_capacity(generators, goal, score_ring=None, weights=None, *, max_steps, **options):
    """Estimate the largest named-buffer beam without allocating a frontier.

    Takes the same placement and scorer options as prepare_permutation_search.
    With no explicit memory budget, every TPU must report its current use and
    limit. Compilation, XLA scratch and execution at this width remain untested.
    """
    return prepare_permutation_search(
        generators, goal, score_ring, weights, max_steps=max_steps,
        beam_width='max', _capacity_only=True, **options)


def prepare_permutation_search(generators, goal, score_ring=None, weights=None, *, mesh=None, beam_width,
                               max_steps, score_scale=None, score_max_q=None,
                               touch_bfs_radius=0, touch_bfs_max_entries=1_048_576,
                               parents_per_slot=None, shard_count=None, rings_per_consume=None,
                               final_chunk_width=None, zobrist_seed=0x555E4,
                               hbm_budget_bytes=None, stop_on_found=True,
                               sparse_s2=None, interpret=False, reuse_frontier=None,
                               s3_peer_batch_size=None, packed_frontier_moves=None,
                               solution_mode=None, collect_extra_depths=1,
                               max_collected_solutions=2000, solved_capacity=None,
                               score_mode='parent_q', geometry_timings=(), expected_full_layers=None,
                               coordinate_layout="auto", _delivery_evidence=None, _capacity_only=False):
    """Bind a logical graph, scorer and static search plan to one local mesh.

    Row ``m`` of ``generators`` applies move ``m`` as ``state[generators[m]]``.
    Omit both scorer and weights for exact Hamming keys on the logical
    children. This default uses scale one and one bin per possible distance.
    Automatic Hamming considers a lossless coordinate quotient for repeated
    or constant positions. Set coordinate_layout to "full" to retain direct
    position storage or "projected" to require a reduction. Solutions use
    the original moves. Use published.read_rank on a projected frontier.
    A supplied model retains scale 1024 and maximum Q 300 unless overridden.
    In ``score_mode='parent_q'``, ``score_ring(parents, weights)`` receives
    logical parent rows and returns ``[padded_parents, move_count]`` scores.
    In ``score_mode='scalar_children'``, it receives logical child rows for one
    ring across the mesh, in parent-major and move-minor order, and returns
    ``[children]`` or ``[children, 1]``. Both modes return floating scores or
    prequantized uint32 keys, where smaller is better. Live keys must fit the
    configured score range.
    The total move budget and optional K1 radius are fixed across searches.
    The K1 entry limit bounds the full inverse move tree. With sparse_s2=None,
    the planner ranks both exact hash layouts jointly with each admitted
    producer shape and table size. Explicit True/False pins the method.
    Explicit ``solution_mode='first'`` or ``'collect'`` takes precedence over
    ``stop_on_found``. First returns one replayed path. Multiple ranks drain
    the first successful depth and choose by total length, parent, route,
    Hash128, suffix and rank. A single rank keeps its ring-level stop.
    Collect stops before publication when the number of
    unique replayed paths reaches ``max_collected_solutions`` or the search
    has processed ``collect_extra_depths`` forward depths after its first hit.
    ``solved_capacity`` separately bounds the raw hits on each rank. In
    bounded collect it applies per depth. For a directed graph, automatic
    first stores just the rank winner and counts all its attempted hits.
    Other explicit solution modes default to 1024 entries per rank. With
    ``solution_mode=None`` the default is 128.
    Unspecified geometry is sized from the beam, mesh and local/peer reserve.
    Fresh preparations can reuse matched complete requests on this process,
    while the corresponding in-memory result histories are alive. Only a
    faster option with identical ordered links can replace the calculated
    shape. Explicit axis choices take precedence. No extra search is issued.
    Optional GeometryTiming observations are ordered control first and scoped
    by session.geometry_timing_target. Use matched, verified full layers for
    the same inputs. expected_full_layers may describe observed reuse within
    the next search. Without it, pricing covers zero through the growth limit.
    An optional per-device HBM budget checks the known buffers before allocation.
    ``s3_peer_batch_size`` optionally sets the number of remote peers per S3 wave.
    ``reuse_frontier=None`` admits a single orbit-packed arena when it saves
    peak storage without growing S2 work, or the wide plan cannot fit. Pin
    True or False to require a particular representation. The installed search
    may also reuse verified complete-request costs across equivalent layouts
    that preserve scorer inputs and S3 ownership. Gather paged rows from
    the current published depth with ``read_rank``. Advancing the session
    consumes its storage; the committed history remains available for recovery.
    ``packed_frontier_moves`` applies moves directly to packed words in this arena.
    """
    prepare_started = _observations.perf_counter()
    if coordinate_layout not in ("auto", "full", "projected"):
        raise ValueError('coordinate_layout must be auto, full or projected')
    if _capacity_only and (type(beam_width) is not str or beam_width != 'max'):
        raise ValueError("capacity estimation requires beam_width='max'")
    if not _capacity_only and type(beam_width) is str and beam_width == 'max':
        raise ValueError(
            "beam_width='max' requires full-step capacity verification; "
            'inspect plan_permutation_search_geometry for the named-array limit '
            'and prepare a numeric beam_width')
    explicit = isinstance(generators, AdjacencyGraph)
    if explicit:
        if (score_ring is not None or weights is not None or score_mode != 'parent_q'
                or score_scale is not None or score_max_q is not None):
            raise ValueError('supply vertex scores in AdjacencyGraph')
        if reuse_frontier or packed_frontier_moves or sparse_s2 or touch_bfs_radius:
            raise ValueError('permutation codecs, delta hashes and touch BFS require permutations')
        reuse_frontier = sparse_s2 = packed_frontier_moves = False
        goal = generators.encode(goal)
        state_len = goal.size
        score_ring, weights = successor_codes, generators.transition_table()
        score_scale, score_max_q = 1, generators.priority_limit
    else:
        goal = _byte_state(goal, 'goal')
        state_len = goal.size
        # Four bytes of a response row carry the destination index.
        logical_limit = PARENT_TILE_BYTES - np.dtype(np.uint32).itemsize
        if not 1 <= state_len <= np.iinfo(np.int32).max:
            raise ValueError('goal must have a positive logical width addressable by int32 moves')
        generators = np.asarray(generators)
        if (generators.ndim != 2 or generators.shape[1] != state_len
                or not 1 <= generators.shape[0] <= 256
                or not np.issubdtype(generators.dtype, np.integer)
                or not np.all(np.sort(generators, axis=1) == np.arange(state_len))):
            raise ValueError('generators must be nonempty integer permutations of the logical positions')
        generators = generators.astype(np.int32)
        if reuse_frontier is True or packed_frontier_moves is True:
            from .beam_cube555_frontier_codec import CUBE555_LOGICAL_BYTES
            logical_limit = min(logical_limit, CUBE555_LOGICAL_BYTES)

    def plan(reduction, *, same=None, evidence=_delivery_evidence):
        # All physical alternatives get identical user constraints. The
        # first timer starts before planning, including a refused layout.
        return _prepare_representation(
            generators, goal, score_ring, weights, reduction, prepare_started,
            mesh=mesh, beam_width=beam_width, max_steps=max_steps, score_scale=score_scale,
            score_max_q=score_max_q, touch_bfs_radius=touch_bfs_radius,
            touch_bfs_max_entries=touch_bfs_max_entries,
            parents_per_slot=parents_per_slot if same is None else same.parents_per_slot,
            shard_count=shard_count if same is None else same.shard_count,
            rings_per_consume=rings_per_consume if same is None else same.rings_per_consume,
            final_chunk_width=final_chunk_width, zobrist_seed=zobrist_seed,
            hbm_budget_bytes=hbm_budget_bytes, stop_on_found=stop_on_found, sparse_s2=sparse_s2,
            interpret=interpret, reuse_frontier=reuse_frontier, s3_peer_batch_size=s3_peer_batch_size,
            packed_frontier_moves=packed_frontier_moves, solution_mode=solution_mode,
            collect_extra_depths=collect_extra_depths, max_collected_solutions=max_collected_solutions,
            solved_capacity=solved_capacity, score_mode=score_mode, geometry_timings=geometry_timings,
            expected_full_layers=expected_full_layers, _delivery_evidence=evidence,
            coordinate_reference=(same, _delivery_evidence) if same is not None else None,
            window_pinned=rings_per_consume is not None, _capacity_only=_capacity_only)

    def activate(option):
        return option if _capacity_only else option.launch()

    if explicit or score_ring is not None or weights is not None or score_mode != "parent_q":
        if coordinate_layout == "projected":
            raise ValueError("coordinate projection requires permutation Hamming scoring")
        if not explicit and state_len > logical_limit:
            raise ValueError(f'custom scoring requires the full logical width within {logical_limit} bytes')
        return activate(plan(None))
    if coordinate_layout == "full":
        if state_len > logical_limit:
            raise ValueError(f'full coordinates require {state_len} bytes, physical limit {logical_limit}')
        return activate(plan(None))

    from .beam_coordinate_projection import build_projection
    if state_len > logical_limit or coordinate_layout == "projected":
        reduction = build_projection(generators, goal)
        reduced = state_len if reduction is None else reduction.goal.size
        if reduced > logical_limit:
            raise ValueError(f'logical width {state_len} requires {reduced} coordinates '
                             f'after exact projection, physical limit {logical_limit}')
        if reduction is None:
            raise ValueError("no exact position reduction for the supplied actions and labels")
        return activate(plan(reduction))

    try:
        full = plan(None)
    except GeometryCapacityError as original:
        reduction = build_projection(generators, goal)
        if reduction is None:
            raise
        try:
            compact = plan(reduction)
        except GeometryCapacityError as reduced:
            raise GeometryCapacityError(f'{original}. Projected layout: {reduced}') from original
        return activate(compact)

    # The existing analysis already identifies every reducible class.
    # Avoid another orbit traversal when all coordinates are independent.
    structure = full.structure
    if not (structure.fixed_positions or structure.equal_positions or structure.aligned_orbits):
        return activate(full)
    reduction = build_projection(generators, goal)
    if reduction is None:
        return activate(full)
    alternative = copy(_delivery_evidence)
    try:
        # An inverse capacity query allows a new logical schedule. For
        # an ordinary search preserve the ring, A/B and tie traversal.
        compact = plan(reduction, same=None if _capacity_only else full.geometry,
                       evidence=alternative)
    except GeometryCapacityError:
        return activate(full)
    wide, small = full.geometry, compact.geometry
    if _capacity_only:
        return compact if small.beam_width > wide.beam_width else full
    # A different physical window requires a matched comparison against
    # the admitted full layout. Its logical ring boundaries stay fixed.
    if (wide.rings_per_consume != small.rings_per_consume and
            not (alternative is not None and alternative.decision.get("matched_full_layout"))):
        return activate(full)
    if (any(getattr(wide, field) != getattr(small, field) for field in (
            'rank_count', 'beam_width', 'shard_count', 'parents_per_slot', 'logical_parents_per_slot',
            'bank_capacity', 'frontier_capacity',
            'candidate_capacity', 'receive_capacity'))
            or (wide.reserve_certified and not small.reserve_certified)):
        return activate(full)
    prefer = _smaller_projection(full, compact)
    if _delivery_evidence is not None:
        prefer = _delivery_evidence.choose_coordinates(wide, alternative, small, prefer)
    return activate(compact if prefer else full)


def _prepare_representation(
        public_moves, public_goal, score_ring, weights, projection, prepare_started, *,
        mesh, beam_width, max_steps, score_scale, score_max_q, touch_bfs_radius, touch_bfs_max_entries,
        parents_per_slot, shard_count, rings_per_consume, final_chunk_width, zobrist_seed,
        hbm_budget_bytes, stop_on_found, sparse_s2, interpret, reuse_frontier, s3_peer_batch_size,
        packed_frontier_moves, solution_mode, collect_extra_depths, max_collected_solutions,
        solved_capacity, score_mode, geometry_timings, expected_full_layers, _delivery_evidence,
        coordinate_reference, window_pinned, _capacity_only):
    explicit = isinstance(public_moves, AdjacencyGraph)
    generators, goal = ((public_moves, public_goal) if projection is None else
                        (projection.generators, projection.goal))
    state_len = goal.size
    # A high-degree row spans consecutive 256-wide groups. The table
    # retains its original degree for validation and path reconstruction.
    move_count = weights.move_count if explicit else generators.shape[0]
    if reuse_frontier is not None and type(reuse_frontier) is not bool:
        raise ValueError('reuse_frontier must be True, False or None')
    if packed_frontier_moves is not None and type(packed_frontier_moves) is not bool:
        raise ValueError('packed_frontier_moves must be True, False or None')
    if packed_frontier_moves:
        if reuse_frontier is False:
            raise ValueError('packed_frontier_moves requires reuse_frontier')
        reuse_frontier = True
    from .beam_hamming import HammingTargets, hamming_q, hamming_targets
    automatic_hamming = score_ring is None
    hamming_work = None
    if automatic_hamming:
        if weights is not None or score_mode != 'parent_q':
            raise ValueError('specify a scorer for custom weights or scalar children')
        score_ring = hamming_q
        multiplicities = None if projection is None else projection.multiplicities
        weights = hamming_targets(generators, goal, multiplicities=multiplicities)
        hamming_limit = state_len if multiplicities is None else int(np.sum(multiplicities, dtype=np.uint64))
        hamming_work = weights.work(state_len)
    if not callable(score_ring):
        raise TypeError('score_ring must be callable')
    if score_scale is None:
        score_scale = 1 if automatic_hamming else 1024
    if score_max_q is None:
        score_max_q = hamming_limit if automatic_hamming else 300.0
    if not isinstance(score_mode, str) or score_mode not in ('parent_q', 'scalar_children'):
        raise ValueError("score_mode must be 'parent_q' or 'scalar_children'")
    if mesh is None:
        mesh = local_tpu_mesh()
    if not isinstance(mesh, Mesh) or mesh.axis_names != ('core',) or mesh.is_multi_process:
        raise ValueError('mesh must be a single-host JAX Mesh with the single axis core')
    if type(stop_on_found) is not bool:
        raise ValueError('stop_on_found must be a boolean')
    if solution_mode is not None and solution_mode not in ('first', 'collect'):
        raise ValueError("solution_mode must be 'first', 'collect', or None")
    if type(collect_extra_depths) is not int or not 0 <= collect_extra_depths < 1 << 32:
        raise ValueError('collect_extra_depths must be a nonnegative uint32')
    if type(max_collected_solutions) is not int or not 1 <= max_collected_solutions <= 1_000_000:
        raise ValueError('max_collected_solutions must be in [1, 1000000]')
    collect = solution_mode == 'collect'
    first = solution_mode == 'first'
    if solution_mode is not None:
        # CUDA's multirank dispatcher checks the global stop after draining
        # the depth. Legacy callers still use their own ring-level policy.
        stop_on_found = first and mesh.size == 1
    # Directed in-degree (including parallel arcs) is not bounded by the
    # number of move columns. Keep one rank winner in a physical record tile.
    reduce_first = explicit and first and solved_capacity is None
    if solved_capacity is None:
        solved_capacity = 128 if reduce_first or solution_mode is None else 1024
    if (type(solved_capacity) is not int or not 128 <= solved_capacity < 1 << 31
            or solved_capacity % 128):
        raise ValueError('solved_capacity must be a positive multiple of 128 within signed32')
    if type(zobrist_seed) is not int or not 0 <= zobrist_seed < 1 << 64:
        raise ValueError('zobrist_seed must be a uint64 integer')
    if (type(score_scale) is not int or not 1 <= score_scale < 1 << 32
            or type(score_max_q) not in (float, int)
            or not 0 <= score_max_q <= ((1 << 31) - 128) / score_scale):
        raise ValueError('score_scale and score_max_q must define a bounded nonnegative score range')
    max_key = max(round(float(score_max_q) * score_scale),
                  int(np.rint(np.float32(score_scale) * np.float32(score_max_q))))
    if max_key >= (1 << 31) - 128:
        raise ValueError('the rounded score range exceeds the signed32 histogram size')
    if automatic_hamming and max_key < hamming_limit:
        raise ValueError('Hamming keys must include the maximum logical distance')
    bins = max_key + 1

    base_width = (state_len + 4 + 15) // 16 * 16
    if hbm_budget_bytes is not None and (type(hbm_budget_bytes) is not int or hbm_budget_bytes < 1):
        raise ValueError('hbm_budget_bytes must be a positive integer')
    if all(device.platform == 'tpu' for device in mesh.devices.flat):
        # A replicated leaf already in the exact sharding used below is
        # also included in fixed. Credit it just once even for tied weights.
        placement = NamedSharding(mesh, P())
        resident = {id(a): int(a.nbytes) for a in jax.tree.leaves(weights)
                    if isinstance(a, jax.Array) and a.sharding == placement}
        if _capacity_only:
            jax.block_until_ready(weights)
        stats = [device.memory_stats() or {} for device in mesh.devices.flat]
        if (_capacity_only and hbm_budget_bytes is None and
                any((s.get("bytes_limit") or 0) <= 0 or s.get("bytes_in_use") is None for s in stats)):
            raise ValueError('capacity estimation needs live memory on all ranks or hbm_budget_bytes')
        hbm_budget_bytes = _available_plan_bytes(stats, sum(resident.values()), hbm_budget_bytes)
    if _capacity_only and hbm_budget_bytes is None:
        raise ValueError('capacity estimation needs a TPU allocator or an explicit hbm_budget_bytes')
    forward_depth, radius = plan_sharded_search_budget(max_steps, touch_bfs_radius)
    if sparse_s2 is not None and type(sparse_s2) is not bool:
        raise ValueError('sparse_s2 must be True, False or None for automatic selection')
    graph = (generators.structure if explicit else
             analyse_permutations(generators, goal, state_width=base_width))
    # The solved arena is ten uint32 planes per rank, independent of K.
    solved_bytes = 10 * np.dtype(np.uint32).itemsize * solved_capacity
    if hbm_budget_bytes is not None and solved_bytes > hbm_budget_bytes:
        raise ValueError(f'solved arena alone needs {solved_bytes:,} bytes per rank, '
                         f'budget {hbm_budget_bytes:,}')
    check_touch_budget(move_count, radius, touch_bfs_max_entries)
    if sparse_s2 and radius:
        raise ValueError('sparse S2 requires immediate-child goal checking')
    # The RNG stride belongs to the hash ABI. Changing the physical row
    # width must not change any of the four keys for a logical position.
    class_count = 256 if explicit else int(goal.max()) + 1
    if projection is None:
        hash_rows = np.random.default_rng(zobrist_seed).integers(
            0, 1 << 32, size=(4, base_width, class_count), dtype=np.uint32)
        hash_rows[:, state_len:] = 0
    else:
        hash_rows = projection.hash_rows(zobrist_seed, base_width)
    if explicit:
        # Keep every vertex distinct even if the remaining Zobrist words
        # collide. Ordinary permutation tables are completely unchanged.
        for column in range(state_len):
            hash_rows[0, column] = np.arange(class_count, dtype=np.uint32) << (8 * column)
    neighborhood = None
    shared = solved_bytes + sum(int(getattr(x, 'nbytes', 0)) for x in jax.tree.leaves(weights))
    if radius:
        neighborhood = prepare_k1_neighborhood(
            goal, generators, hash_rows[:, :state_len].reshape(4, -1),
            state_len=state_len, radius=radius, max_entries=touch_bfs_max_entries,
            budget_bytes=None if hbm_budget_bytes is None else hbm_budget_bytes - shared)

    from .beam_cube555_frontier_codec import (
        CUBE555_LOGICAL_BYTES, prepare_cube555_packed_move_plan, prepare_orbit_frontier_codec)
    paged_width = (CUBE555_LOGICAL_BYTES + 4 + 15) // 16 * 16
    eligible = (not explicit and state_len <= CUBE555_LOGICAL_BYTES and all(
        np.unique(goal[list(orbit)]).size <= 1 << 5 for orbit in graph.orbits))
    if neighborhood is not None:
        shared += neighborhood.table.words.nbytes

    from .beam_hardware import tensorcore_info, word_tiles_supported
    from .beam_score_layout import SplitQLayout

    from .beam_remote_exchange import canonical_peer_override
    peer_pinned = s3_peer_batch_size is not None
    s3_peer_batch_size = canonical_peer_override(mesh, s3_peer_batch_size)
    hardware = tensorcore_info(mesh)
    native_words = word_tiles_supported(hardware)
    # A host interpreter can run the tile oracle without a TPU. An
    # unrecognised TPU still has the general paged JAX reader and permuter.
    word_abi = native_words or (interpret and all(d.platform == "cpu" for d in mesh.devices.flat))
    score_layout = getattr(score_ring, 'score_layout', None)
    if not isinstance(score_layout, SplitQLayout):
        score_layout = None

    reuse_pin, sparse_pin = reuse_frontier, sparse_s2
    routed_bounds = {}

    def shard_choices(pinned):
        return (pinned,) if pinned is not None else range(1, MAX_LOGICAL_SHARDS + 1)

    def certify(plan):
        # Even with all ties, a cleaned sibling has at most one copy of
        # each destination. First use the cheap start-independent bound.
        uniform = min(graph.max_layer_states, graph.max_edges(plan.beam_width))
        room = plan.bank_capacity - mesh.size * plan.max_live_candidates
        if uniform > room and plan.shard_count not in routed_bounds:
            routed_bounds.update(generators.routed_target_bounds(
                hash_rows, mesh.size, shard_choices(shard_count)))
        upper = min(uniform, routed_bounds.get(plan.shard_count, uniform))
        return replace(plan, clean_bucket_bound=upper, reserve_certified=upper <= room)

    def reserve_floors(plan, options):
        if plan.reserve_certified:
            return None
        # Missing per-shard bounds still leave the complete layer bound
        # on distinct destinations, including for implicit transitions.
        uniform = min(graph.max_layer_states, graph.max_edges(plan.beam_width))
        floors = {s: min(uniform, routed_bounds.get(s, uniform))
                  for s in shard_choices(options["shard_count"])}
        # Each rank needs at least one physical move group per ring.
        # A pin can only increase that lower bound. Skip impossible retries
        # before searching the geometry and sizing the arrays again.
        required = mesh.size * move_count * (options["parents_per_slot"] or 1)
        if any(next_power_of_two(bound + required) <= _record_bank_limit(mesh.size, s)
               for s, bound in floors.items()):
            return floors
        return None

    def layout(reuse_frontier, sparse_s2=sparse_s2, *,
               packed_frontier_moves=packed_frontier_moves, delivery=None):
        state_width = paged_width if reuse_frontier else base_width
        structure = (graph if state_width == base_width else
                     analyse_permutations(generators, goal, state_width=state_width))
        codec = prepare_orbit_frontier_codec(goal, structure) if reuse_frontier else None
        # A graph table is shared by expansion and final materialization.
        # Account for it once, in weights, then place it once below.
        device_generators = None
        if not explicit:
            device_generators = np.tile(np.arange(state_width, dtype=np.int32), (move_count, 1))
            device_generators[:, :state_len] = generators
        device_goal = np.pad(goal, (0, state_width - state_len))
        zobrist = (hash_rows if state_width == base_width else
                   np.pad(hash_rows, ((0, 0), (0, state_width - base_width), (0, 0))))
        zobrist = zobrist.reshape(4, -1)
        move_plan = None
        if reuse_frontier and word_abi and packed_frontier_moves is not False:
            candidate = prepare_cube555_packed_move_plan(device_generators)
            # One 128-word line can hold this register implementation.
            # Irregular permutations may use the generic bit mover instead.
            if packed_frontier_moves or candidate.operations.shape[1] <= 128:
                move_plan = candidate
        fixed = (shared + (0 if explicit else device_generators.nbytes) + device_goal.nbytes +
                 sum(x.nbytes for x in jax.tree.leaves(codec)))
        # The generic bit mover also handles these pages. An optional register
        # table must not change feasibility or reduce the maximum width.
        move_bytes = sum(x.nbytes for x in jax.tree.leaves(move_plan))
        if packed_frontier_moves:
            fixed += move_bytes
        # First resolve the representation independently of any measurements.
        # Otherwise even a stale record could suppress paged storage.
        options = dict(
            geometry_timings=(), timing_target=None,
            forward_depth=forward_depth, expected_full_layers=expected_full_layers,
            rank_count=mesh.size, beam_width=beam_width, move_count=move_count,
            state_width=state_width, parents_per_slot=parents_per_slot, shard_count=shard_count,
            rings_per_consume=rings_per_consume, final_chunk_width=final_chunk_width,
            hbm_budget_bytes=hbm_budget_bytes, tensorcore_info=hardware,
            structure=structure, reuse_frontier=reuse_frontier,
            window_scorer=score_mode == 'parent_q', immediate=not radius, score_bins=bins,
            score_layout=score_layout, s3_peer_batch_size=s3_peer_batch_size,
            direct_word_features=bool(reuse_frontier and word_abi and codec.arithmetic is not None))
        if delivery is not None:
            # Reprice the measured implementation. Let neither its tables
            # nor the new memory limit change the scorer or tie traversal.
            original, chunk, peer, window = delivery
            options.update(shard_count=original.shard_count, parents_per_slot=original.parents_per_slot,
                           _logical_parents_per_slot=original.logical_parents_per_slot,
                           rings_per_consume=window,
                           final_chunk_width=chunk, s3_peer_batch_size=peer)
        # Direct checking admits both exact hash layouts. With a folded
        # alphabet the correction table can be smaller than the dense one.
        # Neither implementation may veto the other before planning, including
        # the inverse (beam='max') query. K1 lookup requires dense hashes.
        tables = [(False, zobrist.nbytes)]
        if not explicit and not radius and sparse_s2 is not False:
            tables.append((True, structure.delta_bytes))
            if sparse_s2:
                tables.pop(0)
        if score_mode == "parent_q" and score_ring is hamming_q and isinstance(weights, HammingTargets):
            options["_hamming_comparisons"] = weights.work(state_len)["comparisons"]
        plan = plan_permutation_search_geometry(**options, weights_bytes=fixed,
                                                _hash_tables=tuple(tables))
        if explicit:
            plan = certify(plan)
            floors = reserve_floors(plan, options)
            if floors is not None:
                # The balanced K/R/S estimate can leave both A and B
                # occupied after request 2. Reconsider P, S and B jointly
                # at the same K before relying on dynamic admission.
                protected = dict(options, beam_width=plan.beam_width, _resident_bounds=floors)
                try:
                    plan = plan_permutation_search_geometry(**protected, weights_bytes=fixed,
                                                            _hash_tables=tuple(tables))
                except GeometryCapacityError:
                    # An upper bound over every possible start can be
                    # unattainable on this query. Preserve the checked
                    # request-2 fallback and explicitly report that fact.
                    pass
                else:
                    options = protected
                    plan = certify(plan)
        sparse_s2 = plan.work.sparse_s2
        # The observations below identify one S2 implementation. Its
        # table is already priced in the layout, including the measured
        # shape's next admission with the actual retained move plan.
        options["_hash_tables"] = tuple(t for t in tables if t[0] == sparse_s2)
        room = (float("inf") if hbm_budget_bytes is None else
                hbm_budget_bytes - plan.estimated_device_peak_bytes_per_rank)
        extra = 0
        if packed_frontier_moves is None and move_plan is not None:
            if move_bytes <= room:
                fixed += move_bytes
                extra += move_bytes
            else:
                move_plan = None
        if extra:
            # All the selected tables live through every phase. Keep the
            # measured-layout recheck and session accounting on the same ABI.
            plan = replace(plan,
                known_device_bytes_per_rank=plan.known_device_bytes_per_rank + extra,
                estimated_device_peak_bytes_per_rank=plan.estimated_device_peak_bytes_per_rank + extra,
                device_memory_phases=tuple((phase, size + extra) for phase, size in plan.device_memory_phases))
        if projection is not None:
            plan = replace(plan, projected_coordinates=state_len)
        # Built-in tables are a pure function of the already bound graph.
        # Never identify a user-supplied model by its shape.
        timing_target = _geometry_target(
            mesh, public_moves, public_goal, score_ring, () if automatic_hamming or explicit else weights,
            (score_mode, score_scale, score_max_q, zobrist_seed, radius, sparse_s2,
             stop_on_found, solution_mode, solved_capacity, reduce_first, reuse_frontier,
             move_plan is not None, interpret, state_len))
        options["timing_target"] = timing_target
        return plan, options, fixed, codec, move_plan, device_generators, device_goal, zobrist, sparse_s2

    def choose_layout():
        if reuse_frontier is not None:
            return layout(reuse_frontier)
        try:
            ordinary = layout(False)
        except GeometryCapacityError as refusal:
            if not eligible or hbm_budget_bytes is None:
                raise
            try:
                return layout(True)
            except GeometryCapacityError as packed_refusal:
                raise GeometryCapacityError(f'{refusal}. Packed layout: {packed_refusal}') from refusal
        # Without matched timing, do not buy extra padded S2 work to save
        # already available space. Preserve scorer shape and S3 tie traversal.
        if not eligible or (not _capacity_only and paged_width != base_width):
            return ordinary
        try:
            candidate = layout(True)
        except GeometryCapacityError:
            return ordinary
        def axes(plan):
            return (plan.shard_count, plan.bank_capacity, plan.rings_per_consume, plan.parents_per_slot)
        wide, paged = ordinary[0], candidate[0]
        if _capacity_only:
            # Sizing optimizes capacity across legal representations, including
            # those which increase padded S2 work. Prefer ordinary shapes on ties.
            return candidate if paged.beam_width > wide.beam_width else ordinary
        if (axes(wide) == axes(paged) and candidate[-1] == ordinary[-1]
                and paged.estimated_device_peak_bytes_per_rank < wide.estimated_device_peak_bytes_per_rank):
            return candidate
        return ordinary

    (plan, options, fixed, codec, host_move_plan, device_generators, device_goal,
     zobrist, sparse_s2) = choose_layout()
    structure = options['structure']
    if _capacity_only:
        return PermutationCapacityEstimate(
            plan, structure, sparse_s2,
            _full_layer_limit(plan.beam_width, move_count, forward_depth, structure), projection, hamming_work)
    state_width = options['state_width']
    timing_target = options['timing_target']
    reuse_frontier = options['reuse_frontier']
    collect_limits = (collect_extra_depths, max_collected_solutions) if collect else None
    # In a blocked consumer the stop vote and commit still occur after
    # every logical ring. Only a proven pointwise integer producer may
    # change the number of rings in a physical call. The single-ring
    # scheduler uses a different payload and polling path.
    # Wide implicit producers call the rule once per logical ring via
    # lax.map. Changing W does not change its inputs, masks or lane order.
    exact_rows = ((explicit and (type(weights) is GraphTransitions or weights.extended_edges)) or
                  (score_mode == 'parent_q' and score_ring is hamming_q
                   and isinstance(weights, HammingTargets)))
    windows = (range(2, MAX_RINGS_PER_CONSUME + 1)
               if first and exact_rows and plan.rings_per_consume > 1
               and not window_pinned else ())
    # Price only matched shapes for the actual scorer, S2 mode and codec.
    # An unrelated or over-budget observation must not turn off passive
    # learning for this session. Recheck all actual memory and ABI limits.
    measured = None
    if (geometry_timings and timing_target is not None
            and geometry_timings[0].target == timing_target
            and (not peer_pinned or geometry_timings[0].geometry.s3_peer_batch_size == s3_peer_batch_size)):
        if peer_pinned:
            geometry_timings = tuple(t for t in geometry_timings
                                     if t.geometry.s3_peer_batch_size == s3_peer_batch_size)
        measured = plan_permutation_search_geometry(
            **(options | dict(geometry_timings=geometry_timings, _measured_only=True)),
            weights_bytes=fixed)
    if measured is not None and explicit:
        measured = certify(measured)
        if plan.reserve_certified and not measured.reserve_certified:
            measured = None
    if measured is not None:
        plan = measured
    elif _delivery_evidence is not None:
        def scored_input(geometry, settings):
            # Hamming sums exact integer byte mismatches after slicing
            # the logical row. For other scorers keep both pre-slice widths:
            # the paged word reader can bypass the decoded storage tail.
            if score_mode == 'parent_q' and score_ring is hamming_q:
                return ('integer_hamming', state_len)
            if explicit:
                return ('ordered_edges', geometry.logical_parents_per_slot)
            return (settings['state_width'], geometry.retained_label_bytes_per_parent)

        # installed_target covers code, model, graph, hardware and flags.
        # These settings also constrain callers of the preparation API.
        shape = scored_input(plan, options)
        scoring = (shape, score_mode, score_scale, score_max_q, zobrist_seed, radius,
                   stop_on_found, solution_mode, solved_capacity, reduce_first, collect_limits, interpret)
        implementation = (plan.frontier_arena_count, sparse_s2, host_move_plan is not None)

        def variants():
            # Only identities. Construct no tables or programs to look up a cost.
            for paged in (False, True):
                if reuse_pin not in (None, paged) or (paged and not eligible):
                    continue
                for delta in (False, True):
                    if sparse_pin not in (None, delta) or (delta and radius):
                        continue
                    for packed in (False, True):
                        if packed_frontier_moves not in (None, packed) or (packed and not (paged and word_abi)):
                            continue
                        yield (1 if paged else 2, delta, packed)

        preferred = None

        def admit(mode):
            nonlocal preferred
            chunk, peer, arenas, delta, packed, window = mode
            try:
                trial = layout(arenas == 1, delta, packed_frontier_moves=packed,
                               delivery=(plan, chunk, peer or None, window))
            except GeometryCapacityError:
                return False
            proposed, settings = trial[:2]
            if ((plan.reserve_certified and not proposed.reserve_certified)
                    or proposed.bank_capacity != plan.bank_capacity
                    or proposed.frontier_capacity != plan.frontier_capacity
                    or scored_input(proposed, settings) != shape
                    or proposed.logical_parents_per_slot != plan.logical_parents_per_slot
                    or (proposed.frontier_arena_count, trial[-1], trial[4] is not None,
                        proposed.rings_per_consume) != mode[2:]):
                return False
            storage = _delivery_evidence.storage_eligible
            if storage is not None and not storage(proposed, settings['structure']):
                return False
            preferred = trial
            return True

        _delivery_evidence.select(
            plan, max_steps, pinned=final_chunk_width is not None or peer_pinned, structure=structure,
            scoring=scoring, implementation=implementation, alternatives=variants(),
            admit=admit, windows=windows, coordinate_reference=coordinate_reference)
        if preferred is not None:
            (plan, options, fixed, codec, host_move_plan, device_generators, device_goal,
             zobrist, sparse_s2) = preferred
            structure = options['structure']
            state_width = options['state_width']
            timing_target = options['timing_target']
            reuse_frontier = options['reuse_frontier']
    elif expected_full_layers is None and not peer_pinned:
        axes = (shard_count, parents_per_slot, rings_per_consume, final_chunk_width, None)
        preferred = _observations.choose_observed(
            plan, timing_target, max_steps, collect_limits, axes, windows=windows)
        if preferred is not plan:
            if explicit:
                preferred = certify(preferred)
            if not plan.reserve_certified or preferred.reserve_certified:
                plan = replace(preferred, device_memory_budget_bytes=hbm_budget_bytes)
    if projection is not None and plan.projected_coordinates != state_len:
        plan = replace(plan, projected_coordinates=state_len)
    def launch(weights=weights, device_generators=device_generators, device_goal=device_goal,
               zobrist=zobrist):
        ranks = plan.rank_count
        shard_count = plan.shard_count
        parents_per_slot = plan.parents_per_slot
        rings_per_consume = plan.rings_per_consume
        bank_capacity = plan.bank_capacity

        replicated = NamedSharding(mesh, P())
        weights = jax.device_put(weights, replicated)
        packed_move_plan = (None if host_move_plan is None else jax.device_put(host_move_plan, replicated))

        reader = None
        reader_bytes = None

        def score_logical_states(states, runtime_weights):
            return score_ring(states[:, :state_len], runtime_weights)

        if score_mode == 'scalar_children':
            logical_generators = jax.device_put(generators, replicated)

            def score_logical_children(states, runtime_weights, _ring_index):
                children = apply_all_moves(states[:, :state_len], logical_generators)
                scores = score_ring(children, runtime_weights)
                child_count = children.shape[0]
                if getattr(scores, 'shape', None) not in ((child_count,), (child_count, 1)):
                    raise ValueError(
                        f'scalar child scorer must return ({child_count},) or ({child_count}, 1) scores')
                return scores.reshape((states.shape[0], move_count))

            # A scalar model evaluates one row per child. Keep its expansion to
            # one logical ring even when S3–S5 consume multiple rings together.
            score_options = {'score_ring_by_ring': score_logical_children}
        else:
            # The public parent-Q adapter already slices away the storage tail.
            # Only the validated arithmetic codec can provide all logical labels
            # directly. Raw low-level scorers keep their padded input ABI.
            direct_words = options['direct_word_features']
            if direct_words and rings_per_consume > 1 and parents_per_slot % 8 == 0:
                from .beam_paged_word_gather import aligned_reader_bytes
                if os.environ.get('TPUBS_EXPERIMENTAL_WORD_FEATURES', '1') == '1':
                    if native_words:
                        core = hardware["per_tensorcore"]
                        reader_bytes = aligned_reader_bytes(
                            plan, lanes=core["num_lanes"], sublanes=core["num_sublanes"])
                    reader = 'aligned' if reader_bytes is not None else 'words'
                    override = os.environ.get('TPUBS_EXPERIMENTAL_R8_GATHER')
                    if override is not None:
                        reader = 'aligned' if override == '1' and reader_bytes is not None else 'words'
            score_options = {'score_ring': score_logical_states, 'direct_word_features': direct_words,
                             'prefer_aligned_gather': reader == 'aligned',
                             'allow_aligned_gather': reader_bytes is not None}

        shard_alignment = ranks * shard_count * 1024
        logical_shard = (beam_width + shard_alignment - 1) // shard_alignment * 1024
        batch_trigger = 1 << (max(logical_shard, plan.max_live_candidates).bit_length() - 2)
        # CUDA defaults to 64 completed S4 jobs on one rank. Multi-rank counts both A/B banks.
        s5_period = 64 if ranks == 1 else 2 * shard_count
        calls = make_sharded_search_calls(
            mesh, bins=bins, period=s5_period,
            clean_ready_threshold=clean_ready_threshold(
                capacity=bank_capacity, logical_shards=shard_count, stream3_batch=plan.max_live_candidates),
            dirty_trigger=max(logical_shard, batch_trigger), stop_on_found=stop_on_found,
            reduce_first=reduce_first,
            candidate_capacity=plan.candidate_capacity, receive_capacity=plan.receive_capacity,
            bank_capacity=plan.bank_capacity, resident_reserve=plan.resident_reserve,
            shard_count=shard_count,
            parents_per_slot=parents_per_slot, slot_count=1,
            logical_parents_per_slot=plan.logical_parents_per_slot,
            move_count=move_count, state_len=state_len, max_beam_count=beam_width,
            final_chunk_width=plan.final_chunk_width, weights_example=weights,
            deferred_response_rows=plan.deferred_response_rows,
            score_scale=score_scale, score_max_q=score_max_q, rings_per_consume=rings_per_consume,
            k1_table_example=None if neighborhood is None else neighborhood.table.words,
            bucket_count=0 if neighborhood is None else neighborhood.table.bucket_count,
            canonical_bank_tail=True, compact_histograms=True, interpret=interpret,
            frontier_codec=codec, paged_capacity=plan.frontier_capacity if reuse_frontier else None,
            s3_peer_batch_size=plan.s3_peer_batch_size, packed_move_plan=packed_move_plan, **score_options)
        templates = make_sharded_search_state_templates(
            mesh, shard_count=shard_count, bank_capacity=bank_capacity,
            histogram_width=score_histogram_width(bins=bins, bank_capacity=bank_capacity, compact=True),
            frontier_capacity=plan.frontier_capacity, state_width=state_width, move_count=move_count,
            solved_capacity=solved_capacity, shape_only=True)
        beam = np.zeros((2, 128), np.uint32)
        beam[0, 0] = beam_width
        neutral = np.zeros((8, plan.candidate_capacity), np.uint32)
        neutral[6] = np.iinfo(np.uint32).max
        device_generators, device_goal, beam, force, neutral = jax.device_put(
            (device_generators, device_goal, beam, np.zeros((1,), np.uint32), neutral), replicated)
        if explicit:
            device_generators = weights
        if not sparse_s2:
            zobrist = jax.device_put(zobrist, replicated)
        session = prepare_sharded_search_session(
            calls, ring_count=2 * rings_per_consume, round_state_template=templates.round_state,
            final_state_template=templates.final_state, weights=weights, generators=device_generators,
            central=device_goal, zobrist=zobrist, beam=beam, force=force, neutral=neutral,
            parents_per_slot=plan.logical_parents_per_slot or parents_per_slot, slot_count=1, max_steps=max_steps,
            touch_bfs_radius=touch_bfs_radius, k1_neighborhood=neighborhood,
            touch_bfs_max_entries=touch_bfs_max_entries, sparse_s2=sparse_s2, frontier_codec=codec,
            _checked_fixed=structure.fixed_positions if sparse_s2 else (),
            _checked_equal=structure.correction_classes if sparse_s2 else (),
            _s2_reference_move=structure.reference_move if sparse_s2 else None,
            _checked_graph=structure if sparse_s2 else None)
        if not explicit:
            generators.flags.writeable = False
        goal.flags.writeable = False
        first_request = (_observations.FirstRequest(prepare_started) if timing_target is not None
                         and max_steps else None)
        if projection is not None:
            public_moves.flags.writeable = False
            public_goal.flags.writeable = False
        return PermutationSearchSession(session, public_moves, public_goal, max_steps, plan, collect_limits, first,
                                        timing_target, first_request, structure, sparse_s2, reader,
                                        (reader_bytes or 0) if reader == 'aligned' else 0,
                                        projection, hamming_work)


    return _PreparedLayout(plan, structure, hamming_work, launch)
