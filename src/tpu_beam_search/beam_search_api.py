"""Bounded single-host, four-v5e search with model scores and checked replay.

This correctness baseline supports folded-BN and native folded-input LayerNorm
BF16 MLPs with per-move or single-child scores and 128- or 256-byte stored
states. Two resident shards, native LayerNorm and 256-byte storage have been
exercised separately with bounded synthetic fixtures on four physical v5e chips.
Optional K1/K2 touches are
bounded and require independent replay; the K2 scan is not production-scalable.
Its banks and history are bounded and it is not the scalable CUDA pipeline.
Every published depth is completed and validated. A first hit is accepted only
after replay against prior history; the default stop boundary is the full depth.
"""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np

from .beam_candidate_round import CandidateRoundState
from .beam_final_materialization_round import FinalMaterializationState
from .beam_final_publication import (PublishedBeamDepth, commit_final_epoch_states,
                                     resolve_final_publication, submit_final_epoch_states,
                                     split_sharded_final_epoch_states)
from .beam_fixed_score_depth import FixedScoreDepthAttempt
from .beam_history import HistoryEntry, RankHistoryStore, reconstruct_history
from .beam_k1_neighborhood import prepare_k1_neighborhood
from .beam_model_depth import make_model_score_depth_call, model_scoring_architecture
from .beam_runner import StreamRoundState
from .beam_suffix_table import prepare_k2_suffix_table
from .beam_touch_reconstruction import TouchHashCollision, replay_touch_record
from .config import BeamConfig
from .cube555_mlp import Cube555MLPWeights, validate_cube555_mlp_shapes
from .cube555_transformer import Cube555TransformerWeights, validate_cube555_transformer_shapes
from .cube555_ensemble import Cube555EnsembleWeights, validate_cube555_ensemble_shapes
from .stream1_architecture import NormalizationKind, Stream1Weights
from .stream1_inference import _validate_shapes
from .stream1_native_layernorm import validate_native_layernorm_shapes
from .tpu_layout import BEAM_MAX_BATCH_CANDIDATES, BEAM_MAX_MOVES


WORLD_SIZE = 4
WIDTH = 128
DEFAULT_SOLVED_CAPACITY = 1024
INVALID = np.uint32(0xffffffff)


@dataclass(frozen=True)
class BeamSolution:
    moves: tuple[int, ...]
    origin_rank: int
    origin_parent: int
    final_orientation: str = 'original'
    searched_moves: tuple[int, ...] | None = None
    reflection_source: tuple[int, ...] | None = None


@dataclass(frozen=True)
class BeamReflectionRun:
    orientation: str
    status: str
    depth: int
    counts: tuple[int, ...]
    solution_count: int
    collection_status: str | None
    solved_overflow_ranks: tuple[int, ...] = ()
    solved_attempted_counts: tuple[int, ...] = ()


@dataclass(frozen=True)
class BeamSearchResult:
    status: str
    depth: int
    solution: BeamSolution | None
    counts: tuple[int, ...]
    published: PublishedBeamDepth | None
    solutions: tuple[BeamSolution, ...] = ()
    collection_status: str | None = None
    reflect_mode: str = 'off'
    reflection_runs: tuple[BeamReflectionRun, ...] = ()
    solved_overflow_ranks: tuple[int, ...] = ()
    solved_attempted_counts: tuple[int, ...] = ()


class BeamDepthError(RuntimeError):
    """A private TPU depth failed; no result from that depth was published."""


def _validate_solution_options(solution_mode, collect_extra_depths, max_collected_solutions):
    if solution_mode not in ('first', 'collect'):
        raise ValueError('solution_mode must be first or collect')
    if type(collect_extra_depths) is not int or not 0 <= collect_extra_depths < 2**32:
        raise ValueError('collect_extra_depths must be a nonnegative uint32')
    if type(max_collected_solutions) is not int or not 1 <= max_collected_solutions <= 1_000_000:
        raise ValueError('max_collected_solutions must be in [1, 1000000]')


class _SolutionCollector:
    """Accumulate replayed paths in native depth and per-depth ordering."""

    def __init__(self, *, extra_depths, max_solutions):
        _validate_solution_options('collect', extra_depths, max_solutions)
        self.extra_depths = extra_depths
        self.max_solutions = max_solutions
        self.first_depth = None
        self.solutions = []
        self._seen = set()

    def add_depth(self, depth, paths):
        for path in paths:
            if self.first_depth is None:
                self.first_depth = depth
            # The native public API has one initial state. For the broader
            # frontier API, identical moves from distinct roots are distinct.
            key = (path.origin_rank, path.origin_parent, path.moves)
            if key not in self._seen and len(self.solutions) < self.max_solutions:
                self._seen.add(key)
                self.solutions.append(path)

    @property
    def best(self):
        return min(self.solutions, key=lambda path: len(path.moves), default=None)

    def stop_reason(self, depth):
        if len(self.solutions) >= self.max_solutions:
            return 'capacity_reached'
        if self.first_depth is not None and depth >= self.first_depth + self.extra_depths:
            return 'window_reached'
        return None


def _prepare_touch_search(generators, central, zobrist, architecture, *,
                          k1_radius, k2_radius, k1_bucket_count, k1_max_entries, k2_max_count):
    """Build explicitly bounded host tables from the same goal, graph and hash."""
    if (type(k1_radius) is not int or not 0 <= k1_radius <= 12
            or type(k2_radius) is not int or not 0 <= k2_radius <= 3
            or type(k1_bucket_count) is not int or not 1 <= k1_bucket_count <= 2**28
            or k1_bucket_count & (k1_bucket_count - 1)
            or type(k1_max_entries) is not int or not 1 <= k1_max_entries <= 4 * k1_bucket_count
            or type(k2_max_count) is not int or not 1 <= k2_max_count <= 2**32 - 1):
        raise ValueError('invalid bounded touch configuration')
    neighborhood = (prepare_k1_neighborhood(central, generators, zobrist,
        state_len=architecture.STATE_LEN, radius=k1_radius, max_entries=k1_max_entries,
        bucket_count=k1_bucket_count) if k1_radius else None)
    suffixes = (prepare_k2_suffix_table(move_count=architecture.MOVE_COUNT, radius=k2_radius,
                                        max_count=k2_max_count) if k2_radius else None)
    return neighborhood, suffixes


def _forward_depth_budget(max_depth, k1_radius, k2_radius):
    """Reserve a full-path limit for K1 and K2, retaining one forward step.

    With K2 disabled this matches the public MultiGPU adapter's budget. K2 is
    an additional extension; if both radii cannot fit, preserve K1 first.
    """
    if (type(max_depth) is not int or max_depth < 0
            or type(k1_radius) is not int or not 0 <= k1_radius <= 12
            or type(k2_radius) is not int or not 0 <= k2_radius <= 3):
        raise ValueError('invalid depth or touch configuration')
    if not max_depth:
        return 0, 0, 0
    k1 = min(k1_radius, max_depth - 1)
    k2 = min(k2_radius, max_depth - 1 - k1)
    return max_depth - k1 - k2, k1, k2


def _resolve_search_geometry(parent_capacity, move_count, beam_width, resident_shards,
                             parent_batch, bank_capacity, inference_batch=None,
                             experimental_ring_slots=None):
    """Choose omitted dimensions without changing explicitly supplied values.

    A candidate round reserves its local batch plus one batch from each of the
    three peers. The chosen capacity is a heuristic, not a promise that an
    arbitrarily skewed workload will fit without the normal pressure checks.
    """
    if (type(parent_capacity) is not int or parent_capacity <= 0
            or type(move_count) is not int or not 1 <= move_count <= BEAM_MAX_MOVES
            or type(beam_width) is not int or not 1 <= beam_width <= 0xffffffff
            or type(resident_shards) is not int or not 1 <= resident_shards <= 64
            or (inference_batch is not None and
                (type(inference_batch) is not int or inference_batch <= 0))
            or (experimental_ring_slots is not None and
                (type(experimental_ring_slots) is not int or not 1 <= experimental_ring_slots <= 128))):
        raise ValueError('invalid bounded-search geometry')
    if bank_capacity is not None and (type(bank_capacity) is not int
            or not 128 <= bank_capacity <= 16384 or bank_capacity & (bank_capacity - 1)):
        raise ValueError('invalid bounded-search bank capacity')

    if parent_batch is None:
        candidate_limit = (BEAM_MAX_BATCH_CANDIDATES if experimental_ring_slots is not None
                           else WIDTH if move_count <= WIDTH else BEAM_MAX_BATCH_CANDIDATES)
        limit = min(16, parent_capacity, candidate_limit // move_count)
        def local_batch(batch):
            return (batch * move_count * experimental_ring_slots
                    if experimental_ring_slots is not None else min(WIDTH, batch * move_count))
        def ring_fits(batch):
            return (experimental_ring_slots is None
                    or experimental_ring_slots * ((batch * move_count + 127) // 128 * 128) <= 4096)
        parent_batch = next((batch for batch in range(limit, 0, -1)
            if parent_capacity % batch == 0
            and (inference_batch is None or inference_batch % batch == 0)
            and ring_fits(batch)
            and (bank_capacity is None or WORLD_SIZE * local_batch(batch) <= bank_capacity)), None)
        if parent_batch is None:
            raise ValueError('no parent batch fits the supplied bank and inference capacities')
    elif type(parent_batch) is not int or parent_batch <= 0:
        raise ValueError('invalid bounded-search parent batch')

    if bank_capacity is None:
        batch = (parent_batch * move_count * experimental_ring_slots
                 if experimental_ring_slots is not None else min(WIDTH, parent_batch * move_count))
        reserve = WORLD_SIZE * batch
        # Allow twice the mean final share per rank and logical shard. Capacity
        # is still bounded and skew can legitimately trigger pressure/failure.
        partitions = WORLD_SIZE * resident_shards
        nominal = (2 * beam_width + partitions - 1) // partitions
        # If a bank is exactly the reserve, any survivor makes it unusable for
        # another round. Leave headroom for both resident and arriving records.
        minimum = max(128, 2 * reserve, nominal)
        bank_capacity = min(16384, 1 << (minimum - 1).bit_length())
    return parent_batch, bank_capacity


def _replayed_solutions(solved, solved_control, *, depth, history, initial_parents,
                        initial_counts, generators, central, zobrist,
                        neighborhood, suffixes, order, max_steps=None):
    """Replay and order all admitted hits, rejecting hash-only solutions."""
    if order not in ('first', 'collect'):
        raise ValueError('unsupported solution ordering')
    collided = False
    paths = []
    for rank in range(WORLD_SIZE):
        for index in range(int(solved_control[rank, 0, 0])):
            record = np.asarray(solved[rank, :, index])
            if neighborhood is None and suffixes is None:
                path = replay_solved_record(record, depth=depth, history=history,
                    initial_parents=initial_parents, initial_counts=initial_counts,
                    generators=generators, central=central)
            else:
                try:
                    path = replay_touch_record(record, depth=depth, history=history,
                        initial_parents=initial_parents, initial_counts=initial_counts,
                        generators=generators, central=central, zobrist=zobrist,
                        neighborhood=neighborhood, suffixes=suffixes)
                except TouchHashCollision:
                    collided = True
                    continue
            if max_steps is not None and len(path.moves) > max_steps:
                raise BeamDepthError(f'depth {depth} returned a path exceeding the full-path limit')
            parent = int(record[4]) | (int(record[5]) << 32)
            lo = int(record[0]) | (int(record[1]) << 32)
            hi = int(record[2]) | (int(record[3]) << 32)
            if order == 'collect':
                # SolveBucketRecordLess: length, owner, depth, parent, route,
                # hash low/high and suffix. All records here share depth.
                key = (len(path.moves), rank, depth, parent, int(record[7]), lo, hi, int(record[9]))
            else:
                key = (len(path.moves), parent, int(record[7]), hi, lo, int(record[9]), rank)
            paths.append((key, BeamSolution(path.moves, path.origin_rank, path.origin_parent)))
    if paths:
        paths.sort(key=lambda item: item[0])
        return tuple(path for _, path in paths)
    if collided:
        raise BeamDepthError(f'depth {depth} encountered a K1 hash collision; no path was accepted')
    return ()


def _select_replayed_solution(solved, solved_control, **options):
    """Select with the CUDA first-solution metadata ordering."""
    paths = _replayed_solutions(solved, solved_control, order='first', **options)
    return paths[0] if paths else None


def _make_local_depth(depth_call, neighborhood, suffixes, *, k2_scan='unrolled'):
    """Unshard replicated rank inputs, forwarding enabled touch tables."""
    def local(state, parent, gen, goal, z, model, count, depth, beam, force, neutral, destination,
              *touch):
        args = jax.tree.map(lambda x: x[0],
            (state, parent, gen, goal, z, model, count, depth, beam, force, neutral, destination))
        options = {}
        if neighborhood is not None:
            options.update(k1_table=touch[0][0], bucket_count=neighborhood.table.bucket_count)
        if suffixes is not None:
            options.update(suffix_words=touch[int(neighborhood is not None)][0],
                           suffix_count=suffixes.count)
            if k2_scan != 'unrolled':
                options['k2_scan'] = k2_scan
        return jax.tree.map(lambda x: x[None], depth_call(*args, **options))
    return local


def validate_search_inputs(parents, counts, generators, central, zobrist, architecture,
                           *, parent_batch, bank_capacity, beam_width, max_depth,
                           receive_capacity=None, resident_shards=1,
                           experimental_ring_slots=None):
    """Validate the supported geometry and state contents before device work."""
    a = architecture
    state_width = a.STATE_STORAGE_LEN
    if (state_width not in (128, 256) or not 1 <= a.STATE_LEN <= min(150, state_width - 4)
            or not 1 <= a.NUM_CLASSES <= 256 or not 1 <= a.MOVE_COUNT <= BEAM_MAX_MOVES
            or a.NORMALIZATION not in (NormalizationKind.FOLDED_BATCH_NORM, NormalizationKind.LAYER_NORM)):
        raise ValueError('unsupported bounded-search architecture')
    p, c, g, goal, z = map(np.asarray, (parents, counts, generators, central, zobrist))
    if (p.ndim != 3 or p.dtype != np.uint8 or p.shape[0] != WORLD_SIZE
            or p.shape[2] != state_width or p.shape[1] == 0
            or c.shape != (WORLD_SIZE,) or c.dtype != np.uint32
            or np.any(c > p.shape[1])):
        raise ValueError('invalid initial frontier or rank counts')
    if (g.shape != (a.MOVE_COUNT, state_width) or g.dtype != np.int32
            or goal.shape != (state_width,) or goal.dtype != np.uint8
            or z.shape != (4, state_width * a.NUM_CLASSES) or z.dtype != np.uint32):
        raise ValueError('invalid generators, goal or Zobrist table')
    if (np.any(p >= a.NUM_CLASSES) or np.any(goal >= a.NUM_CLASSES)):
        raise ValueError('state value exceeds model classes')
    if (np.any(p[:, :, a.STATE_LEN:] != 0) or np.any(goal[a.STATE_LEN:] != 0)
            or np.any(z[:, a.STATE_LEN * a.NUM_CLASSES:] != 0)):
        raise ValueError('state or Zobrist padding must be zero')
    expected = np.arange(state_width, dtype=np.int32)
    for move in g:
        if (not np.array_equal(np.sort(move[:a.STATE_LEN]), expected[:a.STATE_LEN])
                or not np.array_equal(move[a.STATE_LEN:], expected[a.STATE_LEN:])):
            raise ValueError('every generator must be a logical permutation with fixed padding')
    # Permutations preserve symbol counts. Match the native input contract for
    # every live root, but do not require unused padded slots to match the goal.
    # Chunking bounds host temporaries for large externally supplied frontiers.
    goal_multiset = np.sort(goal[:a.STATE_LEN])
    for rank, count in enumerate(c):
        for first in range(0, int(count), 2048):
            block = p[rank, first:min(first + 2048, int(count)), :a.STATE_LEN]
            mismatches = np.flatnonzero(np.any(np.sort(block, axis=1) != goal_multiset, axis=1))
            if mismatches.size:
                raise ValueError(f'state multiset differs from goal at rank {rank}, '
                                 f'parent {first + int(mismatches[0])}')
    if type(resident_shards) is not int or not 1 <= resident_shards <= 64:
        raise ValueError('resident shard count must be in [1,64]')
    if (type(parent_batch) is not int or parent_batch <= 0 or p.shape[1] % parent_batch
            or parent_batch * a.MOVE_COUNT > BEAM_MAX_BATCH_CANDIDATES
            or type(bank_capacity) is not int or not 128 <= bank_capacity <= 16384
            or bank_capacity & (bank_capacity - 1)
            or type(beam_width) is not int or not 1 <= beam_width <= min(
                0xffffffff, WORLD_SIZE * p.shape[1], 2 * WORLD_SIZE * resident_shards * bank_capacity)
            or type(max_depth) is not int or not 0 <= max_depth <= 0xffffffff):
        raise ValueError('invalid bounded-search capacities or depth')
    if (experimental_ring_slots is not None and
            (type(experimental_ring_slots) is not int or not 1 <= experimental_ring_slots <= 128)):
        raise ValueError('invalid experimental S3 ring slots')
    slot_width = (parent_batch * a.MOVE_COUNT + 127) // 128 * 128
    if experimental_ring_slots is not None and experimental_ring_slots * slot_width > 4096:
        raise ValueError('experimental S3 ring exceeds bounded wire capacity')
    batch = (parent_batch * a.MOVE_COUNT * experimental_ring_slots
             if experimental_ring_slots is not None else min(WIDTH, parent_batch * a.MOVE_COUNT))
    receive = 3 * batch if receive_capacity is None else receive_capacity
    if (type(receive) is not int or receive < 3 * batch or batch + receive > bank_capacity):
        raise ValueError('bank reserve must cover local and all three incoming batches')
    return receive


def replay_solved_record(record, *, depth, history, initial_parents, initial_counts,
                         generators, central):
    """Reconstruct source-rank history and verify every move against the goal."""
    record = np.asarray(record)
    g = np.asarray(generators)
    if (record.shape != (10,) or record.dtype != np.uint32
            or type(depth) is not int or depth <= 0 or int(record[8]) != depth
            or int(record[6]) != 0 or int(record[9]) != 0):
        raise ValueError('invalid or unsupported solved record')
    solved = HistoryEntry(int(record[4]) | (int(record[5]) << 32), int(record[7]))
    path = reconstruct_history(solved, depth=depth, world_size=WORLD_SIZE,
                               move_count=g.shape[0], read_entry=history.read_entry)
    cursor = solved
    for remaining in range(depth, 1, -1):
        cursor = history.read_entry(cursor.route_packed >> 16, remaining - 2, cursor.parent_idx)
    rank, parent = cursor.route_packed >> 16, cursor.parent_idx
    if rank >= WORLD_SIZE or parent >= int(initial_counts[rank]):
        raise ValueError('solution origin exceeds the initial frontier')
    state = np.asarray(initial_parents[rank, parent]).copy()
    for move in path.moves:
        state = state[g[move]]
    if not np.array_equal(state, central):
        raise ValueError('solution replay did not reach the goal')
    return BeamSolution(path.moves, rank, parent)


def _validate_solved_capacity(capacity):
    if type(capacity) is not int or not WIDTH <= capacity <= 4096 or capacity % WIDTH:
        raise ValueError('solved capacity must be a multiple of 128 in [128,4096]')


def _empty_depth_inputs(parents, counts, generators, central, zobrist, *,
                        bank_capacity, beam_width, depth, bins, resident_shards=1,
                        solved_capacity=DEFAULT_SOLVED_CAPACITY, neutral_capacity=WIDTH):
    if type(resident_shards) is not int or not 1 <= resident_shards <= 64:
        raise ValueError('resident shard count must be in [1,64]')
    _validate_solved_capacity(solved_capacity)
    if (type(neutral_capacity) is not int or not WIDTH <= neutral_capacity <= 4096
            or neutral_capacity & (neutral_capacity - 1)):
        raise ValueError('invalid neutral wire capacity')
    zero = np.zeros((WORLD_SIZE, 1, WIDTH), np.uint32)
    banks = np.zeros((WORLD_SIZE, resident_shards, 8, bank_capacity), np.uint32)
    banks[:, :, 6, :] = INVALID
    controls = np.zeros((WORLD_SIZE, resident_shards, 8, WIDTH), np.uint32)
    hist = np.zeros((WORLD_SIZE, 2 * resident_shards, (bins + 127) // 128 * 128), np.uint32)
    active = zero.copy()
    active[:, 0, :2 * resident_shards:2] = 1
    threshold = np.zeros((WORLD_SIZE, 2, WIDTH), np.uint32)
    threshold[:, 0, 0] = INVALID
    stream = StreamRoundState(banks, banks.copy(), controls, hist, hist.copy(), active,
        np.zeros((WORLD_SIZE, 4, WIDTH), np.uint32), threshold, np.zeros_like(threshold), zero.copy())
    candidates = CandidateRoundState(stream, np.zeros((WORLD_SIZE, 10, solved_capacity), np.uint32),
        np.zeros((WORLD_SIZE, 4, WIDTH), np.uint32), zero.copy(), zero.copy())
    beam = np.zeros((WORLD_SIZE, 2, WIDTH), np.uint32)
    beam[:, 0, 0] = beam_width
    neutral = np.zeros((WORLD_SIZE, 8, neutral_capacity), np.uint32)
    neutral[:, 6] = INVALID
    per_rank = (beam_width + WORLD_SIZE - 1) // WORLD_SIZE
    output_capacity = max(WIDTH, ((per_rank + WIDTH - 1) // WIDTH) * WIDTH)
    marks = np.zeros((WORLD_SIZE, 1, output_capacity), np.uint32)
    destination = FinalMaterializationState(np.zeros((WORLD_SIZE, output_capacity, parents.shape[2]), np.uint8),
        np.zeros((WORLD_SIZE, output_capacity // WIDTH, 5, WIDTH), np.uint32), marks.copy(),
        np.zeros((WORLD_SIZE, 2, WIDTH), np.uint32), marks.copy(),
        np.zeros((WORLD_SIZE, 2, WIDTH), np.uint32), zero.copy())
    broadcast = lambda x: np.broadcast_to(x, (WORLD_SIZE, *x.shape)).copy()
    return (candidates, parents, broadcast(generators), broadcast(central), broadcast(zobrist),
            np.asarray(counts, np.uint32)[:, None], np.full((WORLD_SIZE, 1), depth, np.uint32),
            beam, np.zeros((WORLD_SIZE, 1), np.uint32), neutral, destination)


def search_model_frontiers(*, parents, counts, generators, central, zobrist, weights,
                           architecture, beam_width, max_depth, parent_batch=None,
                           bank_capacity=None, devices=None, pallas_options=None,
                           k1_radius=0, k2_radius=0, k1_bucket_count=1024,
                           k1_max_entries=2048, k2_max_count=128, solution_mode='first',
                           collect_extra_depths=1, max_collected_solutions=2000,
                           inference_batch=None, k2_scan='loop_tiled', resident_shards=1,
                           solved_capacity=DEFAULT_SOLVED_CAPACITY,
                           reflect_mode='off', reflection_source=None, scoring_precision='bf16',
                           experimental_depth_stop=True, experimental_ring_slots=None,
                           experimental_live_schedule=False, experimental_bounded_live_loop=False,
                           experimental_tiled_transport=False,
                           experimental_async_history=False, experimental_pipeline_tiles=False,
                           experimental_overlap_local_transport=False,
                           experimental_split_peer_transport=False,
                           experimental_s4_during_peer_dma=False,
                           experimental_split_peer_score_overlap=False,
                           experimental_split_peer_s2_overlap=False,
                            experimental_s2_ready_rings=1,
                           experimental_independent_s2=False, experimental_independent_s4=False,
                           experimental_prefetch_score_groups=False,
                           experimental_scatter_histogram=False):
    """Search from a padded rank-local initial frontier on four physical TPUs.

    ``parents`` is uint8 [4,N,storage_width], with uint32 ``counts`` [4].
    Generators are shared int32 [moves,storage_width], and Zobrist words shared
    uint32 [4,storage_width*classes]. Each live root must have the goal's
    symbol multiset, a necessary but not sufficient condition for reachability.
    A 256-byte storage width is experimental.
    Optional K1 inverse-neighborhood hits and K2 suffixes are bounded at setup;
    The default ``loop_tiled`` K2 scan uses a bounded graph; ``unrolled``
    expands a static device dispatch per suffix. Both have run on v5e.
    ``first`` completes the depth after a hit and selects the best replay-valid
    solution, as in the multi-rank source dispatcher. This default
    ``experimental_depth_stop`` path has not been validated on physical TPU;
    setting it to false restores the older early-stop behavior. ``collect``
    continues for the requested extra depths and returns distinct replayed
    paths up to the cap. Paths from distinct initial frontier entries are
    distinct, even when their move sequences match. Initial goals stop at
    depth zero. ``max_depth`` limits the complete path, including K1/K2. K1
    takes priority when the requested radii cannot both fit in that limit.
    The remaining budget bounds forward expansions. A first hit leaves
    ``published`` and ``counts`` at the previous fully published depth.
    Omitted parent/bank sizes are selected from the supplied frontier, move
    count and beam; explicitly supplied values are never silently enlarged.
    Set ``inference_batch`` to a multiple of ``parent_batch`` to bound model
    workspace and feed each score group into candidate processing immediately.
    ``resident_shards`` selects 1..64 independent hash partitions per rank;
    the final cutoff and beam are global. Two shards have been exercised on
    physical v5e and increase histogram and sort memory.
    ``solved_capacity`` allocates 128..4096 solved records per rank and depth,
    in multiples of 128, defaulting to 1024 as in MultiGPUBeamSearch. In collect
    mode overflow raises. In first mode selection uses the retained records
    and reports the overflow ranks and attempted per-rank counts in the result.
    ``fp16_precise`` is an experimental multi-output folded-BN scorer using
    FP16 source values represented in float32; it is not a CUDA parity claim.
    ``experimental_ring_slots`` groups that many S2 batches into one S3 ring;
    it supports independently sized grouped ``inference_batch`` and has run
    on four physical v5e chips. This flag alone does not imply overlap.
    ``experimental_live_schedule`` bounds all ranks to the agreed maximum live
    count; its combination with the whole-ring prototype has run on four v5e.
    ``experimental_bounded_live_loop`` also stops traversing the unused tail of
    the ring schedule; it requires the ring and rank-wide live scheduling.
    ``experimental_tiled_transport`` sends only nonempty 128-record tiles and
    requires the experimental ring and has run on four v5e. These paths are
    serialized and do not prove stage overlap or full CUDA dispatcher parity.
    ``experimental_async_history`` starts the selected-history transfer and
    validation on a host worker while at most the next private depth executes.
    Results and solution replay wait for the full checked history. Actual
    device/transfer overlap must be measured on the target TPU.
    ``experimental_pipeline_tiles`` starts multiple independent S5 tile DMAs
    before waiting for them; it requires tiled transport. This does not overlap
    the inference, deduplication or S4 stages.
    ``experimental_independent_s2`` removes the solved-admission dependency
    between private S2 slots in an S3 ring. It does not guarantee concurrent
    execution; ordered solved admission and fatal-result rejection remain.
    ``experimental_prefetch_score_groups`` prepares the following model group
    independently while admitting a ring. Groups must align to complete rings;
    the flag alone does not establish device overlap or a speedup.
    ``experimental_split_peer_s2_overlap`` prepares a bounded queue of private
    S2 rings between peer start and wait. ``experimental_s2_ready_rings`` sets
    its capacity to 1-4 and defaults to one; S3 still consumes in source order.
    This is not the CUDA outer ``ring_count`` pool and does not establish actual
    hardware concurrency or full dispatcher parity.
    ``experimental_independent_s4`` schedules independent S4 pairs in ring and
    drain calls; pressure remains serialized. It does not establish concurrent
    hardware execution, S3/S4 overlap or full dispatcher parity.
    ``experimental_s4_during_peer_dma`` services already-ready S4 pairs after
    the first split-peer DMA starts and before local S3 admission. It requires
    split-peer plus local-transport overlap and retains the ordinary post-S3
    service for records admitted by the current ring. It remains experimental
    until physical parity, failure rollback and overlap are measured.
    ``experimental_scatter_histogram`` uses a JAX scatter to count S4 scores.
    Its isolated histogram and integrated S4/pressure cases were checked on v5e;
    these checks do not establish complete MultiGPU parity.
    A capacity, collective, history, collision or collect-mode solved-overflow
    failure raises BeamDepthError and never returns a partially published result.
    """
    if reflect_mode not in ('off', 'after_original', 'only'):
        raise ValueError('reflect_mode must be off, after_original or only')
    if reflect_mode != 'off':
        options = dict(locals())
        options.pop('reflect_mode')
        options.pop('reflection_source')
        from .beam_reflection import search_with_reflection
        return search_with_reflection(search_model_frontiers, options,
            reflect_mode=reflect_mode, reflection_source=reflection_source)
    _validate_solution_options(solution_mode, collect_extra_depths, max_collected_solutions)
    if k2_scan not in ('unrolled', 'loop_tiled'):
        raise ValueError('unsupported K2 scan')
    if scoring_precision not in ('bf16', 'fp16_precise'):
        raise ValueError('unsupported scoring precision')
    if type(experimental_depth_stop) is not bool:
        raise ValueError('experimental_depth_stop must be bool')
    if type(experimental_live_schedule) is not bool:
        raise ValueError('experimental_live_schedule must be bool')
    if (type(experimental_bounded_live_loop) is not bool
            or (experimental_bounded_live_loop and
                (not experimental_live_schedule or experimental_ring_slots is None))):
        raise ValueError('bounded live loop requires live schedule and an S3 ring')
    if type(experimental_scatter_histogram) is not bool:
        raise ValueError('experimental_scatter_histogram must be bool')
    if (type(experimental_tiled_transport) is not bool
            or (experimental_tiled_transport and experimental_ring_slots is None)):
        raise ValueError('experimental tiled transport requires an S3 ring')
    if type(experimental_async_history) is not bool:
        raise ValueError('experimental_async_history must be bool')
    if (type(experimental_pipeline_tiles) is not bool
            or (experimental_pipeline_tiles and not experimental_tiled_transport)):
        raise ValueError('experimental pipeline requires tiled transport')
    if (type(experimental_overlap_local_transport) is not bool
            or (experimental_overlap_local_transport and not experimental_tiled_transport)):
        raise ValueError('experimental local transport overlap requires tiled transport')
    if (type(experimental_split_peer_transport) is not bool or
            (experimental_split_peer_transport and
             not experimental_tiled_transport)):
        raise ValueError('split peer transport requires tiled transport')
    if (type(experimental_s4_during_peer_dma) is not bool
            or (experimental_s4_during_peer_dma and
                (experimental_ring_slots is None or not experimental_tiled_transport
                 or not experimental_split_peer_transport
                 or not experimental_overlap_local_transport))):
        raise ValueError('S4 during peer DMA requires split-peer and local-overlap ring transport')
    if (type(experimental_split_peer_score_overlap) is not bool or
            (experimental_split_peer_score_overlap and
             (not experimental_split_peer_transport or not experimental_prefetch_score_groups))):
        raise ValueError('score/peer overlap requires split transport and aligned score prefetch')
    if (type(experimental_split_peer_s2_overlap) is not bool or
            (experimental_split_peer_s2_overlap and
             (not experimental_split_peer_score_overlap or not experimental_independent_s2
              or (solution_mode == 'first' and not experimental_depth_stop)))):
        raise ValueError('S2/peer overlap requires independent S2, score overlap and first-solution depth stop')
    if (type(experimental_s2_ready_rings) is not int or not 1 <= experimental_s2_ready_rings <= 4
            or (experimental_s2_ready_rings > 1 and not experimental_split_peer_s2_overlap)):
        raise ValueError('multiple S2 ready rings require split-peer S2 overlap and a count in [1,4]')
    if (type(experimental_independent_s2) is not bool
            or (experimental_independent_s2 and experimental_ring_slots is None)):
        raise ValueError('experimental independent S2 requires an S3 ring')
    if (type(experimental_independent_s4) is not bool
            or (experimental_independent_s4 and experimental_ring_slots is None)):
        raise ValueError('experimental independent S4 requires an S3 ring')
    if (type(experimental_prefetch_score_groups) is not bool
            or (experimental_prefetch_score_groups
                and (experimental_ring_slots is None or inference_batch is None))):
        raise ValueError('score prefetch requires aligned model groups and an S3 ring')
    if experimental_ring_slots is not None and solution_mode == 'first' and not experimental_depth_stop:
        raise ValueError('experimental S3 rings require depth-boundary stop')
    _validate_solved_capacity(solved_capacity)
    collector = (_SolutionCollector(extra_depths=collect_extra_depths, max_solutions=max_collected_solutions)
                 if solution_mode == 'collect' else None)
    parent_shape = np.shape(parents)
    if len(parent_shape) != 3:
        raise ValueError('invalid initial frontier or rank counts')
    parent_batch, bank_capacity = _resolve_search_geometry(
        parent_shape[1], architecture.MOVE_COUNT, beam_width, resident_shards,
        parent_batch, bank_capacity, inference_batch, experimental_ring_slots)
    receive = validate_search_inputs(parents, counts, generators, central, zobrist, architecture,
        parent_batch=parent_batch, bank_capacity=bank_capacity, beam_width=beam_width, max_depth=max_depth,
        resident_shards=resident_shards, experimental_ring_slots=experimental_ring_slots)
    forward_depth_limit, effective_k1, effective_k2 = _forward_depth_budget(
        max_depth, k1_radius, k2_radius)
    if (inference_batch is not None and (type(inference_batch) is not int
            or inference_batch <= 0 or inference_batch % parent_batch)):
        raise ValueError('inference batch must be a positive multiple of parent batch')
    if (experimental_prefetch_score_groups
            and inference_batch % (parent_batch * experimental_ring_slots)):
        raise ValueError('score prefetch requires model groups aligned with complete rings')
    parents, counts, generators, central, zobrist = map(np.asarray,
        (parents, counts, generators, central, zobrist))
    model_architecture, scalar_model = model_scoring_architecture(weights, architecture)
    if isinstance(weights, Cube555MLPWeights):
        validate_cube555_mlp_shapes(parents[0], weights, model_architecture)
    elif isinstance(weights, Cube555TransformerWeights):
        validate_cube555_transformer_shapes(parents[0], weights, model_architecture)
    elif isinstance(weights, Cube555EnsembleWeights):
        validate_cube555_ensemble_shapes(parents[0], weights, model_architecture)
    elif architecture.NORMALIZATION is NormalizationKind.LAYER_NORM:
        validate_native_layernorm_shapes(parents[0], weights, model_architecture)
    else:
        _validate_shapes(parents[0], weights, model_architecture)
    if scoring_precision == 'fp16_precise':
        if (not isinstance(weights, Stream1Weights) or scalar_model
                or architecture.NORMALIZATION is not NormalizationKind.FOLDED_BATCH_NORM or pallas_options):
            raise ValueError('FP16-preserving scoring requires a multi-output folded-BN MLP without Pallas model options')
        for value in jax.tree.leaves(weights):
            if value.dtype != jnp.float32:
                raise ValueError('FP16-preserving search requires float32 source values')
            flat = np.asarray(jax.device_get(value)).reshape(-1)
            for first in range(0, flat.size, 1 << 20):
                chunk = flat[first:first + (1 << 20)]
                if (not np.isfinite(chunk).all() or np.any(np.abs(chunk) > 65504)
                        or not np.array_equal(chunk, chunk.astype(np.float16).astype(np.float32))):
                    raise ValueError('float32 weights must contain finite, exactly representable FP16 values')
    elif not isinstance(weights, (Cube555MLPWeights, Cube555TransformerWeights, Cube555EnsembleWeights)) and any(x.dtype != jnp.bfloat16 for x in jax.tree.leaves(weights)):
        raise ValueError('bounded-search weights must be BF16')
    neighborhood, suffixes = _prepare_touch_search(generators, central, zobrist, architecture,
        k1_radius=effective_k1, k2_radius=effective_k2, k1_bucket_count=k1_bucket_count,
        k1_max_entries=k1_max_entries, k2_max_count=k2_max_count)
    initial_counts = tuple(map(int, counts))
    initial_goals = []
    for rank, count in enumerate(initial_counts):
        for idx in range(count):
            if np.array_equal(parents[rank, idx], central):
                initial_goals.append(BeamSolution((), rank, idx))
                if collector is None:
                    return BeamSearchResult('solved', 0, initial_goals[0], initial_counts, None,
                                            (initial_goals[0],))
    if initial_goals:
        collector.add_depth(0, initial_goals)
        return BeamSearchResult('solved', 0, collector.best, initial_counts, None,
                                tuple(collector.solutions), 'initial_goal')
    if not any(initial_counts) or max_depth == 0:
        status = 'exhausted' if not any(initial_counts) else 'depth_limit'
        return BeamSearchResult(status, 0, None, initial_counts, None,
                                (), status if collector is not None else None)
    devices = tuple(jax.local_devices(backend='tpu') if devices is None else devices)
    if (jax.process_count() != 1 or len(devices) != WORLD_SIZE or len(set(devices)) != WORLD_SIZE
            or any(d.platform != 'tpu' or d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'}
                   for d in devices)):
        raise ValueError('bounded search requires four distinct local TPU v5e devices')
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    sharding = jax.sharding.NamedSharding(mesh, part)
    replicated_weights = jax.tree.map(lambda x: np.broadcast_to(np.asarray(jax.device_get(x)),
                                    (WORLD_SIZE, *x.shape)).copy(), weights)
    weight_specs = jax.tree.map(lambda _: part, replicated_weights)
    stream_specs = StreamRoundState(*(part,) * len(StreamRoundState._fields))
    candidate_specs = CandidateRoundState(stream_specs, *(part,) * 4)
    final_specs = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
    result_specs = FixedScoreDepthAttempt(candidate_specs, final_specs, *(part,) * 6)
    bins = int(BeamConfig.SCORE_MAX_Q) * BeamConfig.SCORE_SCALE + 1
    stream3_batch = (parent_batch * architecture.MOVE_COUNT * experimental_ring_slots
                     if experimental_ring_slots is not None
                     else min(WIDTH, parent_batch * architecture.MOVE_COUNT))
    slot_width = ((parent_batch * architecture.MOVE_COUNT + WIDTH - 1) // WIDTH) * WIDTH
    wire_capacity = (1 << (experimental_ring_slots * slot_width - 1).bit_length()
                     if experimental_ring_slots is not None else WIDTH)
    depth_call = make_model_score_depth_call(mesh, architecture, parent_batch=parent_batch, bins=bins,
        period=2**31, clean_ready_threshold=bank_capacity, dirty_trigger=bank_capacity + 1,
        stream3_batch_candidates=stream3_batch,
        recv_slot_capacity=receive, pallas_options=pallas_options, inference_batch=inference_batch,
        stop_on_found=collector is None, scoring_precision=scoring_precision,
        experimental_depth_stop=experimental_depth_stop, experimental_ring_slots=experimental_ring_slots,
        experimental_live_schedule=experimental_live_schedule,
        experimental_bounded_live_loop=experimental_bounded_live_loop,
        experimental_tiled_transport=experimental_tiled_transport,
        experimental_pipeline_tiles=experimental_pipeline_tiles,
        experimental_overlap_local_transport=experimental_overlap_local_transport,
        experimental_split_peer_transport=experimental_split_peer_transport,
        experimental_s4_during_peer_dma=experimental_s4_during_peer_dma,
        experimental_split_peer_score_overlap=experimental_split_peer_score_overlap,
        experimental_split_peer_s2_overlap=experimental_split_peer_s2_overlap,
        experimental_s2_ready_rings=experimental_s2_ready_rings,
        experimental_independent_s2=experimental_independent_s2,
        experimental_independent_s4=experimental_independent_s4,
        experimental_prefetch_score_groups=experimental_prefetch_score_groups,
        experimental_scatter_histogram=experimental_scatter_histogram)

    broadcast = lambda x: np.broadcast_to(x, (WORLD_SIZE, *x.shape)).copy()
    touch_arrays = []
    if neighborhood is not None:
        touch_arrays.append(broadcast(neighborhood.table.words))
    if suffixes is not None:
        touch_arrays.append(broadcast(suffixes.words))

    local = _make_local_depth(depth_call, neighborhood, suffixes, k2_scan=k2_scan)
    call = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(candidate_specs, part, part, part, part, weight_specs,
                  part, part, part, part, part, final_specs, *(part for _ in touch_arrays)),
        out_specs=result_specs, check_vma=False))
    published = PublishedBeamDepth(0,
        tuple(jax.device_put(parents[r], devices[r]) for r in range(WORLD_SIZE)),
        initial_counts, RankHistoryStore(world_size=WORLD_SIZE))
    frontier = parents
    resident_args = None
    def checked_publication(value):
        try:
            return resolve_final_publication(value)
        except Exception as exc:
            raise BeamDepthError(f'depth {value.depth} history was not published') from exc

    with (ThreadPoolExecutor(max_workers=1) if experimental_async_history
          else nullcontext()) as history_executor:
        for number in range(1, forward_depth_limit + 1):
            if resident_args is None:
                args = _empty_depth_inputs(frontier, published.counts, generators, central, zobrist,
                                           bank_capacity=bank_capacity, beam_width=beam_width,
                                           depth=number, bins=bins, resident_shards=resident_shards,
                                           solved_capacity=solved_capacity, neutral_capacity=wire_capacity)
                args = (*args[:5], replicated_weights, *args[5:], *touch_arrays)
                # The compiled call does not donate its inputs: this clean template,
                # the model and the graph remain immutable for every later depth.
                resident_args = jax.device_put(args, sharding)
                args = resident_args
                del replicated_weights
                touch_arrays.clear()
            else:
                rank_counts, depth_value = jax.device_put((
                    np.asarray(published.counts, np.uint32)[:, None],
                    np.full((WORLD_SIZE, 1), number, np.uint32)), sharding)
                args = (resident_args[0], frontier, *resident_args[2:6], rank_counts,
                        depth_value, *resident_args[8:])
            attempt = call(*args)
            errors, stops, target_rows, solved_control = jax.device_get((
                (attempt.candidates.error, attempt.final.error,
                 attempt.response_error, attempt.history_error),
                attempt.candidates.stop, attempt.target_counts,
                attempt.candidates.solved_control))
            if np.any(errors[0]):
                def summarize_error(value):
                    array = np.asarray(value)
                    return [
                        [*(int(index) for index in location), int(array[tuple(location)])]
                        for location in np.argwhere(array != 0)
                    ]

                # Preserve compact device-side bank controls in the exception.
                # In particular, a common candidate error can otherwise hide
                # whether S3 admission failed after its A/B reservation check.
                control_lanes = np.asarray(jax.device_get(
                    attempt.candidates.streams.controls[..., 0]))
                stage_errors = {
                    name: summarize_error(value)
                    for name, value in zip(
                        ('candidate', 'final', 'response', 'history'), errors, strict=True)
                }
                raise BeamDepthError(
                    f'depth {number} failed its device acceptance checks; '
                    f'nonzero_error_lanes={stage_errors}; '
                    f'stream_control_lane0_by_rank_shard={control_lanes.tolist()}; '
                    f'target_counts={np.asarray(target_rows).tolist()}; '
                    f'stop_lanes={summarize_error(stops)}; '
                    f'solved_control_lane0={np.asarray(solved_control)[:, :, 0].tolist()}')
            attempted_counts = np.asarray(solved_control[:, 0, 0])
            overflow_mask = (np.asarray(solved_control[:, 1, 0]) != 0) | (attempted_counts > solved_capacity)
            if collector is not None and np.any(overflow_mask):
                raise BeamDepthError(f'depth {number} exceeded its solved-record capacity')
            stop_values = np.asarray(stops)[:, 0, 0]
            if (stop_values.shape != (WORLD_SIZE,) or np.any(stop_values > 1)
                    or not np.all(stop_values == stop_values[0])):
                raise BeamDepthError(f'depth {number} returned inconsistent stop decisions')
            replay_options = dict(depth=number,
                initial_parents=parents, initial_counts=initial_counts,
                generators=generators, central=central, zobrist=zobrist,
                neighborhood=neighborhood, suffixes=suffixes, max_steps=max_depth)
            if stop_values[0]:
                if collector is not None:
                    raise BeamDepthError(f'depth {number} stopped unexpectedly in collect mode')
                published = checked_publication(published)
                replay_options['history'] = published.history
                solved = jax.device_get(attempt.candidates.solved)
                retained_control = np.array(solved_control, copy=True)
                retained_control[:, 0, 0] = np.minimum(attempted_counts, solved.shape[2])
                solution = _select_replayed_solution(solved, retained_control, **replay_options)
                if solution is None:
                    raise BeamDepthError(f'depth {number} stopped without a solution record')
                return BeamSearchResult('solved', number, solution, published.counts, published, (solution,),
                    solved_overflow_ranks=tuple(int(rank) for rank in np.flatnonzero(overflow_mask)),
                    solved_attempted_counts=tuple(int(count) for count in attempted_counts))
            if collector is None and np.any(solved_control[:, 0, 0]):
                raise BeamDepthError(f'depth {number} recorded a solution without a stop decision')
            if any(np.any(x) for x in errors[1:]):
                raise BeamDepthError(f'depth {number} failed its device acceptance checks')
            if (target_rows.shape != (WORLD_SIZE, WORLD_SIZE)
                    or not np.all(target_rows == target_rows[0])
                    or np.any(target_rows[0] > parents.shape[1])
                    or int(target_rows[0].sum()) > beam_width):
                raise BeamDepthError(f'depth {number} returned invalid target counts')
            states = split_sharded_final_epoch_states(attempt.final, world_size=WORLD_SIZE)
            previous = published
            publication_args = dict(states_by_rank=states,
                target_counts=np.asarray(target_rows[0], np.uint32), move_count=architecture.MOVE_COUNT)
            if history_executor is None:
                published = commit_final_epoch_states(previous, **publication_args)
            else:
                published = submit_final_epoch_states(previous, **publication_args,
                                                      executor=history_executor)
                # One next depth may run while the preceding history is pending.
                # Once that depth ends, start its transfer and join the predecessor
                # before starting another; this bounds queued private history to two.
                checked_publication(previous)
            if published is previous or published.depth != number:
                raise BeamDepthError(f'depth {number} was not published')
            if collector is not None:
                if np.any(attempted_counts):
                    published = checked_publication(published)
                    replay_options['history'] = published.history
                    solved = jax.device_get(attempt.candidates.solved)
                    collector.add_depth(number, _replayed_solutions(solved, solved_control,
                                        order='collect', **replay_options))
                reason = collector.stop_reason(number)
                if reason is not None:
                    published = checked_publication(published)
                    return BeamSearchResult('solved', number, collector.best, published.counts, published,
                                            tuple(collector.solutions), reason)
            if not any(published.counts):
                published = checked_publication(published)
                return BeamSearchResult('solved' if collector is not None and collector.solutions else 'exhausted',
                                        number, collector.best if collector is not None else None,
                                        published.counts, published,
                                        tuple(collector.solutions) if collector is not None else (),
                                        'exhausted' if collector is not None else None)
            if number < forward_depth_limit:
                capacity = parents.shape[1]
                shards = []
                for f in published.frontiers:
                    if capacity < f.shape[0]:
                        f = f[:capacity]
                    elif capacity > f.shape[0]:
                        f = jnp.pad(f, ((0, capacity - f.shape[0]), (0, 0)))
                    shards.append(f[None])
                frontier = jax.make_array_from_single_device_arrays((WORLD_SIZE, capacity, architecture.STATE_STORAGE_LEN),
                                                                     sharding, shards)
        published = checked_publication(published)
        return BeamSearchResult('solved' if collector is not None and collector.solutions else 'depth_limit',
                                forward_depth_limit, collector.best if collector is not None else None,
                                published.counts, published,
                                tuple(collector.solutions) if collector is not None else (),
                                'depth_limit' if collector is not None else None)
