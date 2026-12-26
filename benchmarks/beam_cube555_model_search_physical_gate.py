"""Model-backed Cube555 replay through the donor-style TPU search driver.

This entrypoint is intended for four physical TPU v5e devices. It loads the
public Artgor ResMLPQ checkpoint, scores parent states with the two separately
compiled exact TPU inference stages, and sends the resulting 30 Q values per
parent through the MultiGPUBeamSearch candidate ring and depth publisher.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from benchmarks.layernorm_quality import Puzzle


# Unmodified jax_beam_spmd_v_only.py in the archived Kaggle baseline-engine.
_KAGGLE_REFERENCE_ENGINE_SHA256 = "cb62b5e8319b44907114ca1feb06147024afd6c0e4bbc3af5c5fff84501f51f8"
_TPU_STEP_TIMING_ENDPOINT = "device frontier and host uint64 parent/uint32 route history ready"
_TPU_COMPACT_STEP_TIMING_ENDPOINT = "device frontier and host packed uint32 history ready"
TORCH_TPU_DEPTH_SCOPE = "frozen full frontier, including S1-S5, balance, and host parent/route history"
_CUDA_RESIDENT_KEYS_ENDPOINT = "device-resident full-corpus score keys and numeric guard"
_TPU_RESIDENT_KEYS_ENDPOINT = "device-resident full-corpus score keys and rank-local numeric status"
# Native probe: 150 positions × 24 embedding features into 1024 channels,
# two 1024-square layers in each of ten residual blocks, and the 30-move head.
_CUBE555_NATIVE_DENSE_FLOPS_PER_PARENT = 2 * (150 * 24 * 1024 + 20 * 1024**2 + 1024 * 30)


@dataclass(frozen=True)
class CompetitionTask:
    initial_state_id: int
    initial_state: np.ndarray
    known_solution: tuple[int, ...] | None


@dataclass(frozen=True)
class SearchGeometry:
    """One immutable set of rank-local candidate and A/B capacities."""
    rank_count: int
    frontier_capacity: int
    parents_per_slot: int
    slot_count: int
    move_count: int
    candidate_capacity: int
    max_live_candidates: int
    receive_capacity: int
    bank_capacity: int
    resident_reserve: int
    s4_clean_ready_threshold: int
    s4_dirty_trigger: int
    ring_pool_slots: int
    required_capacity: int
    free_after_reservation: int
    free_after_resident_reserve: int

    def stream3_call_kwargs(self):
        """Pass this immutable preflight plan unchanged into the S3 factory."""
        return {
            "candidate_capacity": self.candidate_capacity,
            "receive_capacity": self.receive_capacity,
            "bank_capacity": self.bank_capacity,
            "resident_reserve": self.resident_reserve,
        }


def resolve_search_geometry(donor_gate, *, beam_count: int,
                            parents_per_slot: int | None = None) -> SearchGeometry:
    """Resolve and preflight the complete per-run S3/A/B envelope.

    The parent window determines the full peer envelope. Enlarge the padded
    candidate pitch and each bank only when the requested geometry needs it.
    """
    from tpu_beam_search.beam_s4_ready import clean_ready_threshold
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    if type(beam_count) is not int or not 1 <= beam_count < 0x80000000:
        raise ValueError("beam_count must fit the positive signed32 search ABI")
    parent_window = (donor_gate.PARENTS_PER_SLOT if parents_per_slot is None
                     else parents_per_slot)
    rank_count = int(donor_gate.RANKS)
    slot_count = int(donor_gate.SLOT_COUNT)
    move_count = int(donor_gate.MOVE_COUNT)
    shard_count = int(donor_gate.SHARD_COUNT)
    local_frontier = (beam_count + rank_count - 1) // rank_count
    required_frontier = 1 << (local_frontier - 1).bit_length()
    frontier_capacity = max(int(donor_gate.FRONTIER_CAPACITY), required_frontier)
    resident_reserve = (frontier_capacity + shard_count - 1) // shard_count
    if (type(parent_window) is not int or parent_window <= 0
            or parent_window * slot_count * move_count < 128
            or (parent_window * slot_count * move_count) % 128):
        raise ValueError("parent window must produce 128-aligned candidate tiles")
    max_live_candidates = parent_window * slot_count * move_count
    receive_capacity = (rank_count - 1) * max_live_candidates
    candidate_capacity = max(int(donor_gate.CANDIDATE_CAPACITY),
                             1 << (max_live_candidates - 1).bit_length())
    required_bank = max_live_candidates + receive_capacity + resident_reserve
    bank_capacity = max(int(donor_gate.BANK_CAPACITY),
                        1 << (required_bank - 1).bit_length())
    plan = make_stream3_capacity_plan(
        rank_count=rank_count,
        candidate_capacity=candidate_capacity,
        max_live_candidates=max_live_candidates,
        receive_capacity=receive_capacity,
        bank_capacity=bank_capacity,
        resident_reserve=resident_reserve,
    )
    # CUDA auto mode aligns global K to world_size * shards * 1024. At fixed
    # Cube555 geometry and bank size its score favors fewer S4 jobs. The widest
    # batch is the whole logical shard or a doubled unit within half the bound.
    batch_alignment = 1024
    global_alignment = rank_count * shard_count * batch_alignment
    logical_shard_size = ((beam_count + global_alignment - 1) // global_alignment
                          * batch_alignment)
    doubling_limit = max(logical_shard_size, max_live_candidates) // 2
    doubled_batch = batch_alignment
    while 2 * doubled_batch <= doubling_limit:
        doubled_batch *= 2
    return SearchGeometry(
        rank_count=rank_count,
        frontier_capacity=frontier_capacity,
        parents_per_slot=parent_window,
        slot_count=slot_count,
        move_count=move_count,
        candidate_capacity=candidate_capacity,
        max_live_candidates=max_live_candidates,
        receive_capacity=receive_capacity,
        bank_capacity=bank_capacity,
        resident_reserve=resident_reserve,
        s4_clean_ready_threshold=clean_ready_threshold(
            capacity=bank_capacity, logical_shards=shard_count,
            stream3_batch=max_live_candidates),
        s4_dirty_trigger=max(logical_shard_size, doubled_batch),
        ring_pool_slots=int(donor_gate.RING_COUNT),
        required_capacity=plan.required_capacity,
        free_after_reservation=int(plan.free_after_reservation),
        free_after_resident_reserve=int(plan.free_after_resident_reserve),
    )


def resolve_stream3_period(donor_gate, geometry: SearchGeometry, *,
                           pressure_only: bool = False) -> int:
    """Match the donor's multi-rank S5 cadence in completed S4 jobs."""
    if type(pressure_only) is not bool:
        raise ValueError("pressure_only must be bool")
    logical_shards = int(donor_gate.SHARD_COUNT)
    if not pressure_only:
        # CUDA dispatcher uses storage_shard_count, including both A/B banks.
        return max(1, 2 * logical_shards)
    parents_per_ring = geometry.parents_per_slot * geometry.slot_count
    ring_epochs_bound = (
        geometry.frontier_capacity + parents_per_ring - 1) // parents_per_ring
    # Normal service claims at most one physical bank per logical shard per ring.
    return ring_epochs_bound * logical_shards + 1


def stream3_reservation_report(geometry: SearchGeometry):
    """Report the immutable per-owner-shard S3 reserve plan."""
    return {
        "max_live_local_candidates": geometry.max_live_candidates,
        "aggregate_incoming_candidates": geometry.receive_capacity,
        "resident_reserve": geometry.resident_reserve,
        "bank_capacity": geometry.bank_capacity,
        "required_before_resident_reserve": geometry.required_capacity,
        "free_after_reservation": geometry.free_after_reservation,
        "free_after_resident_reserve": geometry.free_after_resident_reserve,
    }


def ring_count_for_frontier(input_counts, geometry: SearchGeometry) -> int:
    """Count parent windows from the immutable per-run search geometry."""
    counts = tuple(input_counts)
    parents_per_ring = geometry.parents_per_slot * geometry.slot_count
    if (not counts or parents_per_ring <= 0
            or any(type(count) is not int or count < 0 for count in counts)):
        raise ValueError("invalid frontier counts or parent-window geometry")
    return (max(counts) + parents_per_ring - 1) // parents_per_ring


def resmlpq_dense_flops_per_parent(weights) -> int:
    """Count two FLOPs per logical multiply-add in the prepared Q scorer."""
    input_macs = math.prod(weights.input.dense.weight.shape)
    residual_macs = sum(
        math.prod(block.first.dense.weight.shape)
        + math.prod(block.second.dense.weight.shape)
        for block in weights.residuals)
    output_macs = math.prod(weights.output.weight.shape)
    return 2 * (input_macs + residual_macs + output_macs)


def completed_layer_dense_metrics(*, status, live_parents, flops_per_parent,
                                  elapsed_seconds):
    """Report useful scorer work over a full search depth through publication."""
    useful_flops = live_parents * flops_per_parent if status == "published" else None
    return {
        "useful_dense_scorer_flops": useful_flops,
        "whole_layer_equivalent_useful_dense_tflops": (
            useful_flops / elapsed_seconds / 1e12
            if useful_flops is not None and elapsed_seconds > 0 else None),
    }


def find_solution_within_depth(puzzle: Puzzle, initial_state, *, max_depth: int):
    """Return a shortest forward move path within a small exact depth bound.

    This helper is only for establishing a known solution for shallow published
    benchmark rows. The trained search under test does not call it.
    """
    if not isinstance(puzzle, Puzzle):
        raise TypeError("puzzle must be a validated layernorm_quality.Puzzle")
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    initial = np.asarray(initial_state)
    goal = np.asarray(puzzle.solved)
    moves = np.asarray(puzzle.moves)
    if (initial.ndim != 1 or initial.dtype != np.uint8
            or goal.shape != initial.shape or goal.dtype != np.uint8
            or moves.ndim != 2 or moves.shape[1] != initial.size
            or not np.issubdtype(moves.dtype, np.integer)):
        raise ValueError("task state and puzzle permutations have incompatible shapes")
    if np.array_equal(initial, goal):
        return ()

    queue = deque(((initial.copy(), ()),))
    seen = {initial.tobytes()}
    for _ in range(max_depth):
        next_depth = deque()
        while queue:
            state, path = queue.popleft()
            for move, permutation in enumerate(moves):
                child = state[permutation]
                child_path = path + (move,)
                if np.array_equal(child, goal):
                    return child_path
                key = child.tobytes()
                if key not in seen:
                    seen.add(key)
                    next_depth.append((child, child_path))
        queue = next_depth
    return None


def load_competition_task(test_csv, puzzle: Puzzle, *, initial_state_id: int,
                          solution_depth: int) -> CompetitionTask:
    """Read one released Cube555 test row and recover its shallow path if any."""
    if type(initial_state_id) is not int or initial_state_id < 0:
        raise ValueError("initial_state_id must be a nonnegative integer")
    if type(solution_depth) is not int or solution_depth < 0:
        raise ValueError("solution_depth must be a nonnegative integer")
    matches = []
    with Path(test_csv).open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"initial_state_id", "initial_state"}.issubset(reader.fieldnames or ()):
            raise ValueError("test.csv must contain initial_state_id and initial_state")
        for row in reader:
            try:
                row_id = int(row["initial_state_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError("test.csv contains a malformed initial_state_id") from exc
            if row_id == initial_state_id:
                matches.append(row)
    if len(matches) != 1:
        raise ValueError(
            f"expected one competition row {initial_state_id}, found {len(matches)}"
        )
    try:
        values = [int(value) for value in matches[0]["initial_state"].split(",")]
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("competition initial_state is not a comma-separated integer row") from exc
    if (len(values) != puzzle.solved.size
            or any(value < 0 or value > 255 for value in values)):
        raise ValueError("competition initial_state has the wrong byte-state geometry")
    initial = np.asarray(values, dtype=np.uint8)
    if (np.any(initial >= puzzle.solved.size)
            or not np.array_equal(np.sort(initial), np.sort(puzzle.solved))):
        raise ValueError("competition initial_state is not a picture-state permutation")
    known_solution = find_solution_within_depth(
        puzzle, initial, max_depth=solution_depth
    )
    return CompetitionTask(initial_state_id, initial, known_solution)


def make_scrambled_task(puzzle: Puzzle, *, scramble_depth: int, seed: int):
    """Build a deterministic legal scramble and its known reverse path.

    This supplies a deeper, non-competition input for warmed throughput runs;
    it does not claim that the generated witness is a shortest solution.
    """
    if not isinstance(puzzle, Puzzle):
        raise TypeError("puzzle must be a validated layernorm_quality.Puzzle")
    if type(scramble_depth) is not int or scramble_depth < 1:
        raise ValueError("scramble_depth must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    inverse = np.asarray(puzzle.inverse)
    if (inverse.shape != (len(puzzle.move_names),)
            or not np.issubdtype(inverse.dtype, np.integer)
            or np.any(inverse < 0) or np.any(inverse >= len(puzzle.move_names))):
        raise ValueError("puzzle inverse table does not match its move table")

    rng = np.random.default_rng(seed)
    scramble = []
    for _ in range(scramble_depth):
        choices = np.arange(len(puzzle.move_names), dtype=np.int32)
        if scramble:
            choices = choices[choices != int(inverse[scramble[-1]])]
        if not len(choices):
            choices = np.arange(len(puzzle.move_names), dtype=np.int32)
        scramble.append(int(rng.choice(choices)))

    state = np.asarray(puzzle.solved, dtype=np.uint8).copy()
    for move in scramble:
        state = state[puzzle.moves[move]]
    solution = tuple(int(inverse[move]) for move in reversed(scramble))
    replay = state.copy()
    for move in solution:
        replay = replay[puzzle.moves[move]]
    if not np.array_equal(replay, puzzle.solved):
        raise AssertionError("generated reverse path does not return to the solved state")
    return CompetitionTask(-1, state, solution), tuple(scramble)


def audit_published_frontier_history(published, *, initial_state, puzzle: Puzzle):
    """Replay every live published row through its complete host history.

    The first generated layer is also compared as a byte-state set against all
    legal one-move CPU successors. The route preserves its S3 owner even when
    final balancing publishes the row on a different rank. The returned NPZ
    payload is rank-major and retains enough state and parent/move bytes to
    reproduce this audit.
    """
    from tpu_beam_search.beam_history import HistoryEntry, reconstruct_history
    from tpu_beam_search.beam_solution import replay_move_sequence

    initial = np.asarray(initial_state)
    if (not isinstance(puzzle, Puzzle) or initial.dtype != np.uint8
            or initial.shape != puzzle.solved.shape or initial.ndim != 1):
        raise ValueError("initial state and puzzle must have equal-width uint8 states")
    depth = getattr(published, "depth", None)
    counts = tuple(getattr(published, "counts", ()))
    frontiers = tuple(getattr(published, "frontiers", ()))
    history = getattr(published, "history", None)
    ranks = len(counts)
    if (type(depth) is not int or depth < 1 or ranks < 1
            or len(frontiers) != ranks
            or getattr(history, "_layers", None) is None
            or len(history._layers) != ranks
            or any(type(count) is not int or count < 0 for count in counts)
            or any(len(layers) != depth for layers in history._layers)):
        raise ValueError("published frontier and history geometry disagree")

    rank_rows = []
    rank_parents = []
    rank_routes = []
    history_replay_count = 0
    previous_counts = (
        (1,) + (0,) * (ranks - 1)
        if depth == 1
        else tuple(len(history._layers[rank][depth - 2][0])
                   for rank in range(ranks))
    )
    if len(previous_counts) != ranks:
        raise ValueError("history does not contain every previous rank")

    for rank, (frontier, count) in enumerate(zip(frontiers, counts, strict=True)):
        shape = getattr(frontier, "shape", None)
        dtype = getattr(frontier, "dtype", None)
        if (shape is None or len(shape) != 2 or dtype != np.uint8
                or shape[1] < initial.size or count > shape[0]):
            raise ValueError("published rank frontier has invalid uint8 geometry")
        rows = np.asarray(frontier[:count, :initial.size]).copy()
        if len(history._layers[rank]) != depth:
            raise ValueError("published rank history depth is inconsistent")
        parents, routes = history._layers[rank][depth - 1]
        if len(parents) != count or len(routes) != count:
            raise ValueError("history rows do not cover every published frontier row")

        for index, (parent_raw, route_raw, row) in enumerate(
                zip(parents, routes, rows, strict=True)):
            parent = int(parent_raw)
            route = int(route_raw)
            source = (route >> 16) & 0xff
            destination = (route >> 8) & 0xff
            move = route & 0xff
            if (route >> 24 or source >= ranks or destination >= ranks
                    or move >= len(puzzle.move_names)
                    or parent >= previous_counts[source]):
                raise ValueError(
                    f"invalid history parent/route at rank {rank}, row {index}")
            path = reconstruct_history(
                HistoryEntry(parent, route), depth=depth,
                world_size=ranks, move_count=len(puzzle.move_names),
                read_entry=history.read_entry)
            if len(path.moves) != depth:
                raise AssertionError(
                    f"history replay length mismatch at rank {rank}, row {index}")
            replay = replay_move_sequence(
                initial, puzzle.moves, path.moves, puzzle.solved)
            if np.asarray(replay.final_state, dtype=np.uint8).tobytes() != row.tobytes():
                raise AssertionError(
                    f"history replay mismatch at rank {rank}, row {index}")
            history_replay_count += 1
        rank_rows.append(rows)
        rank_parents.append(np.asarray(parents, dtype="<u8"))
        rank_routes.append(np.asarray(routes, dtype="<u4"))

    frontier_states = (
        np.concatenate(rank_rows, axis=0)
        if sum(counts) else np.zeros((0, initial.size), dtype=np.uint8)
    )
    state_bytes = [row.tobytes() for row in frontier_states]
    unique_states = set(state_bytes)
    if len(unique_states) != len(state_bytes):
        raise AssertionError("published frontier contains duplicate byte states")

    first_depth_cpu_set_exact = None
    if depth == 1:
        expected = {
            np.asarray(initial[move], dtype=np.uint8).tobytes()
            for move in puzzle.moves
        }
        first_depth_cpu_set_exact = unique_states == expected
        if not first_depth_cpu_set_exact:
            raise AssertionError(
                "first depth CPU successor set does not match published frontier")

    frontier_counts = np.asarray(counts, dtype="<u4")
    history_parent_indices = (
        np.concatenate(rank_parents)
        if sum(counts) else np.zeros((0,), dtype="<u8")
    )
    history_route_packed = (
        np.concatenate(rank_routes)
        if sum(counts) else np.zeros((0,), dtype="<u4")
    )
    rank_ids = np.repeat(np.arange(ranks, dtype="<u4"), frontier_counts)
    artifact = {
        "depth": np.asarray([depth], dtype="<u4"),
        "frontier_counts": frontier_counts,
        "frontier_rank_ids": rank_ids,
        "frontier_states": frontier_states,
        "history_parent_indices": history_parent_indices,
        "history_route_packed": history_route_packed,
    }
    history_digest = hashlib.sha256(
        frontier_counts.tobytes() + history_parent_indices.tobytes()
        + history_route_packed.tobytes()).hexdigest()
    frontier_digest = hashlib.sha256(
        frontier_counts.tobytes() + rank_ids.tobytes()
        + frontier_states.tobytes()).hexdigest()
    summary = {
        "published_depth": depth,
        "rank_counts": list(counts),
        "total_frontier_count": len(state_bytes),
        "frontier_unique_state_count": len(unique_states),
        "frontier_history_sha256": frontier_digest,
        "history_entries_by_rank": list(counts),
        "history_records_sha256": history_digest,
        "history_replay_count": history_replay_count,
        "history_replay_exact": history_replay_count == len(state_bytes),
        "first_depth_cpu_set_exact": first_depth_cpu_set_exact,
    }
    return summary, artifact


def compact_published_history_sample(published, *, initial_state, puzzle: Puzzle, target=None):
    """Replay one deterministic published row without exporting a frontier.

    This is the bounded provenance check used by timed runs: one state row is
    read from its destination rank, and the already-published host history is
    followed through source rank, S3 owner, parent index, and move.
    """
    from tpu_beam_search.beam_history import reconstruct_history
    from tpu_beam_search.beam_solution import replay_move_sequence

    initial = np.asarray(initial_state)
    depth = getattr(published, "depth", None)
    counts = tuple(getattr(published, "counts", ()))
    frontiers = tuple(getattr(published, "frontiers", ()))
    history = getattr(published, "history", None)
    ranks = len(counts)
    if (not isinstance(puzzle, Puzzle) or initial.dtype != np.uint8
            or initial.shape != puzzle.solved.shape or initial.ndim != 1
            or type(depth) is not int or depth < 0 or ranks < 1
            or len(frontiers) != ranks
            or getattr(history, "_layers", None) is None
            or len(history._layers) != ranks
            or any(type(count) is not int or count < 0 for count in counts)
            or any(len(layers) != depth for layers in history._layers)):
        raise ValueError("published frontier and history geometry disagree")
    if depth == 0 or not any(counts):
        return {"status": "no_generated_frontier", "published_depth": depth}

    if target is None:
        rank = next(index for index, count in enumerate(counts) if count)
        target_index = counts[rank] // 2
    else:
        rank, target_index = target
        if (type(rank) is not int or type(target_index) is not int
                or not 0 <= rank < ranks or not 0 <= target_index < counts[rank]):
            raise ValueError("sample target must identify a live published row")
    frontier = frontiers[rank]
    if (getattr(frontier, "ndim", None) != 2
            or getattr(frontier, "dtype", None) != np.uint8
            or frontier.shape[1] < initial.size
            or target_index >= frontier.shape[0]):
        raise ValueError("sampled published frontier row has invalid geometry")
    # Slice before device_get so profile mode transfers one row, not a frontier.
    state = np.asarray(frontier[target_index, :initial.size], dtype=np.uint8).copy()
    chain_reversed = []
    cursor_rank, cursor_index = rank, target_index
    for layer in range(depth - 1, -1, -1):
        entry = history.read_entry(cursor_rank, layer, cursor_index)
        route = entry.route_packed
        source = route >> 16
        owner = (route >> 8) & 0xff
        move = route & 0xff
        if route >> 24 or source >= ranks or owner >= ranks or move >= len(puzzle.moves):
            raise ValueError("sampled history contains an invalid packed route")
        chain_reversed.append({
            "layer": layer + 1,
            "target_rank": cursor_rank,
            "target_index": cursor_index,
            "source_rank": source,
            "s3_owner": owner,
            "parent_index": entry.parent_idx,
            "move_id": move,
        })
        cursor_rank, cursor_index = source, entry.parent_idx
    path = reconstruct_history(
        history.read_entry(rank, depth - 1, target_index),
        depth=depth, world_size=ranks, move_count=len(puzzle.moves),
        read_entry=history.read_entry)
    if len(path.moves) != depth:
        raise AssertionError("sampled history path length differs from published depth")
    replay = replay_move_sequence(initial, np.asarray(puzzle.moves, np.int32),
                                  path.moves, puzzle.solved)
    replay_state = np.asarray(replay.final_state, dtype=np.uint8)
    state_exact = replay_state.tobytes() == state.tobytes()
    if not state_exact:
        raise AssertionError("sampled history path does not reproduce frontier bytes")
    return {
        "status": "exact",
        "published_depth": depth,
        "rank": rank,
        "index": target_index,
        "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
        "moves": list(path.moves),
        "move_names": [puzzle.move_names[move] for move in path.moves],
        "route_chain": list(reversed(chain_reversed)),
        "replay_matches_frontier_state": state_exact,
        "replay_reaches_goal": replay.reached_goal,
    }


def numpy_score_keys(scores, *, score_scale: int = 1024,
                     score_max_q: float = 300.0) -> np.ndarray:
    """Mirror donor CUDA's float32 clamp and round-to-nearest-even score keys."""
    values = np.asarray(scores)
    if values.ndim != 2 or not np.issubdtype(values.dtype, np.floating):
        raise ValueError("scores must be a floating [parents,moves] matrix")
    if type(score_scale) is not int or score_scale <= 0:
        raise ValueError("score_scale must be a positive integer")
    if (not isinstance(score_max_q, (int, float))
            or not math.isfinite(float(score_max_q)) or score_max_q < 0):
        raise ValueError("score_max_q must be finite and nonnegative")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite")
    limit = np.float32(score_max_q)
    scale = np.float32(score_scale)
    if float(limit) * float(scale) > np.iinfo(np.uint32).max:
        raise ValueError("maximum score key exceeds uint32")
    clipped = np.clip(values.astype(np.float32), np.float32(0), limit)
    return np.rint(clipped * scale).astype(np.uint32)


def compare_score_rankings(reference_keys, candidate_keys, *, top_k: int) -> dict:
    """Compare numeric score keys with stable flat-ID ordering for diagnostics."""
    reference = np.asarray(reference_keys)
    candidate = np.asarray(candidate_keys)
    if (reference.ndim != 2 or not reference.size or reference.shape != candidate.shape
            or reference.dtype != np.uint32 or candidate.dtype != np.uint32):
        raise ValueError("score-key arrays must be nonempty same-shape uint32 matrices")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    ref_flat, cand_flat = reference.reshape(-1), candidate.reshape(-1)
    ref_order = np.argsort(ref_flat, kind="stable")
    cand_order = np.argsort(cand_flat, kind="stable")
    keep = min(top_k, ref_flat.size)
    overlap = np.intersect1d(ref_order[:keep], cand_order[:keep]).size
    same_positions = int(np.count_nonzero(ref_order[:keep] == cand_order[:keep]))
    delta = np.abs(ref_flat.astype(np.int64) - cand_flat.astype(np.int64))
    p50, p95, p99 = np.percentile(delta, [50, 95, 99]).tolist()
    matching_best_moves = int(np.count_nonzero(
        reference.argmin(axis=1) == candidate.argmin(axis=1)))

    def cutoff(flat, order):
        kth_id = int(order[keep - 1])
        kth_key = int(flat[kth_id])
        boundary = {
            "kth": {"score_key": kth_key, "candidate_ordinal": kth_id},
            "k_plus_one": None,
            "score_key_gap": None,
        }
        if keep < flat.size:
            next_id = int(order[keep])
            next_key = int(flat[next_id])
            boundary["k_plus_one"] = {"score_key": next_key, "candidate_ordinal": next_id}
            boundary["score_key_gap"] = next_key - kth_key
        return boundary

    return {
        "parent_count": int(reference.shape[0]),
        "candidate_count": int(ref_flat.size),
        "top_k_requested": top_k,
        "top_k_compared": int(keep),
        "top_k_overlap_count": int(overlap),
        "top_k_overlap_fraction": float(overlap / keep),
        "top_k_order_agreement_count": same_positions,
        "top_k_order_agreement_fraction": float(same_positions / keep),
        "reference_cutoff": cutoff(ref_flat, ref_order),
        "candidate_cutoff": cutoff(cand_flat, cand_order),
        "score_key_mismatches": int(np.count_nonzero(delta)),
        "max_abs_score_key_delta": int(delta.max()),
        "mean_abs_score_key_delta": float(delta.mean()),
        "abs_score_key_delta_percentiles": {"p50": p50, "p95": p95, "p99": p99},
        "best_move_agreement_count": matching_best_moves,
        "best_move_agreement_fraction": matching_best_moves / reference.shape[0],
        "reference_keys_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
        "candidate_keys_sha256": hashlib.sha256(candidate.tobytes()).hexdigest(),
        "tie_break": "(score_key, parent_ordinal * move_count + move_ordinal)",
        "best_move_tie_break": "smallest move ordinal",
    }


def make_zobrist_table(*, state_width: int = 150, class_count: int | None = None,
                       active_positions: int | None = None, seed: int) -> np.ndarray:
    """Create a pinned Hash128 table for one byte-valued picture puzzle.

    Four independent uint32 planes match the TPU S2 hash ABI. The table is
    generated once on the host, transferred as replicated immutable input,
    and its seed and byte hash are included in the physical run report.
    """
    if type(state_width) is not int or not 1 <= state_width <= 256:
        raise ValueError("state_width must be in [1,256]")
    if class_count is None:
        class_count = state_width
    if type(class_count) is not int or not 1 <= class_count <= 256:
        raise ValueError("class_count must be in [1,256]")
    if active_positions is None:
        active_positions = state_width
    if (type(active_positions) is not int
            or not 1 <= active_positions <= state_width):
        raise ValueError("active_positions must be in [1,state_width]")
    if type(seed) is not int or not 0 <= seed <= 0xffffffffffffffff:
        raise ValueError("seed must be a uint64-range integer")
    table = np.random.default_rng(seed).integers(
        0, 1 << 32, size=(4, state_width, class_count), dtype=np.uint32)
    table[:, active_positions:, :] = np.uint32(0)
    return table.reshape((4, state_width * class_count))


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _device_memory_stats(devices):
    """Return available per-device memory counters without assuming keys."""
    rows = []
    for device in devices:
        try:
            raw = device.memory_stats()
            stats = None if raw is None else {
                str(name): int(value) if isinstance(value, (int, np.integer))
                else str(value)
                for name, value in raw.items()
            }
            rows.append({"device_id": int(device.id), "stats": stats})
        except Exception as error:
            rows.append({"device_id": int(device.id), "error": repr(error)})
    return rows


def _versions(names):
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def _load_module_from_path(name, path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load pinned module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _rank_local_frontiers(frontier, mesh):
    """Extract one owner-device frontier slice without a host byte copy."""
    shards = {(shard.device.process_index, shard.device.id): shard.data[0]
              for shard in frontier.addressable_shards}
    devices = tuple(np.asarray(mesh.devices, dtype=object).reshape(-1))
    keys = tuple((device.process_index, device.id) for device in devices)
    if len(devices) != mesh.size or set(shards) != set(keys):
        raise AssertionError("initial frontier must be one-to-one sharded by rank")
    return tuple(shards[key] for key in keys)


def _save_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "beam_cube555_model_search_physical_gate.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8")
    temporary.replace(target)
    return target


def _prepare_cube555_scorer(checkpoint, artgor_source, mesh, replicated, report, *,
                            state_storage_len=150, scorer_precision="bf16"):
    import jax

    from tpu_beam_search.artgor_exact_inference import (
        ArtgorExactConfig,
        prepare_artgor_exact_inference,
    )

    jax_model = _load_module_from_path(
        "tpu_gate_pinned_artgor_jax_model", artgor_source / "jax_model.py")
    started = time.perf_counter()
    params = jax_model.load_params_from_pt(checkpoint)
    report["checkpoint_conversion_seconds"] = time.perf_counter() - started
    model_started = time.perf_counter()
    config = ArtgorExactConfig(prefix_bm=256, precision=scorer_precision)
    engine, prepared, architecture = prepare_artgor_exact_inference(
        params, mesh=mesh, config=config, state_storage_len=state_storage_len)
    prepared = jax.tree.map(lambda value: jax.device_put(value, replicated), prepared)
    report["weight_prepare_and_compile_seconds"] = time.perf_counter() - model_started
    report["model_contract"] = {
        "state_len": architecture.STATE_LEN,
        "state_storage_len": architecture.STATE_STORAGE_LEN,
        "classes": architecture.NUM_CLASSES,
        "embedding_dim": architecture.EMBED_DIM,
        "hidden1": architecture.HIDDEN1,
        "hidden2": architecture.HIDDEN2,
        "residual_blocks": architecture.RESIDUAL_COUNT,
        "move_count": architecture.MOVE_COUNT,
        "checkpoint_encoding": params.get("encoding"),
        "checkpoint_state_size": params.get("state_size"),
        "inference_engine": "exact_split",
        "precision_policy": config.precision,
        "inference_tiles": {
            "prefix_bm": config.prefix_bm,
            "head_bm": config.head_bm,
            "head_bk": config.head_bk,
            "head_bn": config.head_bn,
        },
        "useful_dense_scorer_flops_per_parent": resmlpq_dense_flops_per_parent(prepared),
        "useful_dense_scorer_flops_scope": (
            "Two FLOPs per multiply-add in the logical input, residual, and Q head "
            "matrices for each live parent."),
    }
    return engine, prepared


def make_resident_score_key_call(mesh, *, score_scale, score_max_q, score_bins,
                                 interpret=False):
    """Keep the production quantizer and its error summary local to each rank."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from tpu_beam_search.beam_score import pallas_score_keys

    def local(scores):
        parent_count = jnp.asarray([scores.shape[0]], dtype=jnp.uint32)
        keys, status = pallas_score_keys(
            scores, parent_count, score_scale=score_scale, score_max_q=score_max_q,
            score_bins=score_bins, interpret=interpret)
        return keys[0, :scores.size].reshape(scores.shape), status[None, :, 0]

    return jax.jit(jax.shard_map(
        local, mesh=mesh, in_specs=P("core", None),
        out_specs=(P("core", None), P("core", None)), check_vma=False))


def measure_resident_scorer(engine, states, weights, *, flops_per_parent,
                            nominal_dense_peak_tflops, warmups=5, samples=12,
                            score_key_call=None, score_key_dump=None,
                            native_reference_keys=None, diagnostic_top_k=4096):
    """Time complete raw Q and, when requested, complete resident key output."""
    import jax

    needs_host_keys = score_key_dump is not None or native_reference_keys is not None
    if needs_host_keys and score_key_call is None:
        raise ValueError("scorer key export and comparison require the production quantizer")
    jax.block_until_ready((states, weights))
    useful_flops = int(states.shape[0]) * flops_per_parent

    def time_completed_call(call):
        started = time.perf_counter()
        output = jax.block_until_ready(call())
        first_call_seconds = time.perf_counter() - started
        for _ in range(warmups):
            jax.block_until_ready(call())

        seconds = []
        for _ in range(samples):
            started = time.perf_counter()
            output = jax.block_until_ready(call())
            seconds.append(time.perf_counter() - started)

        median_seconds = float(np.median(seconds))
        tflops = useful_flops / median_seconds / 1e12
        return output, {
            "first_call_synchronized_seconds": first_call_seconds,
            "warmup_count": warmups,
            "synchronized_sample_seconds": seconds,
            "median_synchronized_seconds": median_seconds,
            "useful_dense_flops_per_call": useful_flops,
            "useful_dense_tflops": tflops,
            "nominal_dense_peak_tflops": nominal_dense_peak_tflops,
            "fraction_of_nominal_dense_peak": (
                tflops / nominal_dense_peak_tflops if nominal_dense_peak_tflops else None),
        }

    def score():
        return engine(states, weights)

    scores, report = time_completed_call(score)
    report.update({
        "scope": "Synchronized host wall time through device-resident raw Q.",
        "output_shape": list(scores.shape),
        "output_dtype": str(scores.dtype),
    })
    if score_key_call is not None:
        (keys, status), keyed = time_completed_call(lambda: score_key_call(score()))
        rank_status = np.asarray(status)
        if np.any(rank_status != np.asarray([0, 0xffffffff], dtype=np.uint32)):
            raise ValueError(f"isolated score keys have invalid live scores: {rank_status.tolist()}")
        report["with_score_keys"] = {
            **keyed,
            "timing_endpoint": _TPU_RESIDENT_KEYS_ENDPOINT,
            "scope": ("Synchronized host wall time through device-resident uint32 keys "
                      "and rank-local production quantizer status."),
            "first_call_scorer_prewarmed": True,
            "output_shape": list(keys.shape),
            "output_dtype": str(keys.dtype),
            "rank_status_count_first_index": rank_status.tolist(),
        }
        if needs_host_keys:
            if keys.shape != scores.shape or keys.dtype != np.dtype(np.uint32):
                raise ValueError("scorer diagnostics require uint32 keys in parent and move order")
            # Copy the last verified output to the host after all timed samples.
            host_keys = np.asarray(keys, dtype="<u4", order="C")
        if score_key_dump is not None:
            path = Path(score_key_dump)
            path.parent.mkdir(parents=True, exist_ok=True)
            host_keys.tofile(path)
            report["with_score_keys"]["key_dump"] = {
                "file": str(path),
                "encoding": "row-major little-endian uint32 in parent and move order",
                "shape": list(host_keys.shape),
                "sha256": hashlib.sha256(host_keys).hexdigest(),
            }
        if native_reference_keys is not None:
            report["with_score_keys"]["native_cuda_comparison"] = compare_score_rankings(
                native_reference_keys, host_keys, top_k=diagnostic_top_k)
    return report


def _read_padded_cube555_frontier(path, parents, *, require_live_parents=False):
    packed = np.fromfile(path, dtype=np.uint8)
    if packed.size != parents * 160:
        raise ValueError("Cube555 frontier must contain one 160-byte row per parent")
    packed = packed.reshape(parents, 160)
    if np.any(packed[:, 150:]):
        raise ValueError("Cube555 frontier padding must be zero")
    if require_live_parents and not np.all(packed[:, :150].any(axis=1)):
        raise ValueError("paired Cube555 frontier contains an all-zero parent")
    return packed


def load_native_scorer_frontier(path, parents):
    """Return logical states and the digest of the same padded input read."""
    packed = _read_padded_cube555_frontier(path, parents)
    return np.ascontiguousarray(packed[:, :150]), hashlib.sha256(packed).hexdigest()


def load_native_scorer_keys(path, *, padded_corpus_sha256, checkpoint_sha256, parents,
                            move_names, prepared_probe_receipt=None):
    """Bind a native row-major uint32 key matrix to the scorer's padded corpus."""
    path = Path(path)
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    shape = (parents, len(move_names))
    if (metadata.get("shape") != list(shape) or metadata.get("dtype") != "<u4"
            or metadata.get("layout") != "parent-major, manifest move order"):
        raise ValueError("native CUDA keys must use the expected shape and little-endian parent-major ABI")
    if metadata.get("corpus_sha256") != padded_corpus_sha256:
        raise ValueError("native CUDA keys use a different padded calibration corpus")
    numeric_error = metadata.get("numeric_error")
    if type(numeric_error) is not int or numeric_error != 0:
        raise ValueError("native CUDA key dump must pass the numeric guard")

    manifest_sha256 = metadata.get("probe_manifest_sha256")
    native_checkpoint_sha256 = metadata.get("checkpoint_sha256")
    if native_checkpoint_sha256 is not None and native_checkpoint_sha256 != checkpoint_sha256:
        raise ValueError("native CUDA keys use a different checkpoint")
    native_move_names = metadata.get("move_names")
    if native_move_names is not None and native_move_names != list(move_names):
        raise ValueError("native CUDA keys use a different move order")
    if prepared_probe_receipt is not None:
        receipt = json.loads(Path(prepared_probe_receipt).read_text(encoding="utf-8"))
        if (not manifest_sha256 or receipt.get("probe_manifest_sha256") != manifest_sha256
                or receipt.get("corpus_sha256") != padded_corpus_sha256):
            raise ValueError("prepared probe receipt does not identify the native CUDA corpus and manifest")
        if receipt.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError("prepared probe receipt names a different checkpoint")
        if receipt.get("action_names") != list(move_names):
            raise ValueError("prepared probe receipt names a different move order")
        native_checkpoint_sha256 = receipt["checkpoint_sha256"]
        native_move_names = receipt["action_names"]

    payload = path.read_bytes()
    expected_bytes = shape[0] * shape[1] * np.dtype("<u4").itemsize
    if len(payload) != expected_bytes or metadata.get("key_bytes") != expected_bytes:
        raise ValueError("native CUDA key payload has an unexpected byte length")
    if hashlib.sha256(payload).hexdigest() != metadata.get("keys_sha256"):
        raise ValueError("native CUDA key payload does not match its metadata digest")
    return np.frombuffer(payload, dtype="<u4").reshape(shape), {
        "key_file": str(path),
        "metadata_file": str(metadata_path),
        "backend": metadata.get("backend"),
        "numeric_error": numeric_error,
        "padded_corpus_sha256": padded_corpus_sha256,
        "probe_manifest_sha256": manifest_sha256,
        "prepared_probe_receipt": (
            str(prepared_probe_receipt) if prepared_probe_receipt is not None else None),
        "verified_checkpoint_sha256": native_checkpoint_sha256,
        "verified_move_names": native_move_names,
        "puzzle_info_sha256": metadata.get("puzzle_info_sha256"),
        "model_manifest_sha256": metadata.get("model_manifest_sha256"),
        "shape": list(shape),
        "device": metadata.get("device"),
        "precision": metadata.get("precision"),
        "timing": metadata.get("timing"),
    }


def compare_native_scorer_timings(tpu_report, reference, *, cuda_driver_max_sm_clock_mhz=None):
    """Compare useful dense FLOPs at the two synchronized resident-key endpoints."""
    tpu = tpu_report["isolated_tpu_scorer"]
    keyed = tpu["with_score_keys"]
    cuda_timing = reference.get("timing") or {}
    cuda_precision = reference.get("precision") or {}
    cuda_body = cuda_precision.get("feature_body")
    cuda_bf16 = (
        cuda_body == "bf16"
        and cuda_precision.get("body_cublas_allows_reduced_bf16_accumulation") is False
        and cuda_precision.get("head_cublas_allows_tf32") is False
        and cuda_precision.get("head_output_dtype_before_key") == "bfloat16"
    )
    shape = keyed["output_shape"]
    flops = keyed["useful_dense_flops_per_call"]
    parents = tpu_report["input"]["live_parents"]
    expected_flops = parents * _CUBE555_NATIVE_DENSE_FLOPS_PER_PARENT
    conditions = {
        "libtorch_backend": reference.get("backend") == "libtorch",
        "checkpoint": (reference.get("verified_checkpoint_sha256") is not None
                       and reference["verified_checkpoint_sha256"] == tpu_report["checkpoint_sha256"]),
        "padded_corpus": (reference.get("padded_corpus_sha256") is not None
                          and reference["padded_corpus_sha256"] == tpu_report["input"]["padded_file_sha256"]),
        "puzzle_and_action_order": (
            reference.get("puzzle_info_sha256") is not None
            and reference["puzzle_info_sha256"] == tpu_report["puzzle_info_sha256"]
            and reference.get("verified_move_names") == tpu_report["move_names"]),
        "resident_key_endpoints": (cuda_timing.get("endpoint") == _CUDA_RESIDENT_KEYS_ENDPOINT
                                   and keyed.get("timing_endpoint") == _TPU_RESIDENT_KEYS_ENDPOINT),
        "precision": ((cuda_body == "fp16" or cuda_bf16)
                      and cuda_precision.get("head_operand_dtype") == "float32"
                      and tpu["dense_operand_dtype"] == "bfloat16"),
        "useful_dense_workload": (
            reference.get("model_manifest_sha256") is not None
            and reference.get("shape") == shape
            and shape == [parents, 30] and len(tpu_report["move_names"]) == 30
            and tpu_report["model_contract"]["useful_dense_scorer_flops_per_parent"]
            == _CUBE555_NATIVE_DENSE_FLOPS_PER_PARENT
            and keyed["output_dtype"] == "uint32" and flops == expected_flops > 0),
    }
    medians = {}
    for side, timing in (("cuda", cuda_timing), ("tpu", keyed)):
        samples = timing.get("synchronized_sample_seconds")
        warmups = timing.get("warmup_count")
        valid = (type(warmups) is int and warmups > 0 and isinstance(samples, list)
                 and len(samples) >= 3 and all(
                     type(sample) in (int, float) and math.isfinite(sample) and sample > 0
                     for sample in samples))
        conditions[f"{side}_synchronized_samples"] = valid
        if valid:
            medians[side] = float(np.median(samples))
    failed = [name for name, valid in conditions.items() if not valid]
    if failed:
        return {"status": "incomparable", "failed_conditions": failed}

    cuda_device = reference.get("device") or {}
    sm_count = cuda_device.get("sm_count")
    cuda_runtime_clock_khz = cuda_device.get("max_sm_clock_khz")
    cuda_peak = None
    cuda_peak_basis = None
    cuda_peak_source = None
    if cuda_device.get("boards") is not None:
        from benchmarks.cube555_native_s1_windows.cube555_dense_peak import visible_board_peaks

        ranks = cuda_device.get("chip_count")
        if type(ranks) is not int or ranks < 2:
            return {"status": "incomparable", "failed_conditions": ["cuda_dense_peak"]}
        try:
            boards = visible_board_peaks(cuda_device["boards"], cuda_body, ranks)
        except (KeyError, TypeError, ValueError):
            return {"status": "incomparable", "failed_conditions": ["cuda_dense_peak"]}
        cuda_peak = sum(board["dense_peak_tflops"] for board in boards)
        cuda_peak_basis = f"Published nominal dense {cuda_body.upper()} peak summed over {ranks} full boards"
        cuda_peak_source = ", ".join(dict.fromkeys(board["dense_peak_source"] for board in boards))
    elif (cuda_driver_max_sm_clock_mhz is not None and cuda_device.get("chip_count") == 1
            and cuda_device.get("compute_capability") == [8, 6]
            and type(sm_count) is int and sm_count > 0
            and type(cuda_runtime_clock_khz) is int and cuda_runtime_clock_khz > 0
            and cuda_driver_max_sm_clock_mhz * 1000 >= cuda_runtime_clock_khz):
        # GA10x has the same dense FP16 and BF16 Tensor Core rate with FP32
        # accumulation. The native FP16 body may allow reduced accumulation.
        cuda_peak = 512 * sm_count * cuda_driver_max_sm_clock_mhz / 1e6
        cuda_peak_basis = f"SM86 dense {cuda_body.upper()} with FP32 accumulation at nvidia-smi clocks.max.sm"
        cuda_peak_source = "https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=47"
    tpu_peak = keyed["nominal_dense_peak_tflops"]
    cuda_tflops, tpu_tflops = (flops / medians[side] / 1e12 for side in ("cuda", "tpu"))
    cuda_share = cuda_tflops / cuda_peak if cuda_peak else None
    tpu_share = tpu_tflops / tpu_peak if tpu_peak else None
    return {
        "status": "comparable",
        "scope": "Warm host-synchronized call through resident score keys and numeric status.",
        "useful_dense_flops_per_call": flops,
        "cuda": {
            "backend": reference["backend"], "device": cuda_device, "precision": cuda_precision,
            "timing_aggregation": cuda_timing.get("aggregation"),
            "median_synchronized_seconds": medians["cuda"], "useful_dense_tflops": cuda_tflops,
            "dense_reference_peak_tflops": cuda_peak, "fraction_of_dense_reference_peak": cuda_share,
            "driver_reported_max_sm_clock_mhz": cuda_driver_max_sm_clock_mhz,
            "sampled_sm_clock_mhz": None,
            "dense_reference_peak_basis": cuda_peak_basis,
            "dense_reference_peak_source": cuda_peak_source,
        },
        "tpu": {
            "chip_count": len(tpu_report.get("devices") or ()) or None,
            "dense_operand_dtype": tpu["dense_operand_dtype"],
            "median_synchronized_seconds": medians["tpu"], "useful_dense_tflops": tpu_tflops,
            "dense_reference_peak_tflops": tpu_peak, "fraction_of_dense_reference_peak": tpu_share,
            "dense_reference_peak_basis": tpu["nominal_dense_peak_source"],
        },
        "tpu_over_cuda_useful_dense_throughput": tpu_tflops / cuda_tflops,
        "tpu_over_cuda_fraction_of_dense_reference_peak": (
            tpu_share / cuda_share if cuda_share and tpu_share is not None else None),
    }


def _new_executable_memory(device, previously_loaded):
    """Read compiler estimates from programs the ordinary JIT actually loaded."""
    try:
        executables = device.client.live_executables()
    except Exception as error:
        return {"status": "unavailable", "reason": repr(error)}

    fields = ("argument_size_in_bytes", "output_size_in_bytes",
              "alias_size_in_bytes", "temp_size_in_bytes")
    seen = set(previously_loaded)
    estimated = []
    unavailable = 0
    for executable in executables:
        try:
            fingerprint = executable.fingerprint
        except Exception:
            fingerprint = None
        if not fingerprint:
            unavailable += 1
            continue
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        try:
            stats = executable.get_compiled_memory_stats()
            sizes = {name: int(getattr(stats, name)) for name in fields}
        except Exception:
            unavailable += 1
            continue
        arguments, outputs, alias, temporary = sizes.values()
        sizes["estimated_program_bytes"] = arguments + outputs - alias + temporary
        estimated.append((sizes, executable))

    estimated.sort(key=lambda item: item[0]["estimated_program_bytes"], reverse=True)
    programs = []
    for sizes, executable in estimated[:8]:
        try:
            names = [module.name for module in executable.hlo_modules()]
        except Exception:
            names = []
        programs.append({"hlo_modules": names, **sizes})
    return {
        "status": "available" if programs else "unavailable",
        "scope": ("Compiler estimates for distinct executable fingerprints first observed "
                  "during the paired depth calls. Includes only programs still loaded "
                  "after measurement."),
        "program_count": len(estimated),
        "unavailable_program_count": unavailable,
        "largest_programs": programs,
    }


def measure_full_frontier_depth(session, current, round_state, *, repetitions,
                                memory_analysis_device=None):
    """Repeat the ordinary synchronized depth from the same published roots."""
    import jax

    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("paired repetitions must be a positive integer")
    samples = []
    history_wait_samples = []
    compilations = []
    compilation_samples = []
    memory_report = None
    if memory_analysis_device is not None:
        try:
            previously_loaded = {executable.fingerprint for executable in
                                 memory_analysis_device.client.live_executables()}
        except Exception as error:
            memory_report = {"status": "unavailable", "reason": repr(error)}

    def record_compile(event, duration, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            compilations.append(duration)

    jax.monitoring.register_event_duration_secs_listener(record_compile)
    try:
        for sample_index in range(repetitions + 2):
            compilations.clear()
            started = time.perf_counter()
            result = session.run_depth(current, round_state)
            published = result.published
            jax.block_until_ready((published.frontiers, result.round_state))
            if (result.status != "published" or published.depth != current.depth + 1
                    or published.counts != current.counts):
                raise RuntimeError(
                    f"paired depth did not publish the full frontier: "
                    f"status={result.status}, counts={published.counts}")
            history_started = time.perf_counter()
            published.history.wait_for_transfers()
            ended = time.perf_counter()
            samples.append(ended - started)
            history_wait_samples.append(ended - history_started)
            compilation_samples.append(list(compilations))
            del result
            if sample_index < repetitions + 1:
                del published
    finally:
        jax.monitoring.unregister_event_duration_listener(record_compile)
    report = {
        "first_synchronized_call_including_compile_seconds": samples[0],
        "warmup_synchronized_seconds": samples[1],
        "warm_synchronized_seconds": samples[2:],
        "warm_median_seconds": float(np.median(samples[2:])),
        "warm_history_wait_seconds": history_wait_samples[2:],
        "warm_history_wait_median_seconds": float(np.median(history_wait_samples[2:])),
        "history_wait_scope": "remaining async transfer and any eager host decoding after publication",
        "backend_compile_events_seconds_by_call": compilation_samples,
        "warm_calls_without_backend_compile_events": not any(compilation_samples[2:]),
        "input_frontier_counts": list(current.counts),
        "published_frontier_counts": list(published.counts),
    }
    if memory_analysis_device is not None:
        report["compiled_memory"] = (
            memory_report if memory_report is not None else
            _new_executable_memory(memory_analysis_device, previously_loaded))
    return report, published


def audit_paired_frontier_links(published, input_rows, generators):
    """Replay the first and last published history link of each rank."""
    checked = 0
    for rank, count in enumerate(published.counts):
        for index in dict.fromkeys((0, count - 1)):
            entry = published.history.read_entry(rank, published.depth - 1, index)
            source = entry.route_packed >> 16
            move = entry.route_packed & 0xff
            expected = input_rows[source, entry.parent_idx, generators[move]]
            np.testing.assert_array_equal(np.asarray(published.frontiers[rank][index]), expected)
            checked += 1
    return checked


def audit_paired_final_movement(published, *, birth_placement):
    """Measure logical child moves from the committed host backpointers."""
    ranks = len(published.counts)
    birth_to_target = np.zeros((ranks, ranks), dtype=np.int64)
    for target in range(ranks):
        _, routes = published.history._layers[target][published.depth - 1]
        sources = np.frombuffer(routes, dtype=np.uint32) >> 16
        birth_to_target[:, target] = np.bincount(sources, minlength=ranks)

    return summarize_paired_final_movement(birth_to_target, birth_placement=birth_placement)


def summarize_paired_final_movement(birth_to_target, *, birth_placement):
    """Summarize committed backpointers with birth rows and destination columns."""
    quotas = birth_to_target.sum(axis=0)
    births = birth_to_target.sum(axis=1)
    minimum = int(np.maximum(births - quotas, 0).sum())
    moved = int(birth_to_target.sum() - np.trace(birth_to_target))
    if birth_placement and moved != minimum:
        raise AssertionError(f"birth placement moved {moved} children for surplus {minimum}")
    return {"birth_to_target": birth_to_target.tolist(), "moved_children": moved,
            "minimum_required_moves": minimum}


def paired_history_sha256(published):
    """Compare the canonical parent64 and packed route in destination order."""
    shape = np.asarray((published.depth, *published.counts), dtype="<u8").tobytes()
    digest = hashlib.sha256(shape)
    for rank, count in enumerate(published.counts):
        parents, routes = published.history.read_many(
            rank, published.depth - 1, np.arange(count, dtype=np.intp))
        digest.update(np.ascontiguousarray(parents, dtype="<u8"))
        digest.update(np.ascontiguousarray(routes, dtype="<u4"))
    return digest.hexdigest()


def paired_publication_digests(published):
    """Compare complete ordered state and history bytes outside the timed calls."""
    shape = np.asarray((published.depth, *published.counts), dtype="<u8").tobytes()
    frontier_digest = hashlib.sha256(shape)
    for rank, count in enumerate(published.counts):
        frontier_digest.update(np.ascontiguousarray(published.frontiers[rank][:count]))
    return {"frontier_sha256": frontier_digest.hexdigest(),
            "history_sha256": paired_history_sha256(published)}


def compare_k1m_depth_reports(tpu, kaggle):
    """Evaluate the 2× target on same-input, host-ready depth receipts."""
    from benchmarks.beam_cube555_kaggle_depth import STEP_TIMING_ENDPOINT as kaggle_endpoint

    tpu_depth = tpu.get("paired_full_depth", {})
    task = tpu.get("task", {})
    artifacts = tpu.get("artifacts", {})
    ranks, per_rank = 4, 262144
    full_counts = [per_rank] * ranks
    k = ranks * per_rank
    tpu_warm = tpu_depth.get("warm_synchronized_seconds", [])
    movement = tpu_depth.get("logical_child_movement", {})
    moved = movement.get("moved_children")
    kaggle_samples = kaggle.get("samples", [])
    kaggle_warm = [sample.get("step_s") for sample in kaggle_samples]

    def four_v5e(kinds):
        return len(kinds) == ranks and all(kind in ("TPU v5e", "TPU v5 lite") for kind in kinds)

    def kaggle_host_ready(sample):
        durations = [sample.get(name) for name in ("device_s", "copy_s", "control_copy_s")]
        return (sample.get("sampled_backpointer_replays") == ranks
                and all(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0
                        for seconds in durations)
                and durations[0] > 0 and durations[1] > 0
                and math.isclose(sample["step_s"], math.fsum(durations), abs_tol=1e-9))

    identity_pairs = (
        (task.get("frontier_sha256"), kaggle.get("frontier_sha256")),
        (artifacts.get("puzzle_info_sha256"), kaggle.get("puzzle_info_sha256")),
        (artifacts.get("checkpoint_sha256"), kaggle.get("checkpoint_sha256")),
        (artifacts.get("artgor_jax_model_sha256"), kaggle.get("model_source_sha256")),
    )
    conditions = {
        "completed_fixed_frontier_runs": (tpu.get("status") == "paired_full_depth_complete"
                                         and kaggle.get("status") == "measured"),
        "archived_kaggle_reference_engine": (
            kaggle.get("engine_sha256") == _KAGGLE_REFERENCE_ENGINE_SHA256),
        "same_frontier_puzzle_checkpoint_and_model": all(
            tpu_value and tpu_value == kaggle_value for tpu_value, kaggle_value in identity_pairs),
        "four_v5e_per_engine": (four_v5e([device.get("kind") for device in tpu.get("devices", [])])
                                and four_v5e(kaggle.get("devices", []))),
        "same_bfloat16_operand_dtype": (
            tpu_depth.get("scorer_dtype") == kaggle.get("scorer_dtype") == "bfloat16"),
        "tpu_final_moves_only_balance_surplus": (
            tpu_depth.get("final_birth_placement") is True and type(moved) is int
            and 0 <= moved <= k and moved == movement.get("minimum_required_moves")),
        "same_empty_initial_history": (
            task.get("initial_history") == kaggle.get("initial_history") == "empty"
            and task.get("incoming_moves") == kaggle.get("incoming_moves") == "unknown_minus_one"),
        "saturated_input_and_output": (
            tpu_depth.get("input_frontier_counts") == full_counts
            and tpu_depth.get("published_frontier_counts") == full_counts
            and kaggle.get("global_input_parents") == k
            and kaggle.get("ranks") == ranks and kaggle.get("b_local") == per_rank
            and bool(kaggle_samples)
            and all(sample.get("output_nonpadding_by_rank") == full_counts
                    and sample.get("output_unique_hashes_by_rank") == full_counts
                    for sample in kaggle_samples)),
        "three_warm_samples_through_host_backpointer_publication": (
            len(tpu_warm) >= 3 and len(kaggle_warm) >= 3
            and all(type(seconds) in (int, float) and np.isfinite(seconds) and seconds > 0
                    for seconds in (*tpu_warm, *kaggle_warm))
            and tpu_depth.get("warm_calls_without_backend_compile_events") is True
            and tpu_depth.get("host_backpointer_bytes_per_survivor") in (4, 12)
            and kaggle.get("host_backpointer_bytes_per_survivor") == 4),
        "host_ready_timing_endpoints_and_backpointer_replay": (
            (tpu_depth.get("step_timing_endpoint"),
             tpu_depth.get("host_backpointer_bytes_per_survivor")) in (
                (_TPU_STEP_TIMING_ENDPOINT, 12), (_TPU_COMPACT_STEP_TIMING_ENDPOINT, 4))
            and kaggle.get("step_timing_endpoint") == kaggle_endpoint
            and tpu_depth.get("replayed_history_links") == 2 * ranks
            and all(type(sample.get("step_s")) in (int, float) and kaggle_host_ready(sample)
                    for sample in kaggle_samples)),
    }
    missing = [name for name, passed in conditions.items() if not passed]
    result = {
        "status": "incomparable" if missing else "measured",
        "required_speedup": 2.0,
        "passes_2x_target": None,
        "missing_conditions": missing,
        "timing_scope": "same-input depth through each engine's host-ready backpointers",
        "history_and_selection": {
            "tpu": {
                "step_timing_endpoint": tpu_depth.get("step_timing_endpoint"),
                "host_bytes_per_survivor": tpu_depth.get("host_backpointer_bytes_per_survivor"),
                "selection": tpu_depth.get("selection"),
                "final_birth_placement": tpu_depth.get("final_birth_placement"),
                "logical_child_movement": movement,
            },
            "kaggle": {
                "step_timing_endpoint": kaggle.get("step_timing_endpoint"),
                "host_bytes_per_survivor": kaggle.get("host_backpointer_bytes_per_survivor"),
                "selection": kaggle.get("selection"),
            },
        },
    }
    if not missing:
        tpu_median = float(np.median(tpu_warm))
        kaggle_median = float(np.median(kaggle_warm))
        deadline = kaggle_median / result["required_speedup"]
        result.update(
            tpu_warm_median_seconds=tpu_median, kaggle_warm_median_seconds=kaggle_median,
            maximum_tpu_seconds_for_2x=deadline, speedup=kaggle_median / tpu_median,
            passes_2x_target=tpu_median <= deadline,
        )
    return result


def compare_torch_tpu_depth_reports(pallas, torch_tpu):
    """Compare complete trained depths on the shared, full-width Cube555 input."""
    from benchmarks.beam_candidate_donor_default_physical_gate import BINS

    depth = pallas.get("paired_full_depth", {})
    artifacts = pallas.get("artifacts", {})
    pallas_config = pallas.get("configuration", {})
    torch_config = torch_tpu.get("config", {})
    full_counts = [262144] * 4
    digests = (
        (pallas.get("task", {}).get("frontier_sha256"), torch_tpu.get("input_sha256")),
        (artifacts.get("puzzle_info_sha256"), torch_tpu.get("puzzle_sha256")),
        (artifacts.get("checkpoint_sha256"), torch_tpu.get("checkpoint_sha256")),
    )
    pallas_warm = depth.get("warm_synchronized_seconds", [])
    torch_warm = torch_tpu.get("warm_depth_seconds", [])
    devices = pallas.get("devices", [])
    conditions = {
        "completed_native_tpu_depths": (
            pallas.get("status") == "paired_full_depth_complete"
            and torch_tpu.get("status") == "published" and torch_tpu.get("device") == "tpu"
            and bool(torch_tpu.get("native_runtime")) and torch_tpu.get("ranks") == 4
            and len(devices) == 4
            and all(device.get("kind") in ("TPU v5e", "TPU v5 lite") for device in devices)),
        "same_input_puzzle_and_checkpoint": all(a and a == b for a, b in digests),
        "same_bfloat16_scorer_dtype": (
            depth.get("scorer_dtype") == "bfloat16" and torch_tpu.get("precision") == "bf16"),
        "same_key_quantization_and_hash_seed": (
            pallas_config.get("zobrist_seed") is not None
            and pallas_config["zobrist_seed"] == torch_tpu.get("zobrist_seed")
            and pallas_config.get("score_bins", BINS) == torch_config.get("score_bins")
            and all(pallas_config.get(field) is not None
                    and pallas_config[field] == torch_config.get(field)
                    for field in ("score_scale", "score_max_q"))),
        "balance_only_state_delivery": pallas_config.get("final_birth_placement") is True,
        "saturated_input_and_output": (
            depth.get("input_frontier_counts") == depth.get("published_frontier_counts") == full_counts
            and torch_tpu.get("input_parents") == sum(full_counts)
            and torch_tpu.get("output_counts") == full_counts),
        "host_ready_history_with_sampled_replay": (
            depth.get("step_timing_endpoint") in (
                _TPU_STEP_TIMING_ENDPOINT, _TPU_COMPACT_STEP_TIMING_ENDPOINT)
            and torch_tpu.get("scope") == TORCH_TPU_DEPTH_SCOPE
            and depth.get("replayed_history_links") == torch_tpu.get("history_links_replayed") == 8),
        "valid_warm_timings": (
            bool(pallas_warm) and bool(torch_warm)
            and depth.get("warm_calls_without_backend_compile_events") is True
            and all(type(value) in (float, int) and math.isfinite(value) and value > 0
                    for value in (*pallas_warm, *torch_warm))),
    }
    missing = [name for name, passed in conditions.items() if not passed]
    if missing:
        return {"status": "incomparable", "missing_conditions": missing}
    pallas_median = float(np.median(pallas_warm))
    torch_median = float(np.median(torch_warm))
    return {
        "status": "measured",
        "timing_scope": "same-input trained depth through host-ready history; backend score keys may differ",
        "pallas_warm_median_seconds": pallas_median,
        "torch_tpu_warm_median_seconds": torch_median,
        "pallas_throughput_over_torch_tpu": torch_median / pallas_median,
    }


def run_isolated_scorer_profile(*, dataset, artgor_source, checkpoint,
                                output, parents, seed, scorer_frontier=None,
                                dump_scorer_keys=False, native_scorer_keys=None,
                                native_scorer_probe_receipt=None, diagnostic_top_k=4096,
                                cuda_driver_max_sm_clock_mhz=None, scorer_precision="bf16"):
    """Warm a standalone TPU scorer batch using the search's exact model path."""
    import jax

    from benchmarks.beam_candidate_donor_default_physical_gate import BINS
    from benchmarks.layernorm_quality import load_puzzle, make_legal_scrambles
    from tpu_beam_search.config import BeamConfig

    if native_scorer_probe_receipt is not None and native_scorer_keys is None:
        raise ValueError("a prepared native scorer probe receipt requires native scorer keys")
    if cuda_driver_max_sm_clock_mhz is not None and (
            native_scorer_keys is None or type(cuda_driver_max_sm_clock_mhz) is not int
            or cuda_driver_max_sm_clock_mhz <= 0):
        raise ValueError("a positive CUDA driver max SM clock requires native scorer keys")
    if native_scorer_keys is not None and scorer_frontier is None:
        raise ValueError("native scorer comparison requires the padded calibration frontier")
    if diagnostic_top_k <= 0:
        raise ValueError("diagnostic_top_k must be positive")

    # Keep the paired scorer shape on a host with more than four local chips.
    devices = jax.local_devices()[:4]
    if len(devices) != 4 or any(device.platform != "tpu" for device in devices):
        raise RuntimeError("scorer profile requires four physical TPU devices")
    if parents < len(devices) or parents % len(devices):
        raise ValueError("scorer parent count must divide evenly across TPU ranks")

    puzzle_path = Path(dataset) / "model" / "puzzle_info.json"
    checkpoint, artgor_source = Path(checkpoint), Path(artgor_source)
    puzzle = load_puzzle(puzzle_path, state_len=150, move_count=30)
    mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
    P = jax.sharding.PartitionSpec
    replicated = jax.sharding.NamedSharding(mesh, P())
    report = {
        "status": "isolated_tpu_scorer_complete",
        "runtime_versions": _versions(("jax", "jaxlib", "libtpu", "torch", "numpy")),
        "devices": [{"id": device.id, "kind": device.device_kind} for device in devices],
        "checkpoint_sha256": sha256_file(checkpoint),
        "artgor_jax_model_sha256": sha256_file(artgor_source / "jax_model.py"),
        "puzzle_info_sha256": puzzle.sha256,
        "move_names": list(puzzle.move_names),
    }
    started = time.perf_counter()
    if scorer_frontier is None:
        depths = (4, 8, 12, 16)
        states = make_legal_scrambles(puzzle, batch=parents, seed=seed, depth_choices=depths).states
        input_source = {"seed": seed, "walk_depths": list(depths)}
    else:
        states, packed_sha256 = load_native_scorer_frontier(scorer_frontier, parents)
        input_source = {
            "native_calibration_frontier": str(scorer_frontier),
            "padded_file_sha256": packed_sha256,
        }
    inputs = jax.device_put(states, jax.sharding.NamedSharding(mesh, P("core", None)))
    jax.block_until_ready(inputs)
    report["synchronized_corpus_and_input_setup_seconds"] = time.perf_counter() - started
    report["input"] = {
        **input_source,
        "states_sha256": hashlib.sha256(states.tobytes()).hexdigest(),
        "live_parents": int(states.shape[0]),
        "parents_per_rank": parents // len(devices),
    }
    reference_keys = None
    if native_scorer_keys is not None:
        reference_keys, reference = load_native_scorer_keys(
            native_scorer_keys, padded_corpus_sha256=packed_sha256,
            checkpoint_sha256=report["checkpoint_sha256"], parents=parents,
            move_names=puzzle.move_names, prepared_probe_receipt=native_scorer_probe_receipt)

    started = time.perf_counter()
    engine, prepared = _prepare_cube555_scorer(
        checkpoint, artgor_source, mesh, replicated, report, scorer_precision=scorer_precision)
    jax.block_until_ready(prepared)
    report["synchronized_checkpoint_and_weight_setup_seconds"] = time.perf_counter() - started
    # Scorer compilation is lazy and belongs to the first synchronized call.
    report["weight_prepare_and_dispatch_seconds"] = report.pop("weight_prepare_and_compile_seconds")

    dtype = str(prepared.input.dense.weight.dtype)
    peak_tflops = 197 * len(devices) if dtype == "bfloat16" and all(
        device.device_kind in ("TPU v5 lite", "TPU v5e") for device in devices) else None
    quantization = {
        "score_scale": BeamConfig.SCORE_SCALE,
        "score_max_q": BeamConfig.SCORE_MAX_Q,
        "score_bins": BINS,
    }
    scorer = measure_resident_scorer(
        engine, inputs, prepared,
        flops_per_parent=report["model_contract"]["useful_dense_scorer_flops_per_parent"],
        nominal_dense_peak_tflops=peak_tflops,
        score_key_call=make_resident_score_key_call(mesh, **quantization),
        score_key_dump=(Path(output) / "scorer_keys.u32le" if dump_scorer_keys else None),
        native_reference_keys=reference_keys,
        diagnostic_top_k=diagnostic_top_k,
    )
    if scorer["output_shape"] != [parents, report["model_contract"]["move_count"]]:
        raise ValueError("isolated scorer output does not match the live parent and move counts")
    scorer["with_score_keys"]["quantization"] = quantization
    if reference_keys is not None:
        scorer["with_score_keys"]["native_cuda_comparison"].update({
            "scope": ("Scorer diagnostic before Hash128, deduplication, and search selection. "
                      "Key export and comparison occur outside timing."),
            "reference": reference,
        })
    report["isolated_tpu_scorer"] = {
        **scorer,
        "chip_count": len(devices),
        "precision_policy": report["model_contract"]["precision_policy"],
        "dense_operand_dtype": dtype,
        "nominal_dense_peak_source": (
            "https://docs.cloud.google.com/tpu/docs/v5e" if peak_tflops is not None else None),
    }
    if reference_keys is not None:
        scorer["with_score_keys"]["native_cuda_performance"] = compare_native_scorer_timings(
            report, reference, cuda_driver_max_sm_clock_mhz=cuda_driver_max_sm_clock_mhz)
    _save_report(report, output)
    return report


def resolve_profile_capture_settings(profile_dir, *, capture_xplane=False,
                                     dump_full_frontier_history=None):
    """Keep timing, XPlane capture, and full frontier export independent.

    A timed profile defaults to no XPlane and no full frontier artifact. A
    correctness run keeps its historical full frontier audit/export default.
    XPlane capture requires a profile directory, which is used only as its
    destination when capture is explicitly enabled.
    """
    profile_mode = profile_dir is not None
    if type(capture_xplane) is not bool:
        raise ValueError("capture_xplane must be bool")
    if capture_xplane and not profile_mode:
        raise ValueError("capture_xplane requires profile_dir")
    if dump_full_frontier_history is None:
        dump_full_frontier_history = not profile_mode
    if type(dump_full_frontier_history) is not bool:
        raise ValueError("dump_full_frontier_history must be bool or None")
    return profile_mode, capture_xplane, dump_full_frontier_history


def saturated_untraced_profile_records(depths, beam_count):
    return [depth for depth in depths
            if (not depth["trace_captured"] and depth["status"] == "published"
                and depth["input_frontier_count"] == beam_count
                and depth["total_count"] == beam_count)]


def compact_candidate_ring_control_summary(*, ring_index, live_count,
                                           ring_error, batch_error):
    """Keep the producer failure's ring, rank and local control identity."""
    if type(ring_index) is not int or ring_index < 0:
        raise ValueError("ring_index must be a nonnegative integer")
    live = np.asarray(live_count)
    ring = np.asarray(ring_error)
    batch = np.asarray(batch_error)
    if (live.dtype != np.uint32 or live.ndim != 3
            or live.shape[1:] != (1, 128)
            or ring.dtype != np.uint32
            or ring.shape != (live.shape[0], 2, 128)
            or batch.dtype != np.uint32 or batch.shape != ring.shape):
        raise ValueError("candidate ring controls have an invalid rank-local ABI")
    return {
        "ring_index": ring_index,
        "rank_live_candidates": live[:, 0, 0].astype(np.uint32, copy=False).tolist(),
        "rank_error": ring[..., 0].tolist(),
        "rank_batch_error": batch[..., 0].tolist(),
    }


def compact_terminal_error_control_summary(*, round_error, round_stop,
                                           stream_controls):
    """Compact an errored depth's lane-zero controls without frontier data."""
    error = np.asarray(round_error)
    stop = np.asarray(round_stop)
    controls = np.asarray(stream_controls)
    if (error.dtype != np.uint32 or error.ndim != 3
            or error.shape[1:] != (1, 128)
            or stop.dtype != np.uint32 or stop.shape != error.shape
            or controls.dtype != np.uint32 or controls.ndim != 4
            or controls.shape[0] != error.shape[0]
            or controls.shape[2:] != (8, 128)):
        raise ValueError("terminal error controls have an invalid rank-local ABI")
    return {
        "round_error_by_rank": error[:, 0, 0].tolist(),
        "round_stop_by_rank": stop[:, 0, 0].tolist(),
        "stream_controls_lane0_by_rank_shard": controls[..., 0].tolist(),
    }


def bind_search_session_producer(search_session, producer):
    """Replace the producer on the calls actually retained by the session."""
    if not callable(producer):
        raise TypeError("producer must be callable")
    calls = search_session.calls
    frontier_calls = calls.frontier_calls._replace(producer=producer)
    updated_calls = calls._replace(frontier_calls=frontier_calls)
    search_session.calls = updated_calls
    return updated_calls


def run_gate(*, dataset, artgor_source, donor_source, checkpoint, output,
             initial_state_id=36, solution_depth=2, max_depth=2,
             beam_count=1000, diagnostic_parents=1024, diagnostic_top_k=4096,
             seed=0x555E4, torch_threads=8, source_head="unknown",
             donor_head="7a64b79524ec0a81d7fa8c08bf0082639a9a8a40",
             source_bundle_sha256="unknown", capture_first_ring_only=False,
             scramble_depth=0, scramble_seed=None, profile_dir=None,
             profile_from_depth=1, profile_to_depth=None,
             parents_per_slot=None, final_chunk_width=128, final_birth_placement=True,
             pressure_only_s3=False,
             capture_xplane=False,
             capture_ring_controls=False,
             rings_per_consume=1,
             dump_full_frontier_history=None,
             paired_frontier=None, paired_kaggle_report=None, paired_torch_tpu_report=None,
             paired_repetitions=3, paired_compiled_memory=False, sparse_s2=False,
             wide_history=False, wait_host_history=False):
    """Run a trained ResMLPQ search and exact byte replay on four v5e chips.

    The fixed-score multi-depth gate remains the algorithmic parity oracle.
    This gate uses the real model scores; its numerical reference is the
    pinned donor's PyTorch CPU implementation, because this TPU VM has no CUDA
    device. It therefore does not claim PyTorch CUDA/TPU ranking parity.
    """
    import jax
    import jax.numpy as jnp

    from benchmarks.layernorm_quality import load_puzzle, make_legal_scrambles, tensor_metrics
    from benchmarks import beam_candidate_donor_default_physical_gate as donor_gate
    from tpu_beam_search import (
        BeamSearchResult,
        extract_solved_records,
        initialize_candidate_round_state,
        make_sharded_search_calls,
        make_sharded_search_state_templates,
        prepare_sharded_search_session,
        replay_sharded_search_result,
    )
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_beam_search.beam_s4_histogram import score_histogram_width
    from tpu_beam_search.beam_stream2 import pallas_hash_goal

    dataset = Path(dataset).resolve()
    artgor_source = Path(artgor_source).resolve()
    donor_source = Path(donor_source).resolve() if donor_source is not None else None
    checkpoint = Path(checkpoint).resolve()
    output = Path(output)
    puzzle_path = dataset / "model" / "puzzle_info.json"
    test_csv = dataset / "competition" / "test.csv"
    layout_path = dataset / "model" / "piece_layout_555.json"
    source_root = Path(__file__).resolve().parents[1]
    source_overlay_files = {
        "src/tpu_beam_search/beam_collector.py": sha256_file(
            source_root / "src" / "tpu_beam_search" / "beam_collector.py"),
        "src/tpu_beam_search/beam_final_response.py": sha256_file(
            source_root / "src" / "tpu_beam_search" / "beam_final_response.py"),
        "benchmarks/beam_cube555_model_search_physical_gate.py": sha256_file(
            Path(__file__).resolve()),
    }
    source_overlay_manifest = json.dumps(
        source_overlay_files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    required_files = (checkpoint, puzzle_path, artgor_source / "jax_model.py")
    if paired_frontier is None:
        if donor_source is None:
            raise ValueError("donor_source is required for the numeric diagnostic")
        required_files += (test_csv, layout_path, donor_source / "models.py")
    for required in required_files:
        if not required.is_file():
            raise FileNotFoundError(required)
    if (type(max_depth) is not int or max_depth < 1
            or type(solution_depth) is not int or solution_depth < 0
            or (scramble_depth == 0 and solution_depth > max_depth)):
        raise ValueError("invalid search depth or competition solution-depth limit")
    if type(scramble_depth) is not int or scramble_depth < 0:
        raise ValueError("scramble_depth must be a nonnegative integer")
    if (type(final_chunk_width) is not int or final_chunk_width < 128
            or final_chunk_width % 128
            or final_chunk_width & (final_chunk_width - 1)):
        raise ValueError("final_chunk_width must be a power-of-two multiple of 128")
    if type(final_birth_placement) is not bool:
        raise ValueError("final_birth_placement must be bool")
    if scramble_seed is None:
        scramble_seed = seed
    if type(scramble_seed) is not int or scramble_seed < 0:
        raise ValueError("scramble_seed must be a nonnegative integer")
    if type(capture_ring_controls) is not bool:
        raise ValueError("capture_ring_controls must be bool")
    if type(rings_per_consume) is not int or not 1 <= rings_per_consume <= 16:
        raise ValueError("rings_per_consume must be an integer in [1,16]")
    if paired_kaggle_report is not None and paired_frontier is None:
        raise ValueError("paired Kaggle comparison requires a fixed frontier")
    if paired_torch_tpu_report is not None and paired_frontier is None:
        raise ValueError("paired TorchTPU comparison requires a fixed frontier")
    if paired_compiled_memory and paired_frontier is None:
        raise ValueError("paired compiled memory analysis requires a fixed frontier")
    kaggle_report = (json.loads(Path(paired_kaggle_report).read_text(encoding="utf-8"))
                     if paired_kaggle_report is not None else None)
    torch_tpu_report = (json.loads(Path(paired_torch_tpu_report).read_text(encoding="utf-8"))
                        if paired_torch_tpu_report is not None else None)
    if paired_frontier is not None:
        if (profile_dir is not None or capture_xplane or capture_first_ring_only
                or capture_ring_controls or dump_full_frontier_history
                or pressure_only_s3 or scramble_depth):
            raise ValueError("paired frontier requires the ordinary untraced depth path")
        if type(paired_repetitions) is not int or paired_repetitions < 1:
            raise ValueError("paired repetitions must be a positive integer")
        dump_full_frontier_history = False
    (profile_mode, capture_xplane, dump_full_frontier_history) = (
        resolve_profile_capture_settings(
            profile_dir,
            capture_xplane=capture_xplane,
            dump_full_frontier_history=dump_full_frontier_history,
        ))
    if profile_to_depth is None:
        profile_to_depth = max_depth
    if profile_mode and (type(profile_from_depth) is not int
                         or type(profile_to_depth) is not int
                         or not 1 <= profile_from_depth <= profile_to_depth <= max_depth):
        raise ValueError("profile depth interval must be within the search depth cap")
    if profile_mode:
        profile_dir = Path(profile_dir).resolve()
        profile_dir.mkdir(parents=True, exist_ok=True)
    if profile_mode and capture_first_ring_only:
        raise ValueError("profile mode cannot be combined with first-ring capture")
    if not 1 <= beam_count < 0x80000000:
        raise ValueError("beam_count must fit the positive signed32 search ABI")
    if diagnostic_parents < 1 or diagnostic_top_k < 1:
        raise ValueError("diagnostic parent and top-k sizes must be positive")
    geometry = resolve_search_geometry(
        donor_gate, beam_count=beam_count,
        parents_per_slot=parents_per_slot)
    if paired_frontier is not None and beam_count % geometry.rank_count:
        raise ValueError("paired frontier requires the same whole parent count on each rank")
    stream3_period = resolve_stream3_period(
        donor_gate, geometry, pressure_only=pressure_only_s3)

    donor_gate_sha = donor_head
    file_hashes = {
        "checkpoint_sha256": sha256_file(checkpoint),
        "puzzle_info_sha256": sha256_file(puzzle_path),
        "artgor_jax_model_sha256": sha256_file(artgor_source / "jax_model.py"),
        "beam_collector_sha256": source_overlay_files[
            "src/tpu_beam_search/beam_collector.py"],
        "model_gate_benchmark_sha256": source_overlay_files[
            "benchmarks/beam_cube555_model_search_physical_gate.py"],
    }
    if paired_frontier is None:
        file_hashes.update(
            competition_test_sha256=sha256_file(test_csv),
            piece_layout_sha256=sha256_file(layout_path),
            donor_models_sha256=sha256_file(donor_source / "models.py"),
        )
    report = {
        "status": "running",
        "exact_replay": False,
        "source_head": source_head,
        "donor_head": donor_gate_sha,
        "source_bundle_sha256": source_bundle_sha256,
        "source_overlay_sha256": hashlib.sha256(source_overlay_manifest).hexdigest(),
        "source_overlay_files": source_overlay_files,
        "capture_benchmark_sha256": source_overlay_files[
            "benchmarks/beam_cube555_model_search_physical_gate.py"],
        "artifacts": {**file_hashes,
                       "release_asset_sha256": "49d61a127540cd197db9bf75aacad5712a7ab54d3fbcb39bf2da9ae9bb477286"},
        "scope": (
            "same-input full Cube555 depth via the ordinary TPU depth driver"
            if paired_frontier is not None else
            ("trained ResMLPQ checkpoint on a deterministic legal Cube555 "
             "random-walk scramble for warmed throughput profiling; four "
             "physical TPU v5e devices; ordinary rank-sharded depth driver; "
             "no shortest-path or native CUDA claim")
            if profile_mode and scramble_depth else
            "trained ResMLPQ checkpoint on a real Cube555 competition row; "
            "four physical TPU v5e devices; donor score-key quantization and "
            "rank-sharded depth driver; bytewise move replay; numeric ranking "
            "compared against pinned donor PyTorch CPU, not CUDA"),
        "runtime_versions": _versions(("jax", "jaxlib", "libtpu", "torch", "numpy")),
        "configuration": {
            "input_kind": ("paired_frontier" if paired_frontier is not None else
                           "legal_random_scramble" if scramble_depth else "competition_row"),
            "initial_state_id": (None if scramble_depth or paired_frontier is not None
                                 else initial_state_id),
            "solution_depth_oracle_limit": (
                None if scramble_depth or paired_frontier is not None else solution_depth),
            "scramble_depth": scramble_depth or None,
            "scramble_seed": scramble_seed if scramble_depth else None,
            "max_search_depth": 1 if paired_frontier is not None else max_depth,
            "beam_count": beam_count,
            "final_selection_kmax": beam_count,
            "final_selection_capacity": max(128, 1 << (beam_count - 1).bit_length()),
            "final_materialization_chunk_candidates": final_chunk_width,
            "final_birth_placement": final_birth_placement,
            "pressure_only_s3_diagnostic": pressure_only_s3,
            "stream3_period_completed_s4_jobs": stream3_period,
            "s4_clean_ready_threshold": geometry.s4_clean_ready_threshold,
            "s4_dirty_trigger": geometry.s4_dirty_trigger,
            "parents_per_slot_per_rank": geometry.parents_per_slot,
            "candidate_capacity_per_rank": geometry.candidate_capacity,
            "receive_capacity_per_rank": geometry.receive_capacity,
            "frontier_capacity_per_rank": geometry.frontier_capacity,
            "resident_reserve_per_owner_shard": geometry.resident_reserve,
            "bank_capacity_per_sibling_buffer": geometry.bank_capacity,
            "score_bins": donor_gate.BINS,
            "score_scale": 1024,
            "score_max_q": 300.0,
            "zobrist_seed": seed,
            "diagnostic_parents": diagnostic_parents,
            "diagnostic_top_k": diagnostic_top_k,
            "torch_threads": torch_threads,
            "profile_from_depth": profile_from_depth if profile_mode else None,
            "profile_to_depth": profile_to_depth if profile_mode else None,
            "warmed_profile_enabled": profile_mode,
            "capture_xplane": capture_xplane,
            "capture_ring_controls": capture_ring_controls,
            "profile_timing_valid": (
                profile_mode and not capture_ring_controls and not capture_xplane),
            "dump_full_frontier_history": dump_full_frontier_history,
        },
    }
    profile_trace_started = False
    profile_trace_was_started = False
    profile_samples = []
    _save_report(report, output)
    try:
        devices = jax.devices()
        if len(devices) != 4 or any(device.platform != "tpu" for device in devices):
            raise RuntimeError("requires exactly four physical TPU devices (v5e-4)")
        if paired_frontier is not None and any(
                device.device_kind not in ("TPU v5 lite", "TPU v5e") for device in devices):
            raise RuntimeError("the paired Cube555 comparison requires v5e-4")
        report["devices"] = [
            {"id": device.id, "kind": device.device_kind,
             "process_index": device.process_index}
            for device in devices
        ]
        if profile_mode:
            report["profile_device_memory_before"] = _device_memory_stats(devices)
        mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
        P = jax.sharding.PartitionSpec
        replicated = jax.sharding.NamedSharding(mesh, P())
        puzzle = load_puzzle(puzzle_path, state_len=150, move_count=30)
        state_width = 160
        class_count = int(puzzle.solved.size)
        ranks = geometry.rank_count
        paired_rows = None
        if paired_frontier is not None:
            packed = _read_padded_cube555_frontier(
                paired_frontier, beam_count, require_live_parents=True)
            if np.any(packed[:, :puzzle.solved.size] >= class_count):
                raise ValueError("paired frontier contains a label outside the Cube555 range")
            paired_rows = packed.reshape(ranks, beam_count // ranks, state_width)
            report["task"] = {
                "input_kind": "paired_frontier",
                "frontier_sha256": hashlib.sha256(packed).hexdigest(),
                "initial_history": "empty",
                "incoming_moves": "unknown_minus_one",
                "puzzle_sha256": puzzle.sha256,
            }
            _save_report(report, output)
        else:
            scramble_moves = None
            if scramble_depth:
                task, scramble_moves = make_scrambled_task(
                    puzzle, scramble_depth=scramble_depth, seed=scramble_seed)
            else:
                task = load_competition_task(
                    test_csv, puzzle, initial_state_id=initial_state_id,
                    solution_depth=solution_depth)
            if task.known_solution is None:
                raise AssertionError(
                    f"competition row {initial_state_id} has no CPU solution within "
                    f"depth {solution_depth}")
            report["task"] = {
                "input_kind": "legal_random_scramble" if scramble_depth else "competition_row",
                "initial_state_id": task.initial_state_id,
                "initial_state_sha256": hashlib.sha256(
                    task.initial_state.tobytes()).hexdigest(),
                "solved_state_sha256": hashlib.sha256(puzzle.solved.tobytes()).hexdigest(),
                "puzzle_sha256": puzzle.sha256,
                "move_names_sha256": hashlib.sha256(
                    "\0".join(puzzle.move_names).encode("utf-8")).hexdigest(),
                "known_solution_move_ids": list(task.known_solution),
                "known_solution_move_names": [puzzle.move_names[i]
                                               for i in task.known_solution],
                "known_solution_is_shortest": not bool(scramble_depth),
                "scramble_seed": scramble_seed if scramble_depth else None,
                "scramble_move_ids": list(scramble_moves) if scramble_moves is not None else None,
            }
            _save_report(report, output)

        # Compile the 150-label S2 gather on TPU before building the complete
        # search. Ten trailing bytes are zero storage padding, with zero
        # Zobrist rows, so hashes remain those of the 150-byte donor state.
        generators_np = np.tile(
            np.arange(state_width, dtype=np.int32), (len(puzzle.move_names), 1))
        generators_np[:, :puzzle.solved.size] = puzzle.moves
        central_np = np.zeros((state_width,), dtype=np.uint8)
        central_np[:puzzle.solved.size] = puzzle.solved
        zobrist_np = make_zobrist_table(
            state_width=state_width, class_count=class_count,
            active_positions=puzzle.solved.size, seed=seed)
        if paired_rows is None:
            direct_parents = np.zeros((2, state_width), dtype=np.uint8)
            direct_parents[0, :puzzle.solved.size] = task.initial_state
            direct_parents[1] = central_np
            started = time.perf_counter()
            physical_hashes, physical_goals, physical_valid = pallas_hash_goal(
                jnp.asarray(direct_parents), jnp.asarray(generators_np),
                jnp.asarray(central_np), jnp.asarray(zobrist_np),
                jnp.asarray([2], jnp.uint32), interpret=False)
            jax.block_until_ready((physical_hashes, physical_goals, physical_valid))
            observed_hashes = np.asarray(physical_hashes)
            observed_goals = np.asarray(physical_goals)
            observed_valid = np.asarray(physical_valid)
            expected_hashes = np.zeros((4, 128), np.uint32)
            expected_goals = np.zeros((1, 128), np.uint32)
            zobrist_matrix = zobrist_np.reshape((4, state_width, class_count))
            hash_positions = np.arange(state_width, dtype=np.int64)
            for parent_index in range(2):
                for move_index in range(len(puzzle.move_names)):
                    child = direct_parents[parent_index, generators_np[move_index]]
                    candidate = parent_index * len(puzzle.move_names) + move_index
                    expected_hashes[:, candidate] = np.bitwise_xor.reduce(
                        zobrist_matrix[:, hash_positions, child.astype(np.int64)], axis=1)
                    expected_goals[0, candidate] = np.array_equal(child, central_np)
            np.testing.assert_array_equal(observed_hashes, expected_hashes)
            np.testing.assert_array_equal(observed_goals, expected_goals)
            np.testing.assert_array_equal(observed_valid,
                                          (np.arange(128) < 60)[None, :])
            report["physical_s2_state150"] = {
                "status": "exact",
                "hash_mode": "dense",
                "compile_and_execution_seconds": time.perf_counter() - started,
                "logical_state_len": int(puzzle.solved.size),
                "storage_width": state_width,
                "zobrist_table_sha256": hashlib.sha256(zobrist_np.tobytes()).hexdigest(),
                "hashes_sha256": hashlib.sha256(observed_hashes.tobytes()).hexdigest(),
                "goal_flags": int(observed_goals.sum()),
                "valid_candidates": int(observed_valid.sum()),
                "oracle": "NumPy Hash128 over 150 labels; zero Zobrist rows for storage padding",
            }
            _save_report(report, output)

        engine, prepared = _prepare_cube555_scorer(
            checkpoint, artgor_source, mesh, replicated, report,
            state_storage_len=state_width)
        dense_flops_per_parent = report["model_contract"]["useful_dense_scorer_flops_per_parent"]
        _save_report(report, output)

        if paired_rows is None:
            # A fixed legal corpus isolates numeric model drift from search policy.
            scrambles = make_legal_scrambles(
                puzzle, batch=diagnostic_parents, seed=seed,
                depth_choices=(4, 8, 12, 16))
            diagnostic_states = np.ascontiguousarray(scrambles.states, dtype=np.uint8)
            diagnostic_storage = np.pad(
                diagnostic_states, ((0, 0), (0, state_width - puzzle.solved.size)))
            diagnostic_device = jax.device_put(
                diagnostic_storage,
                jax.sharding.NamedSharding(mesh, P("core", None)))
            started = time.perf_counter()
            tpu_scores = engine(diagnostic_device, prepared)
            jax.block_until_ready(tpu_scores)
            report["tpu_diagnostic_seconds"] = time.perf_counter() - started
            tpu_values = np.asarray(tpu_scores, dtype=np.float32)
            report["diagnostic_input"] = {
                "shape": list(diagnostic_states.shape),
                "dtype": str(diagnostic_states.dtype),
                "states_sha256": hashlib.sha256(diagnostic_states.tobytes()).hexdigest(),
                "walk_sequences_sha256": hashlib.sha256(
                    np.ascontiguousarray(scrambles.sequences).view(np.uint8)).hexdigest(),
                "depth_counts": {
                    str(int(depth)): int(np.count_nonzero(scrambles.lengths == depth))
                    for depth in np.unique(scrambles.lengths)},
            }

            donor_models = _load_module_from_path(
                "tpu_gate_pinned_cuda_donor_models", donor_source / "models.py")
            import torch
            torch.set_num_threads(torch_threads)
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            donor_model, donor_config = donor_models.load_model(checkpoint, layout)
            torch_states = torch.from_numpy(diagnostic_states.copy())
            started = time.perf_counter()
            with torch.inference_mode():
                donor_cpu_values = donor_model(torch_states).detach().cpu().numpy().astype(np.float32)
            report["donor_torch_cpu_diagnostic_seconds"] = time.perf_counter() - started
            if tpu_values.shape != donor_cpu_values.shape:
                raise AssertionError("TPU and donor CPU model score shapes differ")
            tpu_keys = numpy_score_keys(tpu_values)
            donor_cpu_keys = numpy_score_keys(donor_cpu_values)
            report["numeric_model_comparison"] = {
                "reference": "pinned current MultiGPUBeamSearch PyTorch model on CPU FP32",
                "candidate": "Artgor exact two-call TPU inference on v5e BF16 path",
                "cuda_execution_performed": False,
                "donor_model_config": donor_config,
                "raw_score_metrics": tensor_metrics(donor_cpu_values, tpu_values),
                "quantized_score_key_ranking": compare_score_rankings(
                    donor_cpu_keys, tpu_keys, top_k=diagnostic_top_k),
            }
            report["diagnostic_output"] = {
                "tpu_shape": list(tpu_values.shape),
                "tpu_dtype": str(np.asarray(tpu_scores).dtype),
                "tpu_scores_sha256": hashlib.sha256(tpu_values.view(np.uint8)).hexdigest(),
                "donor_cpu_scores_sha256": hashlib.sha256(
                    donor_cpu_values.view(np.uint8)).hexdigest(),
                "tpu_keys_sha256": hashlib.sha256(tpu_keys.tobytes()).hexdigest(),
                "donor_cpu_keys_sha256": hashlib.sha256(donor_cpu_keys.tobytes()).hexdigest(),
            }
            _save_report(report, output)

        frontier_capacity = geometry.frontier_capacity
        if paired_rows is None:
            frontier_counts = (1, 0, 0, 0)
            frontier_np = np.zeros((ranks, frontier_capacity, state_width), np.uint8)
            frontier_np[0, 0, :puzzle.solved.size] = task.initial_state
        else:
            local_count = paired_rows.shape[1]
            frontier_counts = (local_count,) * ranks
            frontier_np = np.pad(
                paired_rows, ((0, 0), (0, frontier_capacity - local_count), (0, 0))
            ) if local_count < frontier_capacity else paired_rows
        frontiers = tuple(jax.device_put(frontier_np[rank], devices[rank])
                          for rank in range(ranks))
        current = PublishedBeamDepth(
            0, frontiers, frontier_counts, RankHistoryStore(world_size=ranks))
        generators = jax.device_put(generators_np, replicated)
        central = jax.device_put(central_np, replicated)
        zobrist = jax.device_put(zobrist_np, replicated)
        beam_np = np.zeros((2, 128), np.uint32)
        beam_np[0, 0] = np.uint32(beam_count)
        beam = jax.device_put(beam_np, replicated)
        force = jax.device_put(np.asarray([0], np.uint32), replicated)
        neutral_np = np.zeros((8, geometry.candidate_capacity), np.uint32)
        neutral_np[6, :] = np.uint32(0xffffffff)
        neutral = jax.device_put(neutral_np, replicated)
        histogram_width = score_histogram_width(
            bins=donor_gate.BINS, bank_capacity=geometry.bank_capacity, compact=True)
        report["periodic_histogram_storage"] = {
            "format": "versioned_sorted_score_prefixes",
            "uint32_row_width": histogram_width,
            "bytes_per_rank": 2 * 2 * donor_gate.SHARD_COUNT * histogram_width * 4,
        }
        templates = make_sharded_search_state_templates(
            mesh, shard_count=donor_gate.SHARD_COUNT,
            bank_capacity=geometry.bank_capacity,
            histogram_width=histogram_width,
            frontier_capacity=frontier_capacity,
            state_width=state_width, move_count=None if wide_history else geometry.move_count)
        round_state = initialize_candidate_round_state(templates.round_state)
        materialization = templates.final_state
        calls = make_sharded_search_calls(
            mesh,
            bins=donor_gate.BINS,
            period=stream3_period,
            clean_ready_threshold=geometry.s4_clean_ready_threshold,
            dirty_trigger=geometry.s4_dirty_trigger,
            stop_on_found=True,
            **geometry.stream3_call_kwargs(),
            max_beam_count=beam_count,
            final_chunk_width=final_chunk_width,
            final_birth_placement=final_birth_placement,
            parents_per_slot=geometry.parents_per_slot,
            slot_count=geometry.slot_count,
            move_count=geometry.move_count,
            state_len=puzzle.solved.size,
            weights_example=prepared,
            score_ring=engine,
            score_scale=1024,
            score_max_q=300.0,
            interpret=False,
            rings_per_consume=rings_per_consume,
            canonical_bank_tail=True,
            compact_histograms=True,
        )
        ring_pool_slots = max(geometry.ring_pool_slots, 2 * rings_per_consume)
        session_started = time.perf_counter()
        search_session = prepare_sharded_search_session(
            calls, ring_count=ring_pool_slots,
            round_state_template=round_state,
            final_state_template=materialization, weights=prepared,
            generators=generators, central=central, zobrist=zobrist,
            beam=beam, force=force, neutral=neutral,
            parents_per_slot=geometry.parents_per_slot,
            slot_count=geometry.slot_count, sparse_s2=sparse_s2)
        report["s2_hash_mode"] = "sparse_delta" if sparse_s2 else "dense"
        if sparse_s2:
            jax.block_until_ready(search_session.zobrist)
            report["s2_plan_preparation_seconds"] = time.perf_counter() - session_started
        pool = search_session.pool
        compact_history = materialization.history.shape[2] == 1
        wire_bytes = 4 if compact_history else 12
        wire_capacity = materialization.history.shape[1] * 128
        if paired_rows is not None:
            jax.block_until_ready((frontiers, round_state, materialization, prepared,
                                   generators, central, search_session.zobrist,
                                   beam, force, neutral))
            report["paired_device_memory_before"] = _device_memory_stats(devices)
            timing, published = measure_full_frontier_depth(
                search_session, current, round_state, repetitions=paired_repetitions,
                memory_analysis_device=devices[0] if paired_compiled_memory else None)
            transfers = [wire_capacity * wire_bytes if count else 0
                         for count in published.counts]
            useful_history_bytes = sum(published.counts) * wire_bytes
            report["paired_full_depth"] = {
                **timing,
                "logical_q_values": beam_count * geometry.move_count,
                "logical_rings": ring_count_for_frontier(frontier_counts, geometry),
                "rings_per_consume": rings_per_consume,
                "ring_pool_slots": ring_pool_slots,
                "selection": "global exact score-key cutoff after Hash128 A/B dedup",
                "final_birth_placement": final_birth_placement,
                "scorer_dtype": str(prepared.input.dense.weight.dtype),
                "step_timing_endpoint": (_TPU_COMPACT_STEP_TIMING_ENDPOINT if compact_history
                                         else _TPU_STEP_TIMING_ENDPOINT),
                "host_backpointer_bytes_per_survivor": wire_bytes,
                "history_wire_format": "packed_uint32" if compact_history else "wide_uint32_soa",
                "history_export_logical_bytes_by_rank": transfers,
                "history_export_unused_slot_bytes": sum(transfers) - useful_history_bytes,
                "median_step_s": timing["warm_median_seconds"],
                **completed_layer_dense_metrics(
                    status="published", live_parents=beam_count,
                    flops_per_parent=dense_flops_per_parent,
                    elapsed_seconds=timing["warm_median_seconds"]),
            }
            _save_report(report, output)
            report["paired_full_depth"]["replayed_history_links"] = (
                audit_paired_frontier_links(published, paired_rows, generators_np))
            report["paired_full_depth"]["logical_child_movement"] = (
                audit_paired_final_movement(published, birth_placement=final_birth_placement))
            report["paired_full_depth"]["publication_digests"] = paired_publication_digests(published)
            if any(state != "Free" for _, state in pool.snapshot()):
                raise AssertionError(f"candidate pool did not drain: {pool.snapshot()}")
            report["paired_device_memory_after"] = _device_memory_stats(devices)
            report["status"] = "paired_full_depth_complete"
            if kaggle_report is not None:
                report["paired_full_depth"]["kaggle_2x_comparison"] = compare_k1m_depth_reports(
                    report, kaggle_report)
            if torch_tpu_report is not None:
                report["paired_full_depth"]["torch_tpu_comparison"] = compare_torch_tpu_depth_reports(
                    report, torch_tpu_report)
            _save_report(report, output)
            return report
        # Diagnostic only: retain small per-rank controls at the producer and
        # final-flush boundaries so a trained replay failure can be localized
        # without copying frontier payloads to the host.
        producer = calls.frontier_calls.producer
        producer_diagnostics = []
        first_ring_capture_written = False

        def capture_produced_ring(*args, **kwargs):
            nonlocal first_ring_capture_written
            ring = producer(*args, **kwargs)
            ring_index = int(np.asarray(jax.device_get(args[2])).reshape(-1)[0])
            diagnostic = compact_candidate_ring_control_summary(
                ring_index=ring_index,
                live_count=np.asarray(jax.device_get(ring.live_count), np.uint32),
                ring_error=np.asarray(jax.device_get(ring.error), np.uint32),
                batch_error=np.asarray(jax.device_get(ring.batch.error), np.uint32),
            )
            if not profile_mode and not first_ring_capture_written:
                words_host = np.asarray(jax.device_get(ring.batch.words), np.uint32)
                payload_host = np.asarray(jax.device_get(ring.batch.payload), np.uint32)
                count_host = np.asarray(jax.device_get(ring.batch.count), np.uint32)
                mask_host = np.asarray(jax.device_get(ring.valid_mask), np.uint32)
                owner_counts = []
                unique_counts = []
                valid_counts = []
                score_ranges = []
                all_hashes = []
                for rank in range(ranks):
                    live_positions = np.flatnonzero(
                        (mask_host[rank, 0] != 0)
                        & (np.arange(mask_host.shape[-1]) < count_host[rank, 0]))
                    # NumPy advanced indexing moves the selected candidate
                    # axis to the front here, yielding [candidate, hash_word].
                    # Keep that layout: transposing also creates four empty
                    # rows on ranks with no live candidates.
                    hashes = words_host[rank, :4, live_positions]
                    unique_hashes = {tuple(int(x) for x in row) for row in hashes}
                    owners = [donor_gate._owner(row) for row in hashes]
                    owner_counts.append(np.bincount(owners, minlength=ranks).tolist())
                    unique_counts.append(len(unique_hashes))
                    valid_counts.append(int(live_positions.size))
                    if live_positions.size:
                        scores = words_host[rank, 6, live_positions]
                        score_ranges.append([int(scores.min()), int(scores.max())])
                    else:
                        score_ranges.append(None)
                    all_hashes.extend(tuple(int(x) for x in row) for row in hashes)
                capture_path = output / "first_candidate_ring.npz"
                np.savez_compressed(
                    capture_path, words=words_host, payload=payload_host,
                    count=count_host, valid_mask=mask_host)
                diagnostic["first_ring_capture"] = {
                    "file": capture_path.name,
                    "sha256": sha256_file(capture_path),
                    "words_sha256": hashlib.sha256(words_host.tobytes()).hexdigest(),
                    "payload_sha256": hashlib.sha256(payload_host.tobytes()).hexdigest(),
                    "count_by_rank": count_host[:, 0].tolist(),
                    "valid_mask_count_by_rank": valid_counts,
                    "unique_hash_count_by_rank": unique_counts,
                    "owner_counts_by_source_rank": owner_counts,
                    "score_min_max_by_rank": score_ranges,
                    "global_unique_hash_count": len(set(all_hashes)),
                }
                first_ring_capture_written = True
            producer_diagnostics.append(diagnostic)
            return ring

        capture_producer = capture_ring_controls or (
            not profile_mode and (rings_per_consume == 1 or capture_first_ring_only))
        if capture_producer:
            calls = bind_search_session_producer(
                search_session, capture_produced_ring)
        report["search_geometry"] = {
            "physical_ranks": ranks,
            "frontier_capacity_per_rank": frontier_capacity,
            "parents_per_slot_per_rank": geometry.parents_per_slot,
            "slot_count_per_rank_per_ring": geometry.slot_count,
            "ring_pool_slots": ring_pool_slots,
            "rings_per_consume": 1 if capture_producer else rings_per_consume,
            "candidate_capacity_per_rank": geometry.candidate_capacity,
            "rank_local_and_incoming_reserve": {
                **stream3_reservation_report(geometry),
            },
            "state_len": int(puzzle.solved.size),
            "state_storage_width": state_width,
            "zobrist_table_sha256": hashlib.sha256(zobrist_np.tobytes()).hexdigest(),
            "zobrist_seed": seed,
        }
        _save_report(report, output)
        if capture_first_ring_only:
            print("RUN capture_first_model_candidate_ring", flush=True)
            started = time.perf_counter()
            frontier_device = jax.device_put(
                frontier_np,
                jax.sharding.NamedSharding(mesh, P("core", None, None)))
            frontier_counts_device = jax.device_put(
                np.asarray(current.counts, np.uint32), replicated)
            ring_index_device = jax.device_put(np.asarray([0], np.uint32), replicated)
            captured_ring = calls.frontier_calls.producer(
                frontier_device, frontier_counts_device, ring_index_device,
                prepared, generators, central, search_session.zobrist, None, None)
            jax.block_until_ready(captured_ring)
            report["first_ring_producer_seconds"] = time.perf_counter() - started
            report["candidate_producer_diagnostics"] = producer_diagnostics
            report["status"] = "producer_capture_complete"
            report["exact_replay"] = False
            _save_report(report, output)
            return report
        input_label = (
            f"legal_scramble_depth={scramble_depth} seed={scramble_seed}"
            if scramble_depth else f"competition_row={initial_state_id}")
        print(f"RUN trained_cube555 {input_label} max_depth={max_depth}", flush=True)
        search_started = time.perf_counter()
        step_seconds = 0.0
        depth_frontiers = []
        initial_depth = current.depth
        known_prefixes = []
        replay_state = task.initial_state.copy()
        for move in task.known_solution:
            replay_state = replay_state[puzzle.moves[move]]
            known_prefixes.append(replay_state.tobytes())
        result = None
        for depth_offset in range(max_depth):
            attempted_depth = depth_offset + 1
            producer_start = len(producer_diagnostics)
            input_counts = tuple(current.counts)
            input_total = sum(input_counts)
            ring_count = ring_count_for_frontier(input_counts, geometry)
            if capture_xplane and attempted_depth == profile_from_depth:
                jax.profiler.start_trace(str(profile_dir))
                profile_trace_started = True
                profile_trace_was_started = True
            trace_captured = profile_trace_started
            step_started = time.perf_counter()
            if profile_trace_started:
                annotation = jax.profiler.TraceAnnotation(
                    f"beam_depth_{attempted_depth}")
            else:
                from contextlib import nullcontext
                annotation = nullcontext()
            with annotation:
                depth_result = search_session.run_depth(current, round_state)
                call_seconds = time.perf_counter() - step_started
                current, round_state = depth_result.published, depth_result.round_state
                wait_started = time.perf_counter()
                jax.block_until_ready((current.frontiers, round_state))
                completion_wait_seconds = time.perf_counter() - wait_started
                host_history_wait_seconds = 0.0
                if wait_host_history and depth_result.status == "published":
                    history_wait_started = time.perf_counter()
                    current.history.wait_for_transfers()
                    host_history_wait_seconds = time.perf_counter() - history_wait_started
            depth_elapsed = call_seconds + completion_wait_seconds + host_history_wait_seconds
            step_seconds += depth_elapsed
            dense_metrics = completed_layer_dense_metrics(
                status=depth_result.status, live_parents=input_total,
                flops_per_parent=dense_flops_per_parent, elapsed_seconds=depth_elapsed)

            if profile_mode and attempted_depth >= profile_from_depth:
                logical_score_slots = input_total * len(puzzle.move_names)
                padded_score_slots = (
                    ring_count * ranks * geometry.candidate_capacity)
                profile_samples.append({
                    "attempted_depth": attempted_depth,
                    "status": depth_result.status,
                    "trace_captured": trace_captured,
                    "input_frontier_counts": list(input_counts),
                    "input_frontier_count": input_total,
                    "score_slots_before_s3": logical_score_slots,
                    "padded_score_slots": padded_score_slots,
                    "synchronized_driver_call_seconds": call_seconds,
                    "completion_wait_seconds": completion_wait_seconds,
                    "synchronized_step_seconds": depth_elapsed,
                    "score_slots_per_second": (
                        logical_score_slots / depth_elapsed
                        if depth_elapsed > 0 else None),
                    **dense_metrics,
                    "published_frontier_count": sum(current.counts),
                    "published_frontier_counts": list(current.counts),
                })

            published_audit = None
            if depth_result.status == "published" and (
                    not profile_mode or dump_full_frontier_history):
                published_audit, audit_arrays = audit_published_frontier_history(
                    current, initial_state=task.initial_state, puzzle=puzzle)
                if dump_full_frontier_history:
                    audit_path = output / (
                        f"published-frontier-history-depth-{current.depth:02d}.npz")
                    np.savez(audit_path, **audit_arrays)
                    published_audit["artifact"] = audit_path.name
                    published_audit["artifact_sha256"] = sha256_file(audit_path)
                all_rows = audit_arrays["frontier_states"]
                rank_counts = [int(value)
                               for value in audit_arrays["frontier_counts"]]
                offset = 0
                rank_rows = []
                for count in rank_counts:
                    rank_rows.append(all_rows[offset:offset + count])
                    offset += count
            elif profile_mode:
                rank_counts = list(current.counts)
                rank_rows = None
            else:
                rank_counts = list(current.counts)
                rank_rows = []
                for rank, count in enumerate(rank_counts):
                    rows = np.asarray(current.frontiers[rank])[:count, :puzzle.solved.size]
                    rank_rows.append(rows)

            if profile_mode:
                logical_rows = None
                unique_rows = None
            else:
                logical_rows = [row.tobytes() for rows in rank_rows for row in rows]
                unique_rows = set(logical_rows)
            observed_depth = current.depth - initial_depth
            expected_prefix = (
                known_prefixes[observed_depth - 1]
                if 0 < observed_depth <= len(known_prefixes) else None
            )
            final_diagnostics = depth_result.final_outputs
            final_summary = None
            if (final_diagnostics is not None
                    and (not profile_mode or depth_result.status == "error")):
                def lane_zero(value):
                    array = np.asarray(value)
                    if array.ndim and array.shape[-1] == 128:
                        array = array[..., 0]
                    return array.tolist()

                final_summary = {
                    name: lane_zero(getattr(final_diagnostics, name))
                    for name in (
                        "materialization_error", "response_error", "history_error",
                        "selection_error", "delivery_error", "prior_error",
                        "flush_error", "response_control", "history_control",
                        "exact_threshold", "target_counts", "keep",
                        "selection_counts",
                    )
                }
                # Controls retain the first local consumer failure in lanes
                # 1..5: ordinal, target, reason, route, valid. Keep these only
                # in the failed-depth receipt so the payload path stays small.
                for name in ("response_control", "history_control"):
                    if hasattr(final_diagnostics, name):
                        value = np.asarray(jax.device_get(
                            getattr(final_diagnostics, name)), dtype=np.uint32)
                        final_summary[f"{name}_witness_lanes_0_to_5"] = (
                            value[..., :6].tolist())
                # selection_counts is [less/equal, source_rank]. Preserve
                # every physical rank instead of reducing it to rank zero.
                phase_counts = np.asarray(final_diagnostics.selection_counts)
                final_summary["selection_counts_by_phase_and_rank"] = (
                    phase_counts[:, :ranks].tolist())
            terminal_error_controls = None
            if profile_mode and depth_result.status == "error":
                terminal_error_controls = compact_terminal_error_control_summary(
                    round_error=np.asarray(jax.device_get(round_state.error), np.uint32),
                    round_stop=np.asarray(jax.device_get(round_state.stop), np.uint32),
                    stream_controls=np.asarray(
                        jax.device_get(round_state.streams.controls), np.uint32),
                )
            depth_frontiers.append({
                "attempted_depth": depth_offset + 1,
                "published_depth": current.depth,
                "status": depth_result.status,
                "trace_captured": trace_captured,
                "input_frontier_counts": list(input_counts),
                "input_frontier_count": input_total,
                "ring_count": ring_count,
                "logical_score_slots_before_s3": (
                    input_total * len(puzzle.move_names)),
                "padded_score_slots": (
                    ring_count * ranks * geometry.candidate_capacity),
                "rank_counts": rank_counts,
                "total_count": sum(rank_counts),
                "unique_state_count": (
                    None if profile_mode else len(unique_rows)),
                "frontier_logical_bytes_sha256": (
                    None if profile_mode else hashlib.sha256(
                        b"".join(logical_rows)).hexdigest()),
                "known_solution_prefix_present": (
                    None if profile_mode else (
                        expected_prefix in unique_rows
                        if expected_prefix is not None else None)
                ),
                "goal_state_present": (
                    None if profile_mode else puzzle.solved.tobytes() in unique_rows),
                "candidate_producer_diagnostics": producer_diagnostics[producer_start:],
                "resident_controls_before_exact_flush_lane0": (
                    None if profile_mode else np.asarray(
                        jax.device_get(round_state.streams.controls))[..., 0].tolist()),
                "terminal_error_controls": terminal_error_controls,
                "final_selection_diagnostics": final_summary,
                "published_state_history_audit": published_audit,
                "synchronized_driver_call_seconds": call_seconds,
                "completion_wait_seconds": completion_wait_seconds,
                "step_seconds": depth_elapsed,
                "host_history_wait_seconds": host_history_wait_seconds,
                **dense_metrics,
            })
            report["per_depth_frontier_diagnostics"] = depth_frontiers
            if profile_trace_started and (
                    depth_result.status != "published"
                    or attempted_depth >= profile_to_depth):
                jax.profiler.stop_trace()
                profile_trace_started = False
            if not profile_mode:
                _save_report(report, output)
            else:
                print(json.dumps({
                    "profile_depth": attempted_depth,
                    "status": depth_result.status,
                    "seconds": depth_elapsed,
                    "published": sum(current.counts),
                }, sort_keys=True), flush=True)
            if depth_result.status != "published":
                max_solution_depth = current.depth + int(
                    depth_result.status in ("stop", "error", "solved_overflow"))
                solved = extract_solved_records(
                    round_state, max_solution_depth=max_solution_depth,
                    move_count=generators.shape[0])
                status = depth_result.status
                if any(solved.overflow_by_rank) and status != "error":
                    status = "solved_overflow"
                result = BeamSearchResult(
                    current, round_state, status,
                    current.depth - initial_depth, solved)
                break
        if result is None:
            solved = extract_solved_records(
                round_state, max_solution_depth=current.depth,
                move_count=generators.shape[0])
            status = "solved_overflow" if any(solved.overflow_by_rank) else "depth_limit"
            result = BeamSearchResult(
                current, round_state, status,
                current.depth - initial_depth, solved)
        if profile_trace_started:
            jax.profiler.stop_trace()
            profile_trace_started = False
        if profile_mode:
            memory_profile_path = output / "device_memory_profile.pprof"
            try:
                jax.profiler.save_device_memory_profile(str(memory_profile_path))
                memory_profile = {
                    "path": memory_profile_path.name,
                    "size_bytes": memory_profile_path.stat().st_size,
                    "sha256": sha256_file(memory_profile_path),
                }
            except Exception as error:
                memory_profile = {"error": repr(error)}
            trace_files = []
            if capture_xplane and profile_dir.exists():
                for path in sorted(item for item in profile_dir.rglob("*") if item.is_file()):
                    trace_files.append({
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    })
            history_bytes = ranks * wire_capacity * wire_bytes
            saturated_untraced_records = saturated_untraced_profile_records(
                depth_frontiers, beam_count)
            saturated_untraced_depths = [
                depth["attempted_depth"] for depth in saturated_untraced_records]
            warmup_saturated_depths = saturated_untraced_depths[:2]
            measurement_records = saturated_untraced_records[2:5]
            measurement_depths = [
                depth["attempted_depth"] for depth in measurement_records]
            requested_trace_depths = (
                list(range(profile_from_depth, profile_to_depth + 1))
                if capture_xplane else [])
            trace_context_depths = [
                sample["attempted_depth"] for sample in profile_samples
                if sample["trace_captured"]]
            warmup_depths = [
                depth["attempted_depth"] for depth in depth_frontiers
                if capture_xplane and depth["attempted_depth"] < profile_from_depth]
            all_requested_trace_depths_entered_context = (
                all(depth in trace_context_depths for depth in requested_trace_depths)
                if capture_xplane else None)
            report["profile"] = {
                "status": (
                    ("trace_context_complete_pending_xplane_coverage"
                     if all_requested_trace_depths_entered_context else
                     ("trace_context_partial_pending_xplane_coverage"
                      if profile_trace_was_started else "no_trace"))
                    if capture_xplane else "trace_not_requested"),
                "capture_xplane": capture_xplane,
                "dump_full_frontier_history": dump_full_frontier_history,
                "trace_dir": str(profile_dir) if capture_xplane else None,
                "trace_started_at_depth": profile_from_depth if capture_xplane else None,
                "trace_context_stopped_after_depth": (
                    max(trace_context_depths) if trace_context_depths else None),
                "requested_trace_depths": requested_trace_depths,
                "depths_entered_trace_context": trace_context_depths,
                "all_requested_trace_depths_entered_trace_context":
                    all_requested_trace_depths_entered_context,
                "trace_event_coverage_verified": False,
                "trace_event_coverage_status": (
                    "pending_native_xplane_analysis"
                    if capture_xplane else "not_requested"),
                "trace_depth_context_is_not_device_coverage": True,
                "trace_warmup_depths": warmup_depths,
                "trace_warmup_attempts": len(warmup_depths),
                "samples": profile_samples,
                "saturated_untraced_depths": saturated_untraced_depths,
                "saturation_basis": "input_frontier_count",
                "warmup_saturated_input_depths": warmup_saturated_depths,
                "measurement_saturated_input_depths": measurement_depths,
                "untraced_saturated_measurements": [
                    {
                        "attempted_depth": depth["attempted_depth"],
                        "input_frontier_counts": depth["input_frontier_counts"],
                        "input_frontier_count": depth["input_frontier_count"],
                        "ring_count": depth["ring_count"],
                        "logical_score_slots_before_s3":
                            depth["logical_score_slots_before_s3"],
                        "padded_score_slots": depth["padded_score_slots"],
                        "synchronized_driver_call_seconds":
                            depth["synchronized_driver_call_seconds"],
                        "completion_wait_seconds": depth["completion_wait_seconds"],
                        "step_seconds": depth["step_seconds"],
                        "useful_dense_scorer_flops": depth["useful_dense_scorer_flops"],
                        "whole_layer_equivalent_useful_dense_tflops":
                            depth["whole_layer_equivalent_useful_dense_tflops"],
                    }
                    for depth in measurement_records
                ],
                "two_saturated_untraced_depths": len(saturated_untraced_depths) >= 2,
                "three_untraced_saturated_measurements": len(measurement_records) == 3,
                "capture_hooks_disabled": True,
                "per_depth_cpu_frontier_audits_disabled": True,
                "ordinary_history_publication_copy_retained": True,
                "max_history_host_copy_bytes_per_depth": history_bytes,
                "history_wire_format": "packed_uint32" if compact_history else "wide_uint32_soa",
                "history_copy_completion": (
                    "included in each depth timing" if wait_host_history
                    else "deferred until host access or the next publication"
                ),
                "publication_count_and_error_copy_bytes_per_depth": (
                    (ranks + ranks * 128) * np.dtype(np.uint32).itemsize
                    + np.dtype(np.bool_).itemsize),
                "memory_profile_snapshot": memory_profile,
                "device_memory_after": _device_memory_stats(devices),
                "trace_files": trace_files,
                "hbm_peak_interpretation": (
                    "Read peak live HBM from the XProf Memory Viewer for the "
                    "captured trace; the pprof file is a live-buffer snapshot."),
            }
        current.history.wait_for_transfers()
        report["search_seconds"] = time.perf_counter() - search_started
        report["search_step_seconds"] = step_seconds
        report["search_result"] = {
            "status": result.status,
            "depths_completed": result.depths_completed,
            "published_depth": result.published.depth,
            "published_counts": list(result.published.counts),
            "pool_next_epoch": pool.next_epoch,
            "pool_snapshot": pool.snapshot(),
            "solved_attempted_by_rank": list(result.solved.attempted_by_rank),
            "solved_overflow_by_rank": list(result.solved.overflow_by_rank),
            "number_of_solved_records": len(result.solved.hits),
        }
        report["compact_frontier_history_sample"] = (
            compact_published_history_sample(
                current, initial_state=task.initial_state, puzzle=puzzle)
            if profile_mode else None
        )
        replayed_solutions = replay_sharded_search_result(
            result, task.initial_state, puzzle.moves, puzzle.solved)
        replay_reports = []
        for solution in replayed_solutions:
            path, replay = solution.path, solution.replay
            replay_reports.append({
                "rank": path.hit.rank,
                "solved_depth": path.hit.depth,
                "parent_index": path.hit.parent.parent_idx,
                "move_ids": list(path.moves),
                "move_names": [puzzle.move_names[index] for index in path.moves],
                "replay_reached_goal": replay.reached_goal,
                "replay_final_state_sha256": hashlib.sha256(
                    np.asarray(replay.final_state, np.uint8).tobytes()).hexdigest(),
            })
        report["replay"] = {
            "path_count": len(replay_reports),
            "all_paths_reach_goal": bool(replay_reports) and all(
                item["replay_reached_goal"] for item in replay_reports),
            "paths": replay_reports,
        }
        if not report["replay"]["all_paths_reach_goal"] and not (
                profile_mode and result.status == "depth_limit"):
            raise AssertionError("the TPU-published trained-model path did not replay bytewise")
        if any(state != "Free" for _, state in pool.snapshot()):
            raise AssertionError(f"candidate pool did not drain: {pool.snapshot()}")
        report["status"] = (
            "complete" if report["replay"]["all_paths_reach_goal"]
            else ("profile_execution_complete"
                  if profile_mode and report["profile"][
                      "two_saturated_untraced_depths"] and report["profile"][
                      "three_untraced_saturated_measurements"] and not capture_xplane
                  else "profile_execution_complete_pending_trace_coverage"
                  if profile_mode and report["profile"][
                      "two_saturated_untraced_depths"] and report["profile"][
                      "three_untraced_saturated_measurements"] and report["profile"][
                      "all_requested_trace_depths_entered_trace_context"]
                  else "profile_incomplete"))
        report["exact_replay"] = bool(report["replay"]["all_paths_reach_goal"])
        _save_report(report, output)
        return report
    except BaseException as error:
        if profile_trace_started:
            try:
                jax.profiler.stop_trace()
            except Exception:
                pass
            profile_trace_started = False
        report["status"] = "failed"
        report["error"] = repr(error)
        report["traceback"] = traceback.format_exc()
        _save_report(report, output)
        raise


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--artgor-source", required=True, type=Path)
    parser.add_argument("--donor-source", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial-state-id", type=int, default=36)
    parser.add_argument("--solution-depth", type=int, default=2)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--beam-count", type=int, default=1000)
    parser.add_argument("--diagnostic-parents", type=int, default=1024)
    parser.add_argument(
        "--scorer-only", action="store_true",
        help="time synchronized warm scorer calls on --diagnostic-parents legal states",
    )
    parser.add_argument(
        "--scorer-precision", choices=("bf16", "cuda_fp16_reference"), default="bf16",
        help="arithmetic policy for --scorer-only (default: bf16)",
    )
    parser.add_argument(
        "--scorer-frontier", type=Path,
        help="reuse the CUDA calibration frontier in scorer-only mode (160 bytes per parent)",
    )
    parser.add_argument(
        "--dump-scorer-keys", action="store_true",
        help="write scorer_keys.u32le under --output after scorer-only timing",
    )
    parser.add_argument(
        "--native-scorer-keys", type=Path,
        help="compare CUDA uint32 keys with their sibling JSON using --scorer-frontier",
    )
    parser.add_argument(
        "--native-scorer-probe-receipt", type=Path,
        help="check the CUDA key dump's prepared probe checkpoint and move order",
    )
    parser.add_argument(
        "--native-cuda-driver-max-sm-clock-mhz", type=int,
        help="nvidia-smi clocks.max.sm recorded on the GPU used for --native-scorer-keys",
    )
    parser.add_argument(
        "--paired-frontier", type=Path,
        help="repeat a full depth from a shared rank-major uint8 frontier (160 bytes per parent)",
    )
    parser.add_argument(
        "--paired-kaggle-report", type=Path,
        help="evaluate the K=1048576 2x target against this measured same-frontier Kaggle JSON",
    )
    parser.add_argument(
        "--paired-torch-tpu-report", type=Path,
        help="compare the K=1048576 depth with this native TorchTPU baseline JSON",
    )
    parser.add_argument("--paired-repetitions", type=int, default=3)
    parser.add_argument(
        "--paired-compiled-memory", action="store_true",
        help="report estimates from production executables loaded during paired depth calls",
    )
    parser.add_argument(
        "--wide-history", action="store_true",
        help="force the wide device history ABI for paired measurement",
    )
    parser.add_argument("--diagnostic-top-k", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0x555E4)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--donor-head", default="7a64b79524ec0a81d7fa8c08bf0082639a9a8a40")
    parser.add_argument("--source-bundle-sha256", default="unknown")
    parser.add_argument("--capture-first-ring-only", action="store_true")
    parser.add_argument("--scramble-depth", type=int, default=0)
    parser.add_argument("--scramble-seed", type=int)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--capture-xplane", action="store_true")
    parser.add_argument(
        "--wait-host-history", action="store_true",
        help="include host backpointer transfer completion in ordinary depth timing",
    )
    parser.add_argument("--dump-full-frontier-history", action="store_true")
    parser.add_argument("--profile-from-depth", type=int, default=1)
    parser.add_argument("--profile-to-depth", type=int)
    parser.add_argument("--parents-per-slot", type=int)
    parser.add_argument(
        "--sparse-s2", action="store_true",
        help="use the per-parent Hash128 plus per-move deltas in immediate S2",
    )
    parser.add_argument("--final-materialize-chunk-candidates", type=int, default=128)
    parser.add_argument(
        "--final-birth-placement", action=argparse.BooleanOptionalAction, default=None,
        help="keep selected children on their parent rank and send only the surplus (default)",
    )
    parser.add_argument(
        "--rings-per-consume", type=int, choices=range(1, 17), default=1,
        help="group this many logical rings for scoring, S2 and S3-S5 consumption",
    )
    parser.add_argument(
        "--capture-ring-controls", action="store_true",
        help="capture small producer controls per ring; invalidates profile timing",
    )
    parser.add_argument(
        "--pressure-only-s3", action="store_true",
        help="use the long S5 period only for explicit S3 pressure diagnostics",
    )
    args = parser.parse_args(argv)
    if args.paired_kaggle_report is not None and args.paired_frontier is None:
        parser.error("--paired-kaggle-report requires --paired-frontier")
    if args.paired_torch_tpu_report is not None and args.paired_frontier is None:
        parser.error("--paired-torch-tpu-report requires --paired-frontier")
    if args.paired_compiled_memory and args.paired_frontier is None:
        parser.error("--paired-compiled-memory requires --paired-frontier")
    if args.native_cuda_driver_max_sm_clock_mhz is not None and (
            args.native_scorer_keys is None or args.native_cuda_driver_max_sm_clock_mhz <= 0):
        parser.error("--native-cuda-driver-max-sm-clock-mhz must be positive and requires --native-scorer-keys")
    if args.scorer_only:
        if args.paired_frontier is not None:
            parser.error("--paired-frontier requires the full search")
        if args.final_birth_placement:
            parser.error("--final-birth-placement requires the full search")
        if args.sparse_s2:
            parser.error("--sparse-s2 requires the full search")
        report = run_isolated_scorer_profile(
            dataset=args.dataset, artgor_source=args.artgor_source, checkpoint=args.checkpoint,
            output=args.output, parents=args.diagnostic_parents, seed=args.seed,
            scorer_frontier=args.scorer_frontier, dump_scorer_keys=args.dump_scorer_keys,
            native_scorer_keys=args.native_scorer_keys,
            native_scorer_probe_receipt=args.native_scorer_probe_receipt,
            cuda_driver_max_sm_clock_mhz=args.native_cuda_driver_max_sm_clock_mhz,
            diagnostic_top_k=args.diagnostic_top_k, scorer_precision=args.scorer_precision)
        print(json.dumps({
            "status": report["status"],
            "isolated_tpu_scorer": report["isolated_tpu_scorer"],
        }, sort_keys=True), flush=True)
        return
    if args.scorer_frontier is not None:
        parser.error("--scorer-frontier requires --scorer-only")
    if args.scorer_precision != "bf16":
        parser.error("--scorer-precision cuda_fp16_reference requires --scorer-only")
    if args.dump_scorer_keys:
        parser.error("--dump-scorer-keys requires --scorer-only")
    if args.native_scorer_keys is not None or args.native_scorer_probe_receipt is not None:
        parser.error("native scorer comparison requires --scorer-only")
    if args.donor_source is None and args.paired_frontier is None:
        parser.error("--donor-source is required for the numeric diagnostic")
    report = run_gate(
        dataset=args.dataset,
        artgor_source=args.artgor_source,
        donor_source=args.donor_source,
        checkpoint=args.checkpoint,
        output=args.output,
        initial_state_id=args.initial_state_id,
        solution_depth=args.solution_depth,
        max_depth=args.max_depth,
        beam_count=args.beam_count,
        diagnostic_parents=args.diagnostic_parents,
        diagnostic_top_k=args.diagnostic_top_k,
        seed=args.seed,
        torch_threads=args.torch_threads,
        source_head=args.source_head,
        donor_head=args.donor_head,
        source_bundle_sha256=args.source_bundle_sha256,
        capture_first_ring_only=args.capture_first_ring_only,
        scramble_depth=args.scramble_depth,
        scramble_seed=args.scramble_seed,
        profile_dir=args.profile_dir,
        profile_from_depth=args.profile_from_depth,
        profile_to_depth=args.profile_to_depth,
        parents_per_slot=args.parents_per_slot,
        final_chunk_width=args.final_materialize_chunk_candidates,
        final_birth_placement=args.final_birth_placement is not False,
        pressure_only_s3=args.pressure_only_s3,
        capture_xplane=args.capture_xplane,
        capture_ring_controls=args.capture_ring_controls,
        rings_per_consume=args.rings_per_consume,
        dump_full_frontier_history=(
            True if args.dump_full_frontier_history else None),
        paired_frontier=args.paired_frontier,
        paired_kaggle_report=args.paired_kaggle_report,
        paired_torch_tpu_report=args.paired_torch_tpu_report,
        paired_repetitions=args.paired_repetitions,
        paired_compiled_memory=args.paired_compiled_memory,
        sparse_s2=args.sparse_s2,
        wide_history=args.wide_history,
        wait_host_history=args.wait_host_history,
    )
    print(json.dumps({
        "status": report["status"],
        "exact_replay": report["exact_replay"],
        "search_result": report.get("search_result"),
        "replay": report.get("replay"),
        "paired_full_depth": report.get("paired_full_depth"),
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
