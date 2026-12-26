"""Physical four-rank donor depth through exact flush and publication.

The deterministic external scorer matches the donor-default CPU oracle. This
gate runs the full frontier ring/S3 path, forced final threshold flush,
final top-k selection, parent/move materialization, history publication, and
CPU state/hash oracle on TPU. It is not a trained-model search.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import beam_candidate_donor_default_physical_gate as donor_gate
from benchmarks.beam_external_scorer_donor_default_physical_gate import (
    _synthetic_external_score_ring,
)
from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
from tpu_beam_search.beam_depth_driver import (
    initialize_candidate_round_state,
    make_sharded_search_calls,
    run_sharded_beam_depth,
)
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_publication import PublishedBeamDepth
from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs
from tpu_beam_search.beam_history import RankHistoryStore
from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _save(report, output):
    filename = (
        "beam_one_depth_external_scorer_physical_gate.json"
        if report.get("depths_requested", 1) == 1
        else "beam_multidepth_external_scorer_physical_gate.json")
    path = output / filename
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8")
    temporary.replace(path)


def _lane_zero_json(value, label):
    """Copy only a uint32 control array's lane zero into a JSON-safe value."""
    if (not hasattr(value, "shape") or len(value.shape) < 2
            or value.shape[-1] != 128
            or np.dtype(value.dtype) != np.dtype(np.uint32)):
        raise ValueError(f"{label} must be a uint32 control array ending in 128 lanes")
    return np.asarray(jax.device_get(value[..., 0])).tolist()


class DiagnosticCandidateOuterRingPool(CandidateOuterRingPool):
    """Retain small per-ring controls for failure localization after drain."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diagnostics = {}

    def publish_ready(self, *, epoch, ring):
        self.diagnostics[epoch] = {"producer_error": ring.error}
        return super().publish_ready(epoch=epoch, ring=ring)

    def release_after_consumer(self, *, epoch, completion):
        state, jobs = completion
        fields = self.diagnostics.setdefault(epoch, {})
        fields.update({
            "round_error": state.error,
            "round_stop": state.stop,
            "stream_controls": state.streams.controls,
            "stream_epoch": state.streams.epoch,
            "threshold_a": state.streams.threshold_a,
            "threshold_b": state.streams.threshold_b,
            "threshold_active": state.streams.threshold_active,
            "s4_jobs": jobs,
        })
        return super().release_after_consumer(epoch=epoch, completion=completion)


def _ring_diagnostics_json(pool):
    reports = []
    for epoch, fields in sorted(pool.diagnostics.items()):
        item = {"epoch": int(epoch)}
        for name, value in sorted(fields.items()):
            item[name] = _lane_zero_json(value, f"ring {epoch} {name}")
        controls = item.get("stream_controls")
        if controls is not None:
            item["fatal_s4_shards"] = [
                [rank, shard]
                for rank, shards in enumerate(controls)
                for shard, rows in enumerate(shards)
                if len(rows) > 7 and rows[7] != 0
            ]
        reports.append(item)
    return reports


def _rank_local_frontiers(frontier, mesh):
    shards = {(shard.device.process_index, shard.device.id): shard.data[0]
              for shard in frontier.addressable_shards}
    devices = tuple(np.asarray(mesh.devices, dtype=object).reshape(-1))
    device_keys = tuple((device.process_index, device.id) for device in devices)
    if len(devices) != mesh.size or set(shards) != set(device_keys):
        raise AssertionError("frontier is not sharded one-to-one on the TPU mesh")
    return tuple(shards[key] for key in device_keys)


def _hash_shard(hash_words, *, shard_count=None):
    """CPU mirror of the independent Hash128 shard salt and modulo."""
    mask = (1 << 64) - 1
    lo = int(hash_words[0]) | (int(hash_words[1]) << 32)
    hi = int(hash_words[2]) | (int(hash_words[3]) << 32)
    rotated_hi = ((hi & 0xffffffff) << 32) | (hi >> 32)
    added = (hi + 0x9e3779b97f4a7c15) & mask
    mixed = donor_gate._mix64(
        lo ^ rotated_hi ^ 0x13198a2e03707344 ^ donor_gate._mix64(added))
    return mixed % (donor_gate.SHARD_COUNT if shard_count is None else shard_count)


def _cpu_deduplicate_final_records(candidates, *, rank_count=donor_gate.RANKS):
    """Mirror final A/B winner choice by owner, shard, and Hash128."""
    by_owner_shard = {}
    for owner, owner_records in enumerate(candidates):
        for position, record in enumerate(owner_records):
            record = tuple(map(int, record))
            hash_words = record[:4]
            parent_index = record[4] | (record[5] << 32)
            score_key, route = record[6], record[7]
            route_owner = (route >> 8) & 0xff
            if route_owner != owner or route_owner != donor_gate._owner(hash_words, rank_count):
                raise AssertionError(f"CPU candidate owner mismatch: {record}")
            shard = _hash_shard(hash_words)
            key = (owner, shard, hash_words)
            candidate = (record, position)
            prior = by_owner_shard.get(key)
            winner_order = (score_key, parent_index, route, position)
            if prior is None or winner_order < prior[0]:
                by_owner_shard[key] = (winner_order, candidate)
    return by_owner_shard


def _cpu_select_unique_final_records(candidates, *, expected_total, rank_count=donor_gate.RANKS):
    """Mirror final A/B dedup, CUDA Hash128 order, threshold cap, and routing."""
    if type(expected_total) is not int or expected_total < 1:
        raise ValueError("expected_total must be a positive integer")
    by_owner_shard = _cpu_deduplicate_final_records(candidates, rank_count=rank_count)

    unique = [value[1][0] for value in by_owner_shard.values()]
    scores = sorted(record[6] for record in unique)
    if len(scores) < expected_total:
        raise AssertionError(
            f"CPU final set has {len(scores)} unique records, "
            f"less than requested {expected_total}")
    threshold = scores[expected_total - 1]
    less_by_rank = [0] * rank_count
    equal_by_rank = [0] * rank_count
    less, equal = [], []
    by_owner_shard_group = {}
    for (owner, shard, _), (_, candidate) in by_owner_shard.items():
        by_owner_shard_group.setdefault((owner, shard), []).append(candidate)
    for owner in range(rank_count):
        for shard in range(donor_gate.SHARD_COUNT):
            group = by_owner_shard_group.get((owner, shard), [])
            # CUDA Stream4 emits each clean survivor shard in Hash128 order;
            # final less/equal scans preserve that traversal. Hash128 compares
            # the high 64-bit word before the low 64-bit word.
            group.sort(key=lambda item: (
                item[0][2] | (item[0][3] << 32),
                item[0][0] | (item[0][1] << 32)))
            for record, position in group:
                if record[6] < threshold:
                    less.append((record, position))
                    less_by_rank[owner] += 1
                elif record[6] == threshold:
                    equal.append((record, position))
                    equal_by_rank[owner] += 1

    if len(less) > expected_total or len(equal) < expected_total - len(less):
        raise AssertionError(
            f"CPU threshold partition cannot fill K={expected_total}: "
            f"less/equal={len(less)}/{len(equal)}")
    selected = less + equal[:expected_total - len(less)]
    boundaries = [
        (rank * expected_total + rank_count - 1) // rank_count
        for rank in range(rank_count + 1)
    ]
    by_destination = [[] for _ in range(rank_count)]
    cross_owner_routes = 0
    for ordinal, (record, _) in enumerate(selected):
        destination = next(
            rank for rank in range(rank_count)
            if boundaries[rank] <= ordinal < boundaries[rank + 1])
        if ((record[7] >> 8) & 0xff) != destination:
            cross_owner_routes += 1
        by_destination[destination].append((record, ordinal))
    return {
        "by_destination": by_destination,
        "less_by_rank": less_by_rank,
        "equal_by_rank": equal_by_rank,
        "pre_cap_unique_records": len(by_owner_shard),
        "expected_threshold": threshold,
        "selected_below_threshold": len(less),
        "selected_at_threshold": len(selected) - len(less),
        "cross_owner_routes": cross_owner_routes,
        "boundaries": boundaries,
    }


def _cpu_selected_by_destination(problem, *, threshold=None,
                                 expected_total=donor_gate.BEAM_COUNT):
    """Build the exact CPU top-k oracle from the current parent frontier."""
    parent_score_counts = {}
    for rank, count in enumerate(problem.rank_counts):
        for parent_index in range(count):
            score = donor_gate._decode_parent_id(
                problem.frontier[rank, parent_index])
            parent_score_counts[score] = parent_score_counts.get(score, 0) + 1
    parent_scores = sorted(parent_score_counts)
    if not parent_scores:
        raise AssertionError("CPU publication oracle received an empty frontier")
    raw_prefix = 0
    estimated_index = len(parent_scores) - 1
    for index, score in enumerate(parent_scores):
        raw_prefix += parent_score_counts[score] * donor_gate.MOVE_COUNT
        if raw_prefix >= expected_total:
            estimated_index = index
            break

    def unique_count(score_limit):
        records = donor_gate._cpu_expected_final_records(problem, score_limit)
        return len(_cpu_deduplicate_final_records(records))

    if unique_count(parent_scores[estimated_index]) >= expected_total:
        low, high = 0, estimated_index
    else:
        if estimated_index == len(parent_scores) - 1:
            raise AssertionError(
                "CPU frontier cannot fill the requested beam with unique records")
        low, high = estimated_index + 1, len(parent_scores) - 1
    while low < high:
        middle = (low + high) // 2
        if unique_count(parent_scores[middle]) >= expected_total:
            high = middle
        else:
            low = middle + 1
    exact_threshold = parent_scores[low]
    candidates = donor_gate._cpu_expected_final_records(problem, exact_threshold)
    selection = _cpu_select_unique_final_records(
        candidates, expected_total=expected_total)
    if selection["expected_threshold"] != exact_threshold:
        raise AssertionError(
            f"CPU threshold search produced {exact_threshold}, while final "
            f"unique score order gives {selection['expected_threshold']}")
    if threshold is not None and threshold != exact_threshold:
        raise AssertionError(
            f"CPU exact threshold changed: expected {exact_threshold}, got {threshold}")
    return selection


def _cpu_frontier_for_selection(problem, selection):
    """Materialize the CPU oracle's selected layer for the next depth oracle."""
    frontier = np.zeros(
        (donor_gate.RANKS, donor_gate.FRONTIER_CAPACITY, donor_gate.STATE_WIDTH),
        dtype=np.uint8)
    counts = tuple(len(rows) for rows in selection["by_destination"])
    if any(count > donor_gate.FRONTIER_CAPACITY for count in counts):
        raise AssertionError("CPU publication exceeds configured frontier capacity")
    for destination, rows in enumerate(selection["by_destination"]):
        for target, (record, _) in enumerate(rows):
            source = (record[7] >> 16) & 0xff
            move = record[7] & 0xff
            parent_index = record[4] | (record[5] << 32)
            if source >= donor_gate.RANKS or move >= donor_gate.MOVE_COUNT:
                raise AssertionError("CPU final record has an invalid route")
            if parent_index >= problem.rank_counts[source]:
                raise AssertionError("CPU final record parent is outside its rank frontier")
            parent = problem.frontier[source, parent_index]
            frontier[destination, target] = parent[problem.generators[move]]
    return frontier, counts


def _verify_publication(result, problem, *, layer=0, root_problem=None):
    published = result.published
    expected_depth = layer + 1
    if not isinstance(published, PublishedBeamDepth) or published.depth != expected_depth:
        raise AssertionError(
            f"the physical search did not publish depth {expected_depth}")
    expected_total = donor_gate.BEAM_COUNT
    if len(published.counts) != donor_gate.RANKS or sum(published.counts) != expected_total:
        raise AssertionError(f"published counts do not sum to requested beam: {published.counts}")
    if len(published.history._layers) != donor_gate.RANKS or any(
            len(layers) != expected_depth for layers in published.history._layers):
        raise AssertionError(
            f"history publication did not add exactly {expected_depth} rank layers")

    # This is the threshold captured after forced request-2 finalization.
    # The depth driver's persistent round state intentionally remains the
    # pre-finalization state and cannot serve as the request-2 oracle.
    if result.final_outputs is None:
        raise AssertionError("final publication omitted exact-flush diagnostics")
    thresholds = np.asarray(result.final_outputs.exact_threshold).tolist()
    selection = _cpu_selected_by_destination(problem)
    threshold = selection["expected_threshold"]
    if thresholds != [threshold] * donor_gate.RANKS:
        raise AssertionError(
            f"expected exact request-2 threshold {threshold}, got {thresholds}")
    errors = np.asarray(result.round_state.error)[:, 0, 0].tolist()
    stops = np.asarray(result.round_state.stop)[:, 0, 0].tolist()
    if any(errors) or any(stops):
        raise AssertionError(f"depth terminal controls are nonzero: {errors}/{stops}")
    if published.counts != tuple(map(len, selection["by_destination"])):
        raise AssertionError(
            f"balanced final counts differ from CPU oracle: "
            f"{published.counts} vs {tuple(map(len, selection['by_destination']))}")
    phase_counts = np.asarray(result.final_outputs.selection_counts)
    observed_less = phase_counts[0, :donor_gate.RANKS].astype(np.uint64).tolist()
    observed_equal = phase_counts[1, :donor_gate.RANKS].astype(np.uint64).tolist()
    if observed_less != selection["less_by_rank"]:
        raise AssertionError(
            f"rank-major less counts differ from CPU oracle: "
            f"{observed_less} vs {selection['less_by_rank']}")
    if observed_equal != selection["equal_by_rank"]:
        raise AssertionError(
            f"rank-major equal counts differ from CPU oracle: "
            f"{observed_equal} vs {selection['equal_by_rank']}")
    for name in ("materialization_error", "response_error", "history_error",
                 "selection_error", "delivery_error", "prior_error", "flush_error"):
        if np.any(np.asarray(getattr(result.final_outputs, name))):
            raise AssertionError(f"final-stage {name} is nonzero")
    per_rank_target = expected_total // donor_gate.RANKS
    if expected_total % donor_gate.RANKS:
        raise AssertionError("physical benchmark requires evenly divisible beam width")
    if np.asarray(result.final_outputs.target_counts).tolist() != [per_rank_target] * donor_gate.RANKS:
        raise AssertionError("final destination counts differ from balanced CPU oracle")
    for name in ("response_control", "history_control"):
        controls = np.asarray(getattr(result.final_outputs, name))
        if (controls.shape[0] != donor_gate.RANKS
                or controls[:, 0, 0].tolist() != [per_rank_target] * donor_gate.RANKS
                or np.any(controls[:, 1, 0])):
            raise AssertionError(f"final {name} counts/error differ from the exact target")

    selected_scores = []
    output_hashes = set()
    expected_keys = set()
    cross_owner_routes = 0
    history_replay_count = 0
    for rank, count in enumerate(published.counts):
        rows = np.asarray(published.frontiers[rank])
        if rows.shape != (donor_gate.FRONTIER_CAPACITY, donor_gate.STATE_WIDTH):
            raise AssertionError(f"rank {rank} frontier shape changed: {rows.shape}")
        expected_rows = selection["by_destination"][rank]
        if len(expected_rows) != count:
            raise AssertionError(f"CPU destination {rank} has the wrong target count")
        for target, (record, global_ordinal) in enumerate(expected_rows):
            entry = published.history.read_entry(rank, layer, target)
            route = int(entry.route_packed)
            source = route >> 16
            owner = (route >> 8) & 0xff
            move = route & 0xff
            parent_index = int(entry.parent_idx)
            expected_parent = record[4] | (record[5] << 32)
            source_count = (problem.rank_counts[source]
                            if source < donor_gate.RANKS else None)
            if (source >= donor_gate.RANKS or owner >= donor_gate.RANKS
                    or move >= donor_gate.MOVE_COUNT
                    or parent_index >= source_count
                    or parent_index != expected_parent or route != record[7]):
                first = max(0, target - 2)
                last = min(count, target + 3)
                actual_neighbors = [
                    (index, (neighbor := published.history.read_entry(rank, layer, index)).parent_idx,
                     neighbor.route_packed)
                    for index in range(first, last)
                ]
                expected_neighbors = [
                    (index,
                     expected_rows[index][0][4] | (expected_rows[index][0][5] << 32),
                     expected_rows[index][0][7])
                    for index in range(first, last)
                ]
                raise AssertionError(
                    f"invalid published route: rank={rank} target={target} "
                    f"global_ordinal={global_ordinal} entry={entry} "
                    f"expected_parent={expected_parent} "
                    f"expected_route=0x{record[7]:08x} "
                    f"parent_in_range={source_count is not None and parent_index < source_count} "
                    f"actual_neighbors={actual_neighbors} "
                    f"expected_neighbors={expected_neighbors}")
            if owner != donor_gate._owner(record[:4]):
                raise AssertionError(f"history changed the original S3 owner: {entry}")
            cross_owner_routes += int(owner != rank)
            parent = problem.frontier[source, parent_index]
            score_key = donor_gate._decode_parent_id(parent)
            child = parent[problem.generators[move]]
            hash_words = tuple(map(int, donor_gate._hash_state(child, problem.zobrist)))
            key = hash_words + (parent_index, score_key, route)
            expected_key = tuple(record[:4]) + (expected_parent, record[6], record[7])
            if key != expected_key:
                raise AssertionError(
                    f"history/materialized record differs from CPU ordinal "
                    f"{global_ordinal}: {key} vs {expected_key}")
            if score_key > threshold:
                raise AssertionError(f"published score exceeded exact threshold: {score_key}")
            expected_keys.add(expected_key)
            selected_scores.append(score_key)
            if hash_words in output_hashes:
                raise AssertionError(f"duplicate final hash was published: {hash_words}")
            output_hashes.add(hash_words)

            actual = rows[target]
            if not np.array_equal(actual[:donor_gate.LOGICAL_STATE_WIDTH],
                                  child[:donor_gate.LOGICAL_STATE_WIDTH]):
                mismatch = np.flatnonzero(
                    actual[:donor_gate.LOGICAL_STATE_WIDTH]
                    != child[:donor_gate.LOGICAL_STATE_WIDTH])
                actual_hash = tuple(map(int, donor_gate._hash_state(actual, problem.zobrist)))
                expected_hash = tuple(map(int, donor_gate._hash_state(child, problem.zobrist)))
                raise AssertionError(
                    f"materialized child state mismatch at {rank}:{target}; "
                    f"source={source} owner={owner} move={move} "
                    f"parent={parent_index} route=0x{route:08x} "
                    f"record_hash={tuple(map(int, record[:4]))} "
                    f"actual_hash={actual_hash} expected_hash={expected_hash} "
                    f"first_mismatch_indices={mismatch[:32].tolist()} "
                    f"actual_prefix={actual[:32].astype(int).tolist()} "
                    f"expected_prefix={child[:32].astype(int).tolist()} "
                    f"generator_prefix={problem.generators[move, :32].tolist()} "
                    f"parent_prefix={parent[:32].astype(int).tolist()}")
            if np.any(actual[donor_gate.LOGICAL_STATE_WIDTH:]):
                raise AssertionError(f"nonzero published padding at {rank}:{target}")
            if layer == 1:
                if root_problem is None:
                    raise AssertionError("two-depth history replay requires the root frontier")
                from tpu_beam_search.beam_history import reconstruct_history
                from tpu_beam_search.beam_solution import replay_move_sequence

                path = reconstruct_history(
                    entry, depth=2, world_size=donor_gate.RANKS,
                    move_count=donor_gate.MOVE_COUNT,
                    read_entry=published.history.read_entry)
                previous = published.history.read_entry(source, 0, parent_index)
                root_rank = previous.route_packed >> 16
                root_index = previous.parent_idx
                if (root_rank >= donor_gate.RANKS
                        or root_index >= root_problem.rank_counts[root_rank]
                        or path.parent_indices != (root_index, parent_index)):
                    raise AssertionError("published history chain does not reach a valid root parent")
                replay = replay_move_sequence(
                    root_problem.frontier[root_rank, root_index],
                    problem.generators, path.moves, child)
                if not replay.reached_goal:
                    raise AssertionError("two-depth history replay differs from the published frontier")
                history_replay_count += 1
    if len(expected_keys) != expected_total or len(output_hashes) != expected_total:
        raise AssertionError("CPU or physical final set is not exactly the requested unique beam")
    if cross_owner_routes != selection["cross_owner_routes"] or not cross_owner_routes:
        raise AssertionError("history did not preserve cross-owner routes to balanced destinations")
    return {
        "cpu_exact": True,
        "published_counts": list(published.counts),
        "published_total": sum(published.counts),
        "pre_cap_unique_records": selection["pre_cap_unique_records"],
        "expected_threshold": threshold,
        "selected_below_threshold": sum(score < threshold for score in selected_scores),
        "selected_at_threshold": sum(score == threshold for score in selected_scores),
        "unique_published_hashes": len(output_hashes),
        "rank_less_counts": selection["less_by_rank"],
        "rank_equal_counts": selection["equal_by_rank"],
        "balanced_boundaries": selection["boundaries"],
        "cross_owner_history_routes": cross_owner_routes,
        "published_padding_zero": True,
        "history_layers_per_rank": [len(layers) for layers in published.history._layers],
        "history_replay_states": history_replay_count,
    }, selection


def run_gate(output, *, source_head="unknown", donor_head="unknown",
             source_bundle_sha256="unknown", depths=1):
    if type(depths) is not int or depths < 1:
        raise ValueError("depths must be a positive integer")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    capacity_plan = make_stream3_capacity_plan(
        rank_count=donor_gate.RANKS,
        candidate_capacity=donor_gate.CANDIDATE_CAPACITY,
        max_live_candidates=donor_gate.RING_CANDIDATE_COUNT,
        receive_capacity=donor_gate.RECEIVE_CAPACITY,
        bank_capacity=donor_gate.BANK_CAPACITY,
        resident_reserve=donor_gate.RESIDENT_RESERVE,
    )
    report = {
        "status": "running",
        "exact": False,
        "depths_requested": depths,
        "depths_completed": 0,
        "source_head": source_head,
        "donor_head": donor_head,
        "source_bundle_sha256": source_bundle_sha256,
        "scope": (
            "four physical TPU v5e devices; 64 A/B shards per rank; donor-default "
            "256-parent ring; 20 ring epochs; external deterministic score_ring; "
            "exact final request-2 flush, top-1000 selection, materialization, "
            "and atomic frontier/history publication for consecutive depths; "
            "no trained-model claims"),
        "versions": {
            "jax": jax.__version__,
            "jaxlib": _version("jaxlib"),
            "libtpu": _version("libtpu"),
        },
        "geometry": {
            "ranks": donor_gate.RANKS,
            "logical_shards_per_rank": donor_gate.SHARD_COUNT,
            "parents_per_slot": donor_gate.PARENTS_PER_SLOT,
            "slot_count": donor_gate.SLOT_COUNT,
            "ring_count": donor_gate.RING_COUNT,
            "ring_epochs": donor_gate.RING_EPOCHS,
            "last_ring_parents_per_rank": 33,
            "frontier_count_per_rank": donor_gate.FRONTIER_COUNT,
            "live_candidates_total": (
                donor_gate.RANKS * donor_gate.FRONTIER_COUNT * donor_gate.MOVE_COUNT),
            "padded_candidates_scanned_total": (
                donor_gate.RANKS * donor_gate.RING_EPOCHS
                * donor_gate.CANDIDATE_CAPACITY),
            "requested_beam": donor_gate.BEAM_COUNT,
            "state_len": donor_gate.LOGICAL_STATE_WIDTH,
            "state_storage_width": donor_gate.STATE_WIDTH,
        },
        "stream3_capacity_plan": {
            "candidate_capacity_padded": capacity_plan.candidate_capacity,
            "max_live_local_candidates": capacity_plan.max_live_candidates,
            "aggregate_receive_capacity": capacity_plan.receive_capacity,
            "required_one_bank_reservation": capacity_plan.required_capacity,
            "bank_capacity": capacity_plan.bank_capacity,
            "resident_reserve": capacity_plan.resident_reserve,
            "free_after_reservation": capacity_plan.free_after_reservation,
            "free_after_resident_reserve": capacity_plan.free_after_resident_reserve,
        },
    }
    _save(report, output)
    try:
        devices = jax.devices()
        if len(devices) != donor_gate.RANKS or any(device.platform != "tpu" for device in devices):
            raise RuntimeError("requires exactly four physical TPU v5e devices")
        report["devices"] = [
            {"id": device.id, "kind": device.device_kind,
             "process_index": device.process_index}
            for device in devices
        ]
        mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
        P = jax.sharding.PartitionSpec
        replicated = jax.sharding.NamedSharding(mesh, P())
        frontier_sharding = jax.sharding.NamedSharding(mesh, P("core", None, None))

        problem = donor_gate._build_problem()
        frontier = jax.device_put(problem.frontier, frontier_sharding)
        current = PublishedBeamDepth(
            0, _rank_local_frontiers(frontier, mesh), problem.rank_counts,
            RankHistoryStore(world_size=donor_gate.RANKS))
        weights = jax.device_put(problem.scores, replicated)
        generators = jax.device_put(problem.generators, replicated)
        central = jax.device_put(problem.central, replicated)
        zobrist = jax.device_put(problem.zobrist, replicated)
        beam_np = np.zeros((2, 128), np.uint32)
        beam_np[0, 0] = np.uint32(donor_gate.BEAM_COUNT)
        beam = jax.device_put(beam_np, replicated)
        force = jax.device_put(np.asarray([0], np.uint32), replicated)
        neutral_np = np.zeros((8, donor_gate.CANDIDATE_CAPACITY), np.uint32)
        neutral_np[6, :] = np.uint32(0xffffffff)
        neutral = jax.device_put(neutral_np, replicated)

        calls = make_sharded_search_calls(
            mesh,
            final_birth_placement=False,  # This fixture compares owner-ordered delivery.
            bins=donor_gate.BINS,
            period=donor_gate.S5_PERIOD,
            clean_ready_threshold=4096,
            dirty_trigger=1,
            stop_on_found=False,
            candidate_capacity=donor_gate.CANDIDATE_CAPACITY,
            bank_capacity=donor_gate.BANK_CAPACITY,
            resident_reserve=donor_gate.RESIDENT_RESERVE,
            max_beam_count=donor_gate.BEAM_COUNT,
            parents_per_slot=donor_gate.PARENTS_PER_SLOT,
            slot_count=donor_gate.SLOT_COUNT,
            move_count=donor_gate.MOVE_COUNT,
            state_len=donor_gate.LOGICAL_STATE_WIDTH,
            weights_example=weights,
            score_ring=_synthetic_external_score_ring,
            receive_capacity=donor_gate.RECEIVE_CAPACITY,
            interpret=False,
        )
        state_specs = candidate_round_state_specs()
        state_sharding = jax.tree.map(
            lambda spec: jax.sharding.NamedSharding(mesh, spec), state_specs)
        round_state = initialize_candidate_round_state(
            donor_gate._empty_round_state())
        round_state = jax.device_put(round_state, state_sharding)

        capacity = donor_gate.FRONTIER_CAPACITY
        materialization = FinalMaterializationState(
            jnp.zeros((donor_gate.RANKS, capacity, donor_gate.STATE_WIDTH), jnp.uint8),
            jnp.zeros((donor_gate.RANKS, capacity // 128, 5, 128), jnp.uint32),
            jnp.zeros((donor_gate.RANKS, 1, capacity), jnp.uint32),
            jnp.zeros((donor_gate.RANKS, 2, 128), jnp.uint32),
            jnp.zeros((donor_gate.RANKS, 1, capacity), jnp.uint32),
            jnp.zeros((donor_gate.RANKS, 2, 128), jnp.uint32),
            jnp.zeros((donor_gate.RANKS, 1, 128), jnp.uint32),
        )
        final_specs = FinalMaterializationState(*(P("core") for _ in range(7)))
        final_sharding = jax.tree.map(
            lambda spec: jax.sharding.NamedSharding(mesh, spec), final_specs)
        materialization = jax.device_put(materialization, final_sharding)
        pool = DiagnosticCandidateOuterRingPool(
            ring_count=donor_gate.RING_COUNT,
            candidate_capacity=donor_gate.CANDIDATE_CAPACITY,
            rank_count=donor_gate.RANKS,
        )

        root_problem = problem
        layer_reports = []
        total_started = time.perf_counter()
        for layer in range(depths):
            print(f"RUN consecutive_donor_depth layer={layer + 1}/{depths}", flush=True)
            pool.diagnostics = {}
            layer_started = time.perf_counter()
            result = run_sharded_beam_depth(
                current,
                calls.frontier_calls,
                pool,
                round_state,
                calls.final_depth_call,
                materialization,
                weights,
                generators,
                central,
                zobrist,
                beam=beam,
                force=force,
                neutral=neutral,
                parents_per_slot=donor_gate.PARENTS_PER_SLOT,
                slot_count=donor_gate.SLOT_COUNT,
            )
            jax.block_until_ready((result.published.frontiers, result.round_state))
            layer_seconds = time.perf_counter() - layer_started
            layer_report = {
                "layer": layer + 1,
                "driver_status": result.status,
                "run_seconds": layer_seconds,
                "consumer_rings": len(result.jobs),
                "pool_after_depth": pool.snapshot(),
                "ring_diagnostics": _ring_diagnostics_json(pool),
                "result_controls": {
                    "error": np.asarray(result.round_state.error)[..., 0].tolist(),
                    "stop": np.asarray(result.round_state.stop)[..., 0].tolist(),
                    "solved": np.asarray(result.round_state.solved_control)[..., 0].tolist(),
                    "stream_fatal_by_rank_shard": np.asarray(
                        result.round_state.streams.controls[:, :, 7, 0]
                    ).tolist(),
                },
            }
            if result.final_outputs is not None:
                layer_report["final_diagnostics"] = {
                    name: np.asarray(getattr(result.final_outputs, name)).tolist()
                    for name in (
                        "materialization_error", "response_error", "history_error",
                        "selection_error", "delivery_error", "exact_threshold", "prior_error",
                        "flush_error", "response_control", "history_control",
                        "target_counts", "keep", "selection_counts",
                    )
                }
            if result.status != "published":
                raise AssertionError(
                    f"expected published layer {layer + 1}/{depths}, got {result.status}")
            if any(state_name != "Free" for _, state_name in pool.snapshot()):
                raise AssertionError(f"outer ring pool did not drain: {pool.snapshot()}")
            oracle_summary, selection = _verify_publication(
                result, problem, layer=layer,
                root_problem=root_problem if layer == 1 else None)
            layer_report["publication_cpu_oracle"] = oracle_summary
            layer_reports.append(layer_report)
            report["depths_completed"] = layer + 1
            report["layers"] = layer_reports
            current = result.published
            round_state = result.round_state
            if layer + 1 < depths:
                next_frontier, next_counts = _cpu_frontier_for_selection(
                    problem, selection)
                problem = donor_gate.Problem(
                    next_frontier, problem.generators, problem.central,
                    problem.zobrist, problem.scores, next_counts)

        report["run_seconds_total"] = time.perf_counter() - total_started
        report["driver_status"] = result.status
        report["layers"] = layer_reports
        report["status"] = "complete"
        report["exact"] = True
        _save(report, output)
        print(json.dumps({
            "status": report["status"],
            "exact": report["exact"],
            "depths_completed": report["depths_completed"],
            "run_seconds_total": report["run_seconds_total"],
            "layers": [
                {
                    "layer": item["layer"],
                    "run_seconds": item["run_seconds"],
                    "threshold": item["publication_cpu_oracle"]["expected_threshold"],
                    "history_replay_states": item["publication_cpu_oracle"][
                        "history_replay_states"],
                }
                for item in layer_reports
            ],
        }, sort_keys=True), flush=True)
        return report
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        report["traceback"] = traceback.format_exc()
        _save(report, output)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--donor-head", default="unknown")
    parser.add_argument("--source-bundle-sha256", default="unknown")
    parser.add_argument("--depths", type=int, default=1)
    args = parser.parse_args()
    run_gate(
        args.output,
        source_head=args.source_head,
        donor_head=args.donor_head,
        source_bundle_sha256=args.source_bundle_sha256,
        depths=args.depths,
    )


if __name__ == "__main__":
    main()
