"""Fixed-key multi-ring dataflow gate on a captured Cube555 frontier."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

from benchmarks import beam_candidate_donor_default_physical_gate as donor_gate
from benchmarks.beam_cube555_fixed_key_cutoff_physical_gate import (
    _assert_ab_records_by_owner_shard,
    _assert_cpu_cutoff_summary,
    _capture_published_frontier_history,
    _cpu_source_ring_oracle,
    _producer_has_error,
)
from benchmarks.beam_one_depth_external_scorer_physical_gate import (
    _cpu_deduplicate_final_records,
    _cpu_select_unique_final_records,
    _hash_shard,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _s2_record_matches(observed, record):
    """Compare S2 metadata before S3 adds source/owner route bits.

    Candidate metadata word 7 is the move ID. The packed source/owner/move
    route is created by S3 and is checked at the later owner/A-B boundary.
    """
    parent = int(record["parent_idx"])
    expected = (
        tuple(map(int, record["hash128"])),
        parent & 0xFFFFFFFF,
        parent >> 32,
        int(record["score_key"]),
        int(record["move"]),
        int(record["candidate_id"]),
        1,
    )
    return observed == expected


def _assert_s2_ring_error_free(captured, *, epoch):
    """Check error counts while accepting the UINT32_MAX no-error index."""
    for field in ("batch_error", "ring_error"):
        if _producer_has_error(captured[field]):
            raise AssertionError(
                f"S2 producer reported an error in ring {epoch}: {field}")


def _final_ab_union_by_pair(records_by_bank, *, threshold=None):
    """Deduplicate the logical A/B union by Hash128 before cutoff filtering.

    Keys identify one physical buffer as ``(owner, shard, buffer_id)`` where
    buffer_id is 0 for A and 1 for B. The donor resolves duplicate Hash128
    records by ``(score_key, parent_idx, route_packed, traversal_position)``.
    """
    if threshold is not None and (
            type(threshold) is not int or not 0 <= threshold <= 0xFFFFFFFF):
        raise ValueError("A/B union threshold must be a uint32 integer")
    candidates_by_owner = [[] for _ in range(donor_gate.RANKS)]
    for raw_key, rows in records_by_bank.items():
        if (not isinstance(raw_key, tuple) or len(raw_key) != 3
                or any(type(value) is not int for value in raw_key)):
            raise ValueError(
                "physical A/B key must be (owner, shard, buffer_id)")
        owner, shard, buffer_id = raw_key
        if (not 0 <= owner < donor_gate.RANKS
                or not 0 <= shard < donor_gate.SHARD_COUNT
                or buffer_id not in (0, 1)):
            raise ValueError(f"physical A/B key is outside geometry: {raw_key}")
        for raw_record in rows:
            record = tuple(map(int, raw_record))
            if len(record) != 8 or any(
                    value < 0 or value > 0xFFFFFFFF for value in record):
                raise ValueError(
                    f"physical A/B record is not uint32 meta8: {raw_key}")
            hash_words, route = record[:4], record[7]
            route_owner = (route >> 8) & 0xFF
            hash_owner = int(donor_gate._owner(hash_words))
            hash_shard = int(_hash_shard(hash_words))
            if route_owner != owner or hash_owner != owner:
                raise AssertionError(
                    f"physical A/B record owner mismatch at {raw_key}: "
                    f"route={route_owner}, hash={hash_owner}")
            if hash_shard != shard:
                raise AssertionError(
                    f"physical A/B Hash128 shard mismatch at {raw_key}: "
                    f"hash maps to shard {hash_shard}")
            candidates_by_owner[owner].append(record)

    winners = _cpu_deduplicate_final_records(candidates_by_owner)
    by_pair = {}
    for (owner, shard, _hash), (_order, (record, _position)) in winners.items():
        if threshold is None or int(record[6]) <= threshold:
            by_pair.setdefault((owner, shard), []).append(record)
    return by_pair


def _ab_bank_duplicate_summary(records_by_bank):
    """Count within-sibling and cross-sibling Hash128 duplicates."""
    by_pair = {}
    for (owner, shard, buffer_id), rows in records_by_bank.items():
        hashes = [tuple(map(int, row[:4])) for row in rows]
        counts = Counter(hashes)
        pair = by_pair.setdefault((owner, shard), {0: Counter(), 1: Counter()})
        pair[buffer_id].update(counts)
    within = 0
    cross = 0
    for buffers in by_pair.values():
        for buffer_id in (0, 1):
            within += sum(count - 1 for count in buffers[buffer_id].values()
                          if count > 1)
        cross += len(set(buffers[0]) & set(buffers[1]))
    return {
        "within_buffer_duplicate_hash_records": within,
        "cross_buffer_duplicate_hashes": cross,
    }


def make_ring_score_table(*, rank_count, parents_per_ring, move_count,
                          ring_epochs, bins):
    """Make a deterministic runtime key table with distinct values per epoch."""
    values = (rank_count, parents_per_ring, move_count, ring_epochs, bins)
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("ring score table geometry and bins must be positive integers")
    table = np.empty(
        (ring_epochs, rank_count * parents_per_ring, move_count), dtype=np.uint32)
    for epoch in range(ring_epochs):
        for rank in range(rank_count):
            for parent in range(parents_per_ring):
                base = rank * parents_per_ring * move_count + parent * move_count
                row = rank * parents_per_ring + parent
                table[epoch, row] = np.arange(move_count, dtype=np.uint32) + np.uint32(
                    base + epoch * 97)
    if int(table.max(initial=np.uint32(0))) >= bins:
        raise ValueError("generated live key table exceeds the fixed-key bins")
    return table


def cpu_multi_ring_source_oracle(candidate_records, *, rank_count=donor_gate.RANKS):
    """Apply S3 source-ring dedup per epoch, then preserve survivors for A/B."""
    if not candidate_records:
        raise ValueError("multi-ring oracle requires at least one candidate")
    by_epoch = {}
    for item in candidate_records:
        epoch = item.get("ring_epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("candidate ring_epoch must be a nonnegative integer")
        by_epoch.setdefault(epoch, []).append(item)
    epochs = sorted(by_epoch)
    if epochs != list(range(epochs[-1] + 1)):
        raise ValueError("candidate ring epochs must be contiguous from zero")

    records_by_owner = [[] for _ in range(rank_count)]
    winners = []
    cross_source_duplicates = 0
    source_hash_epochs = Counter()
    per_epoch = []
    for epoch in epochs:
        oracle = _cpu_source_ring_oracle(by_epoch[epoch], rank_count=rank_count)
        epoch_winners = oracle["source_ring_winners"]
        for item in epoch_winners:
            winner = dict(item)
            winner["ring_epoch"] = epoch
            winners.append(winner)
            source_hash_epochs[(item["source_rank"], tuple(item["hash128"]))] += 1
        for owner, records in enumerate(oracle["records_by_owner"]):
            records_by_owner[owner].extend(records)
        cross_source_duplicates += oracle["cross_source_duplicate_hash_count"]
        per_epoch.append({
            "ring_epoch": epoch,
            "input_candidates": len(by_epoch[epoch]),
            "source_ring_winners": len(epoch_winners),
            "cross_source_duplicate_hashes": oracle[
                "cross_source_duplicate_hash_count"],
        })
    return {
        "source_ring_winners": winners,
        "records_by_owner": records_by_owner,
        "source_ring_winner_count": len(winners),
        "cross_source_duplicate_hash_count": cross_source_duplicates,
        "same_source_hashes_repeated_across_rings": sum(
            count > 1 for count in source_hash_epochs.values()),
        "per_epoch": per_epoch,
    }


def _incoming_counts_by_epoch(source_oracle, rank_count):
    """Count exact remote S3 survivors by receiving owner and ring epoch."""
    epochs = len(source_oracle["per_epoch"])
    counts = [[0] * rank_count for _ in range(epochs)]
    for record in source_oracle["source_ring_winners"]:
        epoch = int(record["ring_epoch"])
        source = int(record["source_rank"])
        owner = int(donor_gate._owner(record["hash128"]))
        if source != owner:
            counts[epoch][owner] += 1
    return counts


def _save_multi_ring_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "beam_cube555_multi_ring_fixed_key_physical_gate.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8")
    temporary.replace(target)
    return target


def _mark_failed_report(output, error, *, traceback_text):
    """Persist failures raised by host validation after device execution."""
    output = Path(output).resolve()
    target = output / "beam_cube555_multi_ring_fixed_key_physical_gate.json"
    if not target.is_file():
        return
    report = json.loads(target.read_text(encoding="utf-8"))
    if report.get("status") != "running":
        return
    stage = report.get("stage", "unknown")
    report.update({
        "status": "failed",
        "exact": False,
        "failure": {
            "stage": stage,
            "type": type(error).__name__,
            "reason": str(error),
            "traceback": traceback_text,
        },
    })
    _save_multi_ring_report(report, output)


def verify_depth4_multi_ring_publication(*, task, puzzle, history_archives,
                                         frontier_states, root_counts,
                                         selection, capture, zobrist,
                                         expected_count):
    """Verify ordered depth-4 records, complete history, and exact byte replay."""
    from tpu_beam_search.beam_history import HistoryEntry, reconstruct_history
    from tpu_beam_search.beam_solution import replay_move_sequence
    from benchmarks.beam_cube555_scorer_frontier_physical_gate import (
        _hash128_children,
    )

    depth = np.asarray(capture["depth"])
    counts_array = np.asarray(capture["frontier_counts"])
    rank_ids = np.asarray(capture["frontier_rank_ids"])
    states = np.asarray(capture["frontier_states"])
    parents = np.asarray(capture["history_parent_indices"])
    routes = np.asarray(capture["history_route_packed"])
    if (depth.shape != (1,) or depth.dtype != np.uint32 or int(depth[0]) != 4
            or counts_array.shape != (4,) or counts_array.dtype != np.uint32):
        raise ValueError("depth-4 publication capture has invalid depth/count ABI")
    counts = tuple(map(int, counts_array))
    expected_counts = tuple(len(rows) for rows in selection["by_destination"])
    if (counts != expected_counts or sum(counts) != expected_count
            or rank_ids.shape != (expected_count,) or rank_ids.dtype != np.uint32
            or states.shape != (expected_count, 150) or states.dtype != np.uint8
            or parents.shape != (expected_count,) or parents.dtype != np.uint64
            or routes.shape != (expected_count,) or routes.dtype != np.uint32
            or not np.array_equal(
                rank_ids, np.repeat(np.arange(4, dtype=np.uint32), counts))):
        raise ValueError("depth-4 publication arrays have invalid geometry/order")

    history, restored_counts = _restore_history_archives(
        history_archives, root_counts=(1, 0, 0, 0),
        move_count=len(puzzle.move_names))
    if tuple(restored_counts) != tuple(root_counts):
        raise AssertionError("restored depth-3 counts differ from input frontier")
    records_by_destination = []
    cursor = 0
    for destination, count in enumerate(counts):
        records = []
        for target in range(count):
            index = cursor + target
            records.append((target, HistoryEntry(
                int(parents[index]), int(routes[index]))))
        records_by_destination.append(records)
        cursor += count
    replay_history = history.stage_all_rank_layer(
        records_by_destination, target_counts=counts, depth=3)

    generators = np.asarray(puzzle.moves, dtype=np.int32)
    if generators.shape != (len(puzzle.move_names), 150):
        raise AssertionError("replay generators must be int32 [moves,150]")
    rank_offsets = np.cumsum((0,) + tuple(root_counts[:-1]), dtype=np.int64)
    selected_hashes = set()
    replayed = 0
    cross_owner = 0
    ordinal_base = 0
    for destination, selected_rows in enumerate(selection["by_destination"]):
        offset = sum(counts[:destination])
        for target, (expected_record, ordinal) in enumerate(selected_rows):
            if int(ordinal) != ordinal_base + target:
                raise AssertionError("oracle records are not in ordered destination ranges")
            entry = replay_history.read_entry(destination, 3, target)
            expected_parent = int(expected_record[4]) | (int(expected_record[5]) << 32)
            expected_route = int(expected_record[7])
            if (entry.parent_idx != expected_parent
                    or entry.route_packed != expected_route):
                raise AssertionError(
                    f"published depth-4 parent/route differs at {destination}:{target}")
            source = entry.route_packed >> 16
            s3_owner = (entry.route_packed >> 8) & 0xff
            move = entry.route_packed & 0xff
            if (source >= 4 or s3_owner >= 4 or move >= len(puzzle.move_names)
                    or entry.parent_idx >= root_counts[source]):
                raise ValueError("depth-4 history points outside the depth-3 frontier")
            parent_row = int(rank_offsets[source]) + entry.parent_idx
            child = np.asarray(frontier_states[parent_row][generators[move]], dtype=np.uint8)
            observed = states[offset + target]
            if not np.array_equal(observed, child):
                raise AssertionError(
                    f"published depth-4 state bytes differ at {destination}:{target}")
            hash128 = tuple(map(int, _hash128_children(observed[None, :], zobrist)[0]))
            expected_hash = tuple(map(int, expected_record[:4]))
            if (hash128 != expected_hash or hash128 in selected_hashes
                    or int(donor_gate._owner(hash128)) != s3_owner
                    or int(_hash_shard(hash128)) != _hash_shard(expected_hash)):
                raise AssertionError(
                    f"published depth-4 Hash128/owner/shard differs at "
                    f"{destination}:{target}")
            selected_hashes.add(hash128)
            path = reconstruct_history(
                entry, depth=4, world_size=4,
                move_count=len(puzzle.move_names),
                read_entry=replay_history.read_entry)
            replay = replay_move_sequence(
                task.initial_state, generators, path.moves, observed)
            if (not replay.reached_goal
                    or not np.array_equal(
                        np.asarray(replay.final_state, dtype=np.uint8), observed)):
                raise AssertionError(
                    f"depth-4 history replay differs from state at "
                    f"{destination}:{target}")
            replayed += 1
            cross_owner += int(s3_owner != destination)
        ordinal_base += len(selected_rows)
    if (replayed != expected_count or len(selected_hashes) != expected_count
            or any(len(layers) != 4 for layers in replay_history._layers)):
        raise AssertionError("depth-4 history is incomplete, duplicated, or has gaps")
    return {
        "published_depth": 4,
        "replayed_records": replayed,
        "destination_counts": list(counts),
        "unique_hashes": len(selected_hashes),
        "cross_owner_publications": cross_owner,
        "history_layer_count_by_rank": [len(layers) for layers in replay_history._layers],
        "replay_contract": "three archived layers + ordered CPU depth-4 records + int32 permutations",
    }


def _cpu_depth4_publication_capture(*, selection, frontier_states,
                                    root_counts, puzzle):
    """Materialize CPU-oracle depth-4 states and route/history arrays."""
    generators = np.asarray(puzzle.moves, dtype=np.int32)
    rank_offsets = np.cumsum((0,) + tuple(root_counts[:-1]), dtype=np.int64)
    counts = tuple(len(rows) for rows in selection["by_destination"])
    states, parents, routes = [], [], []
    for destination_rows in selection["by_destination"]:
        for record, _ordinal in destination_rows:
            parent = int(record[4]) | (int(record[5]) << 32)
            route = int(record[7])
            source, move = route >> 16, route & 0xff
            if source >= len(root_counts) or parent >= root_counts[source]:
                raise ValueError("CPU depth-4 oracle parent is outside the input frontier")
            row = int(rank_offsets[source]) + parent
            states.append(np.asarray(
                frontier_states[row][generators[move]], dtype=np.uint8))
            parents.append(parent)
            routes.append(route)
    return {
        "depth": np.asarray([4], dtype=np.uint32),
        "frontier_counts": np.asarray(counts, dtype=np.uint32),
        "frontier_rank_ids": np.repeat(
            np.arange(len(counts), dtype=np.uint32), counts),
        "frontier_states": np.asarray(states, dtype=np.uint8),
        "history_parent_indices": np.asarray(parents, dtype=np.uint64),
        "history_route_packed": np.asarray(routes, dtype=np.uint32),
    }


def _restore_history_archives(paths, *, root_counts, move_count):
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore

    history = RankHistoryStore(world_size=len(root_counts))
    previous_counts = tuple(map(int, root_counts))
    for layer, path in enumerate(map(Path, paths)):
        with np.load(path, allow_pickle=False) as archive:
            depth = int(np.asarray(archive["depth"]).reshape(-1)[0])
            rank_ids = np.asarray(archive["frontier_rank_ids"])
            parents = np.asarray(archive["history_parent_indices"])
            routes = np.asarray(archive["history_route_packed"])
            counts = tuple(map(int, archive["frontier_counts"]))
        expected_ids = np.repeat(np.arange(len(counts), dtype=rank_ids.dtype), counts)
        if (depth != layer + 1 or len(counts) != len(root_counts)
                or rank_ids.shape != parents.shape or rank_ids.shape != routes.shape
                or rank_ids.shape != expected_ids.shape
                or not np.array_equal(rank_ids, expected_ids)):
            raise ValueError(f"history archive {path.name} has invalid geometry")
        records_by_rank = []
        for rank, count in enumerate(counts):
            indices = np.flatnonzero(rank_ids == rank)
            records = []
            for target, index in enumerate(indices):
                entry = HistoryEntry(int(parents[index]), int(routes[index]))
                source = entry.route_packed >> 16
                owner = (entry.route_packed >> 8) & 0xFF
                move = entry.route_packed & 0xFF
                if (source >= len(counts) or owner >= len(counts)
                        or entry.parent_idx >= previous_counts[source]
                        or move >= move_count):
                    raise ValueError(f"history archive {path.name} has an invalid route")
                records.append((target, entry))
            records_by_rank.append(records)
        history.append_all_rank_layer(
            records_by_rank, target_counts=counts, depth=layer)
        previous_counts = counts
    return history, previous_counts


def run_gate(*, frontier_archive, history_archives, dataset, output,
             source_bundle_sha256="unknown", source_head="unknown",
             beam_count=4097, bank_capacity=32768, receive_capacity=8192,
             cpu_preflight_only=False):
    """Run five indexed-score rings and compare S2, S3/A/B, cutoff and replay."""
    from benchmarks.beam_cube555_model_search_physical_gate import (
        load_competition_task,
        make_zobrist_table,
    )
    from benchmarks.beam_cube555_scorer_frontier_physical_gate import (
        _hash128_children,
    )
    from benchmarks.layernorm_quality import load_puzzle
    from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
    from tpu_beam_search.beam_depth_driver import (
        initialize_candidate_round_state,
        make_sharded_search_calls,
        run_sharded_beam_depth,
    )
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs

    frontier_archive = Path(frontier_archive).resolve()
    history_archives = tuple(Path(path).resolve() for path in history_archives)
    dataset = Path(dataset).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    puzzle_path = dataset / "model" / "puzzle_info.json"
    test_csv = dataset / "competition" / "test.csv"
    puzzle = load_puzzle(puzzle_path, state_len=150, move_count=30)
    task = load_competition_task(test_csv, puzzle, initial_state_id=37,
                                 solution_depth=3)
    if task.known_solution is None:
        raise AssertionError("row 37 must have a known depth-3 CPU solution")
    with np.load(frontier_archive, allow_pickle=False) as archive:
        frontier_data = {name: archive[name] for name in archive.files}
    counts = tuple(map(int, frontier_data["frontier_counts"]))
    flat_states = np.asarray(frontier_data["frontier_states"])
    flat_rank_ids = np.asarray(frontier_data["frontier_rank_ids"])
    if (counts != (1025, 1024, 1024, 1024)
            or flat_states.shape != (beam_count, 150)
            or flat_states.dtype != np.uint8
            or flat_rank_ids.shape != (beam_count,)
            or not np.array_equal(
                flat_rank_ids,
                np.repeat(np.arange(4, dtype=np.uint32), counts))):
        raise ValueError("captured depth-3 frontier does not match K=4097 geometry")
    if len(history_archives) != 3:
        raise ValueError("depth-4 verification requires exactly three archived layers")
    history, restored_counts = _restore_history_archives(
        history_archives, root_counts=(1, 0, 0, 0), move_count=30)
    if (restored_counts != counts
            or any(len(layers) != 3 for layers in history._layers)):
        raise ValueError("depth-1/2/3 history does not match the K=4097 frontier")
    zobrist = make_zobrist_table(
        state_width=160, class_count=150, active_positions=150, seed=0x555E4)
    ring_epochs = (max(counts) + 255) // 256
    score_table = make_ring_score_table(
        rank_count=4, parents_per_ring=256, move_count=30,
        ring_epochs=ring_epochs, bins=donor_gate.BINS)
    parent_by_rank = [flat_states[flat_rank_ids == rank] for rank in range(4)]
    candidate_records = []
    candidate_states = []
    expected_valid_by_epoch = []
    for epoch in range(ring_epochs):
        epoch_valid = []
        for source in range(4):
            live = max(0, min(256, counts[source] - epoch * 256))
            epoch_valid.append(live * 30)
            for local_parent in range(live):
                parent_index = epoch * 256 + local_parent
                parent = parent_by_rank[source][parent_index]
                children = np.asarray(parent[puzzle.moves], dtype=np.uint8)
                hashes = _hash128_children(children, zobrist)
                row = source * 256 + local_parent
                for move in range(30):
                    score_key = int(score_table[epoch, row, move])
                    if score_key >= donor_gate.BINS:
                        raise AssertionError("fixed ring table key exceeds donor bins")
                    candidate_records.append({
                        "ring_epoch": epoch,
                        "hash128": tuple(map(int, hashes[move])),
                        "source_rank": source,
                        "parent_idx": parent_index,
                        "move": move,
                        "candidate_id": parent_index * 30 + move,
                        "score_key": score_key,
                    })
                    candidate_states.append(children[move])
        expected_valid_by_epoch.append(epoch_valid)
    expected_geometry = [[7680] * 4 for _ in range(4)] + [[30, 0, 0, 0]]
    if expected_valid_by_epoch != expected_geometry or len(candidate_records) != 122910:
        raise AssertionError(
            "row-37 K4097 input no longer matches the audited five-ring geometry: "
            f"{expected_valid_by_epoch}/{len(candidate_records)}")
    candidate_states = np.asarray(candidate_states, dtype=np.uint8)
    candidate_hashes = np.asarray(
        [row["hash128"] for row in candidate_records], dtype=np.uint32)
    if not np.array_equal(_hash128_children(candidate_states, zobrist), candidate_hashes):
        raise AssertionError("CPU ring candidate states and Hash128 records diverged")

    s3_oracle = cpu_multi_ring_source_oracle(candidate_records)
    selection = _cpu_select_unique_final_records(
        s3_oracle["records_by_owner"], expected_total=beam_count)
    cutoff_summary = _assert_cpu_cutoff_summary(selection, beam_count)
    incoming_by_epoch = _incoming_counts_by_epoch(s3_oracle, rank_count=4)
    incoming_max_by_owner = [
        max((row[owner] for row in incoming_by_epoch), default=0)
        for owner in range(4)]
    if any(count > receive_capacity for count in incoming_max_by_owner):
        raise ValueError(
            "actual row-37 ring input exceeds the configured aggregate receive "
            f"capacity {receive_capacity}: {incoming_max_by_owner}")
    report = {
        "status": "running",
        "exact": False,
        "stage": "cpu_preflight",
        "source_head": source_head,
        "source_bundle_sha256": source_bundle_sha256,
        "donor_head": "7a64b79524ec0a81d7fa8c08bf0082639a9a8a40",
        "inputs": {
            "frontier_archive": frontier_archive.name,
            "frontier_archive_sha256": sha256_file(frontier_archive),
            "history_archives": [path.name for path in history_archives],
            "history_archives_sha256": [sha256_file(path) for path in history_archives],
            "puzzle_info_sha256": sha256_file(puzzle_path),
            "competition_test_sha256": sha256_file(test_csv),
        },
        "configuration": {
            "source_depth": 3,
            "published_depth": 4,
            "beam_count": beam_count,
            "final_selection_kmax": beam_count,
            "final_selection_capacity": max(128, 1 << (beam_count - 1).bit_length()),
            "ring_epochs": ring_epochs,
            "ring_pool_slots": 4,
            "parents_per_rank_per_ring": 256,
            "moves_per_parent": 30,
            "candidate_capacity": 8192,
            "bank_capacity": bank_capacity,
            "receive_capacity": receive_capacity,
            "resident_reserve": beam_count,
            "score_table_shape": list(score_table.shape),
            "score_table_dtype": str(score_table.dtype),
            "score_table_sha256": hashlib.sha256(score_table.tobytes()).hexdigest(),
        },
        "oracle": {
            "input_candidates": len(candidate_records),
            "source_ring_winners": s3_oracle["source_ring_winner_count"],
            "cross_source_duplicate_hashes": s3_oracle[
                "cross_source_duplicate_hash_count"],
            "same_source_hashes_repeated_across_rings": s3_oracle[
                "same_source_hashes_repeated_across_rings"],
            "per_epoch": s3_oracle["per_epoch"],
            "unique_after_owner_shard_ab_dedup": selection[
                "pre_cap_unique_records"],
            "threshold": selection["expected_threshold"],
            "selected_below": selection["selected_below_threshold"],
            "selected_equal": selection["selected_at_threshold"],
            "destination_counts": cutoff_summary["destination_counts"],
            "incoming_remote_survivors_by_epoch_and_owner": incoming_by_epoch,
            "incoming_remote_max_by_owner": incoming_max_by_owner,
        },
        "input_geometry": {
            "parent_counts": list(counts),
            "ring_epochs": ring_epochs,
            "live_candidates_by_epoch_and_source": expected_valid_by_epoch,
            "candidate_states": len(candidate_states),
            "input_frontier_state_sha256": hashlib.sha256(
                flat_states.tobytes()).hexdigest(),
            "first_s2_score_records": [
                {key: record[key] for key in (
                    "ring_epoch", "source_rank", "parent_idx", "move",
                    "candidate_id", "score_key")}
                for record in candidate_records[:6]],
            "first_ring_rank0_score_keys": score_table[0, :1, :8].astype(
                np.uint32).tolist(),
        },
        "cpu_history_replay_preflight": {
            "layers": [path.name for path in history_archives],
            "restored_counts": list(restored_counts),
            "history_layer_count_by_rank": [
                len(layers) for layers in history._layers],
        },
    }
    cpu_capture = _cpu_depth4_publication_capture(
        selection=selection, frontier_states=flat_states,
        root_counts=counts, puzzle=puzzle)
    cpu_replay = verify_depth4_multi_ring_publication(
        task=task, puzzle=puzzle, history_archives=history_archives,
        frontier_states=flat_states, root_counts=counts,
        selection=selection, capture=cpu_capture, zobrist=zobrist,
        expected_count=beam_count)
    cpu_capture_path = output / "row37-depth-04-cpu-oracle-frontier-history.npz"
    np.savez_compressed(cpu_capture_path, **cpu_capture)
    report["cpu_depth4_replay_preflight"] = {
        key: value for key, value in cpu_replay.items()
        if key != "replay_contract"
    }
    report["cpu_depth4_replay_preflight"].update({
        "artifact": cpu_capture_path.name,
        "artifact_sha256": sha256_file(cpu_capture_path),
    })
    _save_multi_ring_report(report, output)
    if cpu_preflight_only:
        report["status"] = "cpu_preflight_complete"
        report["stage"] = "cpu_preflight_complete"
        _save_multi_ring_report(report, output)
        return report

    import jax
    import jax.numpy as jnp

    devices = jax.devices()
    if len(devices) != 4 or any(device.platform != "tpu" for device in devices):
        raise RuntimeError("requires the existing physical TPU v5e-4")
    mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
    P = jax.sharding.PartitionSpec
    replicated = jax.sharding.NamedSharding(mesh, P())
    frontier_capacity = donor_gate.FRONTIER_CAPACITY
    frontier_storage = np.zeros((4, frontier_capacity, 160), dtype=np.uint8)
    offsets = np.cumsum((0,) + counts[:-1], dtype=np.int64)
    for rank, count in enumerate(counts):
        start = int(offsets[rank])
        frontier_storage[rank, :count, :150] = flat_states[start:start + count]
    current = PublishedBeamDepth(
        3,
        tuple(jax.device_put(frontier_storage[rank], devices[rank])
              for rank in range(4)),
        counts,
        history,
    )
    weights = jax.device_put(score_table, replicated)
    generators = np.tile(np.arange(160, dtype=np.int32), (30, 1))
    generators[:, :150] = puzzle.moves
    central = np.zeros((160,), dtype=np.uint8)
    central[:150] = puzzle.solved
    zobrist_device = jax.device_put(zobrist, replicated)
    generators_device = jax.device_put(generators, replicated)
    central_device = jax.device_put(central, replicated)
    beam_values = np.zeros((2, 128), np.uint32)
    beam_values[0, 0] = np.uint32(beam_count)
    beam = jax.device_put(beam_values, replicated)
    force = jax.device_put(np.asarray([0], np.uint32), replicated)
    neutral_values = np.zeros((8, donor_gate.CANDIDATE_CAPACITY), np.uint32)
    neutral_values[6] = np.uint32(0xFFFFFFFF)
    neutral = jax.device_put(neutral_values, replicated)

    class CapturingPool(CandidateOuterRingPool):
        captures = None

        def publish_ready(self, *, epoch, ring):
            if self.captures is None:
                self.captures = []
            self.captures.append({
                "epoch": epoch,
                "words": np.asarray(jax.device_get(ring.batch.words)),
                "payload": np.asarray(jax.device_get(ring.batch.payload)),
                "count": np.asarray(jax.device_get(ring.batch.count)),
                "valid_mask": np.asarray(jax.device_get(ring.valid_mask)),
                "live_count": np.asarray(jax.device_get(ring.live_count)),
                "batch_error": np.asarray(jax.device_get(ring.batch.error)),
                "ring_error": np.asarray(jax.device_get(ring.error)),
            })
            capture = self.captures[-1]
            capture_path = output / f"row37-depth-04-s2-ring-epoch-{epoch}.npz"
            np.savez_compressed(
                capture_path,
                **{key: value for key, value in capture.items()
                   if key != "epoch"},
                score_table=score_table,
                epoch=np.asarray([epoch], dtype=np.uint32))
            capture["artifact"] = capture_path.name
            capture["artifact_sha256"] = sha256_file(capture_path)
            return super().publish_ready(epoch=epoch, ring=ring)

    pool = CapturingPool(
        ring_count=4, candidate_capacity=donor_gate.CANDIDATE_CAPACITY,
        rank_count=4)
    def score_ring_by_ring(states, table, ring_index):
        del states
        return jnp.take(table, ring_index[0].astype(jnp.int32), axis=0)

    calls = make_sharded_search_calls(
        mesh, bins=donor_gate.BINS, period=donor_gate.S5_PERIOD,
        final_birth_placement=False,  # This fixture compares owner-ordered delivery.
        clean_ready_threshold=4096, dirty_trigger=1, stop_on_found=False,
        candidate_capacity=donor_gate.CANDIDATE_CAPACITY,
        bank_capacity=bank_capacity, resident_reserve=beam_count,
        max_beam_count=beam_count,
        receive_capacity=receive_capacity, parents_per_slot=256,
        slot_count=1, move_count=30, state_len=150,
        weights_example=weights, score_ring_by_ring=score_ring_by_ring,
        ring_relative_payload=False,  # The capture checks absolute candidate IDs.
        score_scale=1024, score_max_q=300.0, interpret=False)
    round_state = initialize_candidate_round_state(donor_gate._empty_round_state())
    state_specs = candidate_round_state_specs()
    round_state = jax.device_put(
        round_state,
        jax.tree.map(lambda spec: jax.sharding.NamedSharding(mesh, spec), state_specs))
    materialization = FinalMaterializationState(
        jnp.zeros((4, frontier_capacity, 160), jnp.uint8),
        jnp.zeros((4, frontier_capacity // 128, 5, 128), jnp.uint32),
        jnp.zeros((4, 1, frontier_capacity), jnp.uint32),
        jnp.zeros((4, 2, 128), jnp.uint32),
        jnp.zeros((4, 1, frontier_capacity), jnp.uint32),
        jnp.zeros((4, 2, 128), jnp.uint32),
        jnp.zeros((4, 1, 128), jnp.uint32),
    )
    materialization = jax.device_put(
        materialization,
        jax.tree.map(lambda spec: jax.sharding.NamedSharding(mesh, spec),
                     FinalMaterializationState(*(P("core") for _ in range(7)))))

    report["stage"] = "physical_tpu"
    _save_multi_ring_report(report, output)
    started = time.perf_counter()
    try:
        result = run_sharded_beam_depth(
            current, calls.frontier_calls, pool, round_state,
            calls.final_depth_call, materialization, weights,
            generators_device, central_device, zobrist_device,
            beam=beam, force=force, neutral=neutral,
            parents_per_slot=256, slot_count=1)
        jax.block_until_ready((result.published.frontiers, result.round_state))
    except BaseException as error:
        elapsed = time.perf_counter() - started
        report.update({
            "status": "failed",
            "exact": False,
            "stage": "physical_tpu",
            "physical_run_seconds": elapsed,
            "failure": {
                "stage": "physical_tpu",
                "type": type(error).__name__,
                "reason": str(error),
                "traceback": traceback.format_exc(),
            },
        })
        _save_multi_ring_report(report, output)
        raise
    elapsed = time.perf_counter() - started
    publication_capture = _capture_published_frontier_history(
        result.published, output, prefix="row37-multiring")
    report["device_publication_capture"] = {
        key: (Path(value).name if key == "artifact" else value)
        for key, value in publication_capture.items()
    }
    report["stage"] = "device_publication_captured"
    _save_multi_ring_report(report, output)

    if len(pool.captures or ()) != ring_epochs:
        raise AssertionError(
            f"outer ring captured {len(pool.captures or ())} epochs, expected {ring_epochs}")
    candidate_cursor = 0
    s2_capture_rows = []
    per_epoch_actual = []
    for epoch, captured in enumerate(pool.captures):
        if captured["epoch"] != epoch:
            raise AssertionError("outer-ring slot did not publish in epoch order")
        expected_counts = expected_valid_by_epoch[epoch]
        observed_counts = [
            int(np.count_nonzero(captured["valid_mask"][rank, 0]))
            for rank in range(4)]
        if observed_counts != expected_counts:
            raise AssertionError(
                f"S2 valid counts differ at ring {epoch}: "
                f"{observed_counts} != {expected_counts}")
        valid = captured["valid_mask"][:, 0] != 0
        words, payload = captured["words"], captured["payload"]
        for record in candidate_records:
            if record["ring_epoch"] != epoch:
                continue
            source = record["source_rank"]
            parent_index = record["parent_idx"]
            local_parent = parent_index - epoch * 256
            move = record["move"]
            lane = local_parent * 30 + move
            owner = int(donor_gate._owner(record["hash128"]))
            route = (source << 16) | (owner << 8) | move
            observed = (
                tuple(map(int, words[source, :4, lane])),
                int(words[source, 4, lane]), int(words[source, 5, lane]),
                int(words[source, 6, lane]), int(words[source, 7, lane]),
                int(payload[source, 0, lane]), int(valid[source, lane]),
            )
            if not _s2_record_matches(observed, record):
                raise AssertionError(
                    f"S2 record mismatch at ring/source/parent/move "
                    f"{epoch}/{source}/{parent_index}/{move}: "
                    f"observed={observed}; record={record}; "
                    f"s3_route=0x{route:08x}; "
                    f"score_table_entry={int(score_table[epoch, source * 256 + local_parent, move])}")
            candidate_cursor += 1
        for rank in range(4):
            live_lanes = expected_counts[rank]
            if np.any(valid[rank, live_lanes * 1:]):
                raise AssertionError(f"S2 ring {epoch} rank {rank} has live padding")
        _assert_s2_ring_error_free(captured, epoch=epoch)
        per_epoch_actual.append({
            "ring_epoch": epoch,
            "valid_candidates_by_source": observed_counts,
            "payload_sha256": hashlib.sha256(
                captured["payload"].tobytes()).hexdigest(),
        })
        s2_capture_rows.append(captured)
    if candidate_cursor != len(candidate_records):
        raise AssertionError("not every CPU candidate was checked against physical S2")

    expected_ab = _cpu_deduplicate_final_records(s3_oracle["records_by_owner"])
    expected_by_pair = {}
    for (owner, shard, _hash), (_, (record, _position)) in expected_ab.items():
        expected_by_pair.setdefault((owner, shard), []).append(record)
    streams = result.round_state.streams
    a, b = np.asarray(streams.a), np.asarray(streams.b)
    controls = np.asarray(streams.controls)
    actual_by_bank = {}
    actual_by_owner = [0] * 4
    raw_owner, raw_shard, raw_buffer, raw_slot, raw_meta8 = [], [], [], [], []
    bank_counts_a = np.zeros((4, donor_gate.SHARD_COUNT), dtype=np.uint32)
    bank_counts_b = np.zeros((4, donor_gate.SHARD_COUNT), dtype=np.uint32)
    for owner in range(4):
        for shard in range(donor_gate.SHARD_COUNT):
            control = controls[owner, shard]
            count_a = int(control[0, 0]) + int(control[2, 0])
            count_b = int(control[1, 0]) + int(control[3, 0])
            if count_a > bank_capacity or count_b > bank_capacity:
                raise AssertionError("A/B bank exceeded its physical capacity")
            bank_counts_a[owner, shard] = count_a
            bank_counts_b[owner, shard] = count_b
            for buffer_id, bank, count in ((0, a, count_a), (1, b, count_b)):
                rows = [tuple(map(int, row))
                        for row in bank[owner, shard, :, :count].T]
                actual_by_bank[(owner, shard, buffer_id)] = rows
                actual_by_owner[owner] += len(rows)
                for slot, row in enumerate(rows):
                    raw_owner.append(owner)
                    raw_shard.append(shard)
                    raw_buffer.append(buffer_id)
                    raw_slot.append(slot)
                    raw_meta8.append(row)

    # Preserve a compact, exact snapshot of live A/B rows and control lanes
    # before any host-side bank/union assertion can fail.
    bank_capture_path = output / "row37-depth-04-multiring-raw-ab-banks.npz"
    np.savez_compressed(
        bank_capture_path,
        owner=np.asarray(raw_owner, dtype=np.uint32),
        shard=np.asarray(raw_shard, dtype=np.uint32),
        buffer_id=np.asarray(raw_buffer, dtype=np.uint32),
        slot=np.asarray(raw_slot, dtype=np.uint32),
        meta8=np.asarray(raw_meta8, dtype=np.uint32).reshape((-1, 8)),
        controls=controls,
        a_counts=bank_counts_a,
        b_counts=bank_counts_b,
        exact_threshold=np.asarray(
            selection["expected_threshold"], dtype=np.uint32),
    )
    report["stage"] = "ab_union_audit"
    report["raw_ab_capture"] = {
        "artifact": bank_capture_path.name,
        "sha256": sha256_file(bank_capture_path),
        "live_records": len(raw_meta8),
        "controls_shape": list(controls.shape),
    }
    _save_multi_ring_report(report, output)

    duplicate_summary = _ab_bank_duplicate_summary(actual_by_bank)
    if duplicate_summary["within_buffer_duplicate_hash_records"]:
        raise AssertionError(
            "physical A/B sibling contains duplicate Hash128 records: "
            f"{duplicate_summary['within_buffer_duplicate_hash_records']}")
    actual_union_by_pair = _final_ab_union_by_pair(actual_by_bank)
    pair_audit = _assert_ab_records_by_owner_shard(
        actual_union_by_pair, expected_by_pair)
    threshold = int(selection["expected_threshold"])
    actual_at_threshold = _final_ab_union_by_pair(
        actual_by_bank, threshold=threshold)
    expected_at_threshold = {
        pair: [record for record in rows if int(record[6]) <= threshold]
        for pair, rows in expected_by_pair.items()
    }
    threshold_audit = _assert_ab_records_by_owner_shard(
        actual_at_threshold, expected_at_threshold)
    if result.status != "published" or result.published.depth != 4:
        raise AssertionError(
            f"expected depth-4 publication, got {result.status}/{result.published.depth}")
    if result.final_outputs is None:
        raise AssertionError("final depth omitted the request-2 exact selection outputs")
    thresholds = np.asarray(result.final_outputs.exact_threshold).tolist()
    if thresholds != [selection["expected_threshold"]] * 4:
        raise AssertionError(f"exact cutoff differs: {thresholds}")
    phase_counts = np.asarray(result.final_outputs.selection_counts)
    actual_less = phase_counts[0, :4].astype(np.uint64).tolist()
    actual_equal = phase_counts[1, :4].astype(np.uint64).tolist()
    if actual_less != selection["less_by_rank"]:
        raise AssertionError(f"less-than threshold owner counts differ: {actual_less}")
    if actual_equal != selection["equal_by_rank"]:
        raise AssertionError(f"equal threshold owner counts differ: {actual_equal}")
    destination_counts = cutoff_summary["destination_counts"]
    target_counts = np.asarray(result.final_outputs.target_counts).tolist()
    if (target_counts != destination_counts
            or tuple(result.published.counts) != tuple(destination_counts)):
        raise AssertionError(f"destination counts differ: {target_counts}")

    publication_path = Path(publication_capture["artifact"])
    with np.load(publication_path, allow_pickle=False) as archive:
        captured_publication = {name: archive[name] for name in archive.files}
    verification = verify_depth4_multi_ring_publication(
        task=task, puzzle=puzzle, history_archives=history_archives,
        frontier_states=flat_states, root_counts=counts, selection=selection,
        capture=captured_publication, zobrist=zobrist,
        expected_count=beam_count)
    if any(state != "Free" for _, state in pool.snapshot()):
        raise AssertionError(f"ring slots did not drain: {pool.snapshot()}")
    expected_snapshot = ((4, "Free"), (1, "Free"), (2, "Free"), (3, "Free"))
    if pool.next_epoch != 5 or pool.snapshot() != expected_snapshot:
        raise AssertionError(
            f"ring epoch reuse differs: next={pool.next_epoch}, "
            f"snapshot={pool.snapshot()}")
    errors = np.asarray(result.round_state.error)[:, 0, 0].tolist()
    stops = np.asarray(result.round_state.stop)[:, 0, 0].tolist()
    if any(errors) or any(stops):
        raise AssertionError(f"terminal controls changed: {errors}/{stops}")

    capture_path = output / "row37-depth-04-multiring-s2-captures.npz"
    np.savez_compressed(
        capture_path,
        **{f"epoch_{i}_{name}": value
           for i, capture in enumerate(s2_capture_rows)
           for name, value in capture.items()
           if name != "epoch"},
        score_table=score_table,
    )
    report.update({
        "status": "complete",
        "exact": True,
        "stage": "complete",
        "runtime_versions": {
            "jax": jax.__version__,
            "jaxlib": __import__("jaxlib").__version__,
            "numpy": np.__version__,
        },
        "devices": [
            {"id": device.id, "kind": device.device_kind,
             "process_index": device.process_index, "platform": device.platform}
            for device in devices],
        "timing": {
            "compile_device_execution_and_drain_seconds": elapsed,
            "compile_separated": False,
        },
        "physical_s2": {
            "exact_candidate_records": candidate_cursor,
            "per_epoch": per_epoch_actual,
            "capture_artifact": capture_path.name,
            "capture_sha256": sha256_file(capture_path),
            "ring_pool_slots": pool.ring_count,
            "next_epoch": pool.next_epoch,
            "snapshot": [list(item) for item in pool.snapshot()],
            "reused_epoch_zero_slot": pool.snapshot()[0][0] == 4,
            "incoming_remote_max_by_owner": incoming_max_by_owner,
        },
        "physical_ab": {
            "exact_owner_shard_multiset_match": True,
            "exact_logical_union_owner_shard_multiset_match": True,
            "raw_records_by_owner": actual_by_owner,
            "records_by_owner": pair_audit["records_by_owner"],
            "logical_union_records": sum(
                len(rows) for rows in actual_union_by_pair.values()),
            "logical_union_records_at_or_below_threshold": sum(
                len(rows) for rows in actual_at_threshold.values()),
            "threshold_owner_shard_records":
                threshold_audit["records_by_owner_shard"],
            "within_buffer_duplicate_hash_records": duplicate_summary[
                "within_buffer_duplicate_hash_records"],
            "cross_buffer_duplicate_hashes": duplicate_summary[
                "cross_buffer_duplicate_hashes"],
            "raw_bank_capture": report["raw_ab_capture"],
            "records_by_owner_shard": pair_audit["records_by_owner_shard"],
        },
        "publication": {
            "depth": result.published.depth,
            "destination_counts": list(result.published.counts),
            "threshold_by_owner": thresholds,
            "less_by_owner": actual_less,
            "equal_available_by_owner": actual_equal,
            "history_replays": verification["replayed_records"],
            "unique_hashes": verification["unique_hashes"],
            "outer_ring_next_epoch": pool.next_epoch,
        },
        "physical_run_seconds": elapsed,
        "input_geometry": {
            "parent_counts": list(counts),
            "ring_epochs": ring_epochs,
            "live_candidates_by_epoch_and_source": expected_valid_by_epoch,
            "expected_live_candidates_by_epoch_and_source": expected_geometry,
            "candidate_states": len(candidate_states),
            "input_frontier_state_sha256": hashlib.sha256(
                flat_states.tobytes()).hexdigest(),
        },
    })
    _save_multi_ring_report(report, output)
    return report


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier-archive", required=True)
    parser.add_argument("--history-archive", action="append", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--source-bundle-sha256", default="unknown")
    parser.add_argument("--beam-count", type=int, default=4097)
    parser.add_argument("--bank-capacity", type=int, default=32768)
    parser.add_argument("--receive-capacity", type=int, default=8192)
    parser.add_argument("--cpu-preflight-only", action="store_true")
    args = parser.parse_args()
    try:
        report = run_gate(
            frontier_archive=args.frontier_archive,
            history_archives=args.history_archive,
            dataset=args.dataset,
            output=args.output,
            source_head=args.source_head,
            source_bundle_sha256=args.source_bundle_sha256,
            beam_count=args.beam_count,
            bank_capacity=args.bank_capacity,
            receive_capacity=args.receive_capacity,
            cpu_preflight_only=args.cpu_preflight_only,
        )
    except BaseException as error:
        _mark_failed_report(
            args.output, error, traceback_text=traceback.format_exc())
        raise
    print(json.dumps({
        "status": report["status"], "exact": report["exact"],
        "stage": report["stage"], "physical_run_seconds": report.get(
            "physical_run_seconds"),
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    _main()
