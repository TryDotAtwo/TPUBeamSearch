"""Fixed-score, donor-ordered cutoff gate for the Cube555 TPU search path.

The CPU helpers in this module are independent references used by the physical
gate.  They keep source-ring deduplication separate from destination A/B
deduplication and from the final threshold/tie traversal.
"""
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
from benchmarks.beam_one_depth_external_scorer_physical_gate import (
    _cpu_deduplicate_final_records,
    _hash_shard,
    _cpu_select_unique_final_records,
)


def pack_fixed_score_tiles(score_keys, rank_ids, rank_local_indices,
                           rank_counts, *, move_count, rows_per_rank):
    """Pack score rows into rank-major fixed tiles, padding with UINT32_MAX."""
    score_keys = np.asarray(score_keys)
    rank_ids = np.asarray(rank_ids)
    rank_local_indices = np.asarray(rank_local_indices)
    rank_counts = np.asarray(rank_counts)
    if (score_keys.ndim != 2 or score_keys.dtype != np.uint32
            or score_keys.shape[1] != move_count):
        raise ValueError("score_keys must be a uint32 [parents,move_count] matrix")
    if (type(move_count) is not int or move_count < 1
            or type(rows_per_rank) is not int or rows_per_rank < 1):
        raise ValueError("move_count and rows_per_rank must be positive integers")
    parents = score_keys.shape[0]
    if (rank_ids.shape != (parents,) or not np.issubdtype(rank_ids.dtype, np.integer)
            or rank_local_indices.shape != (parents,)
            or not np.issubdtype(rank_local_indices.dtype, np.integer)):
        raise ValueError("rank IDs and local indices must have one integer per parent")
    if (rank_counts.ndim != 1 or rank_counts.size < 1
            or not np.issubdtype(rank_counts.dtype, np.integer)
            or np.any(rank_counts < 0)):
        raise ValueError("rank_counts must be a nonnegative integer vector")
    ranks = rank_counts.size
    if np.any(rank_ids < 0) or np.any(rank_ids >= ranks):
        raise ValueError("rank ID is outside rank_counts")
    if np.any(rank_local_indices < 0):
        raise ValueError("rank-local parent indices must be nonnegative")
    if int(rank_counts.sum()) != parents:
        raise ValueError("rank_counts do not sum to the number of score rows")
    if np.any(rank_counts > rows_per_rank):
        raise ValueError("rank count exceeds rows_per_rank")

    tiles = np.full((ranks * rows_per_rank, move_count),
                    np.uint32(0xFFFFFFFF), dtype=np.uint32)
    for rank in range(ranks):
        rows = np.flatnonzero(rank_ids == rank)
        local = rank_local_indices[rows].astype(np.int64, copy=False)
        expected = int(rank_counts[rank])
        if rows.size != expected or not np.array_equal(
                np.sort(local), np.arange(expected, dtype=np.int64)):
            raise ValueError("rank must have contiguous local parent indices")
        if rows.size:
            order = np.argsort(local, kind="stable")
            start = rank * rows_per_rank
            tiles[start:start + expected] = score_keys[rows[order]]
    return tiles


def _producer_has_error(control):
    """Read the error-count lane; first_error=UINT32_MAX means no error."""
    control = np.asarray(control)
    if (control.dtype != np.uint32 or control.ndim < 2
            or control.shape[-2:] != (2, 128)):
        raise ValueError("producer error controls must end in uint32 [2,128]")
    return bool(np.any(control[..., 0, 0] != 0))


def _cpu_source_ring_oracle(records, *, rank_count=donor_gate.RANKS):
    """Resolve same-source S3 winners, then build destination A/B inputs.

    The producer payload is the stable candidate ID.  S3 retains the lowest
    ``(score_key, payload)`` for a Hash128 within each source ring.  Different
    source rings remain separate until owner/shard A/B collection, whose
    duplicate winner is selected by the donor CPU helper.
    """
    by_source_hash = {}
    for position, item in enumerate(records):
        record = {
            "hash128": tuple(map(int, item["hash128"])),
            "source_rank": int(item["source_rank"]),
            "parent_idx": int(item["parent_idx"]),
            "move": int(item["move"]),
            "candidate_id": int(item["candidate_id"]),
            "score_key": int(item["score_key"]),
        }
        if (len(record["hash128"]) != 4
                or not 0 <= record["source_rank"] < rank_count
                or not 0 <= record["move"] < donor_gate.MOVE_COUNT
                or record["parent_idx"] < 0 or record["candidate_id"] < 0
                or not 0 <= record["score_key"] <= 0xFFFFFFFF):
            raise ValueError("invalid fixed-key candidate record")
        key = (record["source_rank"], record["hash128"])
        winner_order = (record["score_key"], record["candidate_id"], position)
        prior = by_source_hash.get(key)
        if prior is None or winner_order < prior[0]:
            by_source_hash[key] = (winner_order, record)

    winners = [entry[1] for entry in by_source_hash.values()]
    winners.sort(key=lambda item: (
        item["source_rank"], item["candidate_id"], item["hash128"]))
    sources_by_hash = {}
    records_by_owner = [[] for _ in range(rank_count)]
    for item in winners:
        hash_words = item["hash128"]
        owner = int(donor_gate._owner(hash_words, rank_count))
        sources_by_hash.setdefault(hash_words, set()).add(item["source_rank"])
        route = ((item["source_rank"] << 16) | (owner << 8) | item["move"])
        parent_index = item["parent_idx"]
        packed = (
            *hash_words,
            parent_index & 0xFFFFFFFF,
            (parent_index >> 32) & 0xFFFFFFFF,
            item["score_key"],
            route,
        )
        records_by_owner[owner].append(packed)

    cross_source = sum(len(sources) > 1 for sources in sources_by_hash.values())
    return {
        "source_ring_winners": winners,
        "records_by_owner": records_by_owner,
        "cross_source_duplicate_hash_count": int(cross_source),
        "distinct_hash_count_after_source_ring_dedup": len(sources_by_hash),
    }


def _assert_ab_records_by_owner_shard(actual_by_pair, expected_by_pair):
    """Check the A/B multiset at its physical owner/shard destination."""
    normalized_actual = {}
    normalized_expected = {}
    for label, source, target in (
            ("actual", actual_by_pair, normalized_actual),
            ("expected", expected_by_pair, normalized_expected)):
        for raw_pair, rows in source.items():
            if (not isinstance(raw_pair, tuple) or len(raw_pair) != 2
                    or any(type(value) is not int for value in raw_pair)):
                raise ValueError(f"{label} A/B pair key must be (owner, shard)")
            owner, shard = raw_pair
            if not (0 <= owner < donor_gate.RANKS
                    and 0 <= shard < donor_gate.SHARD_COUNT):
                raise ValueError(f"{label} A/B pair is outside geometry: {raw_pair}")
            records = []
            for raw_record in rows:
                record = tuple(map(int, raw_record))
                if len(record) != 8 or any(value < 0 or value > 0xFFFFFFFF
                                           for value in record):
                    raise ValueError(f"{label} A/B record is not uint32 meta8")
                hash_words = record[:4]
                route_owner = (record[7] >> 8) & 0xff
                actual_owner = int(donor_gate._owner(hash_words))
                actual_shard = int(_hash_shard(hash_words))
                if route_owner != owner or actual_owner != owner:
                    raise AssertionError(
                        f"{label} A/B record owner mismatch at {raw_pair}: "
                        f"route={route_owner}, hash={actual_owner}")
                if actual_shard != shard:
                    raise AssertionError(
                        f"{label} A/B record Hash128 shard mismatch at {raw_pair}: "
                        f"hash maps to shard {actual_shard}")
                records.append(record)
            target[raw_pair] = records

    pair_counts = [[0] * donor_gate.SHARD_COUNT for _ in range(donor_gate.RANKS)]
    for owner in range(donor_gate.RANKS):
        for shard in range(donor_gate.SHARD_COUNT):
            pair = (owner, shard)
            actual = Counter(normalized_actual.get(pair, ()))
            expected = Counter(normalized_expected.get(pair, ()))
            if actual != expected:
                missing = list((expected - actual).elements())[:1]
                unexpected = list((actual - expected).elements())[:1]
                raise AssertionError(
                    f"A/B records differ at owner/shard {pair}: "
                    f"actual={sum(actual.values())}, expected={sum(expected.values())}, "
                    f"missing={missing}, unexpected={unexpected}")
            pair_counts[owner][shard] = sum(actual.values())
    return {
        "records_by_owner": [sum(row) for row in pair_counts],
        "records_by_owner_shard": pair_counts,
        "record_count": sum(map(sum, pair_counts)),
    }


def _assert_cpu_cutoff_summary(selection, expected_total):
    """Validate generic K-cutoff accounting and donor destination boundaries."""
    if type(expected_total) is not int or expected_total < 1:
        raise ValueError("expected_total must be a positive integer")
    below = int(selection["selected_below_threshold"])
    at = int(selection["selected_at_threshold"])
    equal_available = sum(map(int, selection["equal_by_rank"]))
    destination_counts = [len(rows) for rows in selection["by_destination"]]
    boundaries = [
        (rank * expected_total + donor_gate.RANKS - 1) // donor_gate.RANKS
        for rank in range(donor_gate.RANKS + 1)
    ]
    expected_destination_counts = [
        boundaries[rank + 1] - boundaries[rank]
        for rank in range(donor_gate.RANKS)
    ]
    if (below < 0 or at < 0 or below + at != expected_total
            or at > equal_available
            or destination_counts != expected_destination_counts
            or int(selection["expected_threshold"]) < 0):
        raise AssertionError(
            "CPU cutoff oracle has inconsistent threshold or destination counts: "
            f"K={expected_total}, below/at={below}/{at}, "
            f"available_equal={equal_available}, destinations={destination_counts}, "
            f"expected={expected_destination_counts}")
    return {
        "selected_records": below + at,
        "selected_below_threshold": below,
        "selected_at_threshold": at,
        "destination_counts": destination_counts,
    }


def _restore_archived_history(frontier_archive, *, root_counts, move_count):
    """Rebuild the two published row-37 history layers from immutable archives."""
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore

    frontier_archive = Path(frontier_archive)
    paths = (
        frontier_archive.with_name("published-frontier-history-depth-01.npz"),
        frontier_archive,
    )
    history = RankHistoryStore(world_size=len(root_counts))
    previous_counts = tuple(map(int, root_counts))
    for layer, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as archive:
            depth = int(np.asarray(archive["depth"]).reshape(-1)[0])
            rank_ids = np.asarray(archive["frontier_rank_ids"])
            parents = np.asarray(archive["history_parent_indices"])
            routes = np.asarray(archive["history_route_packed"])
            counts = tuple(int(value) for value in archive["frontier_counts"])
        if (depth != layer + 1 or len(counts) != len(root_counts)
                or rank_ids.shape != parents.shape or rank_ids.shape != routes.shape
                or int(sum(counts)) != rank_ids.size
                or not np.array_equal(
                    rank_ids,
                    np.repeat(np.arange(len(counts), dtype=rank_ids.dtype), counts))):
            raise ValueError(f"published row-37 history archive {path.name} is malformed")
        records_by_rank = []
        for rank in range(len(counts)):
            indices = np.flatnonzero(rank_ids == rank)
            records = []
            for target, index in enumerate(indices):
                entry = HistoryEntry(int(parents[index]), int(routes[index]))
                source = entry.route_packed >> 16
                owner = (entry.route_packed >> 8) & 0xff
                move = entry.route_packed & 0xff
                if (source >= len(counts) or owner >= len(counts)
                        or entry.parent_idx >= previous_counts[source]
                        or move >= move_count):
                    raise ValueError("published row-37 history contains an invalid pointer")
                records.append((target, entry))
            records_by_rank.append(records)
        history.append_all_rank_layer(
            records_by_rank, target_counts=counts, depth=layer)
        previous_counts = counts
    return history, previous_counts


def _verify_published_history_capture(*, task, puzzle, frontier_archive,
                                      frontier_states, root_counts, selection,
                                      capture, zobrist, expected_count,
                                      progress_callback=None):
    """Verify saved device output against the ordered CPU selection and replay."""
    from tpu_beam_search.beam_history import HistoryEntry, reconstruct_history
    from tpu_beam_search.beam_solution import replay_move_sequence
    from benchmarks.beam_cube555_scorer_frontier_physical_gate import (
        _hash128_children,
    )

    depth = np.asarray(capture["depth"])
    published_counts_array = np.asarray(capture["frontier_counts"])
    rank_ids = np.asarray(capture["frontier_rank_ids"])
    published_states = np.asarray(capture["frontier_states"])
    history_parents = np.asarray(capture["history_parent_indices"])
    history_routes = np.asarray(capture["history_route_packed"])
    if (depth.shape != (1,) or depth.dtype != np.uint32 or int(depth[0]) != 3
            or published_counts_array.shape != (4,)
            or published_counts_array.dtype != np.uint32):
        raise ValueError("published capture has an invalid depth/count ABI")
    published_counts = tuple(int(value) for value in published_counts_array)
    expected_counts = tuple(len(rows) for rows in selection["by_destination"])
    total = sum(published_counts)
    if (published_counts != expected_counts or total != expected_count
            or rank_ids.shape != (total,) or rank_ids.dtype != np.uint32
            or published_states.shape != (total, 150)
            or published_states.dtype != np.uint8
            or history_parents.shape != (total,)
            or history_parents.dtype != np.uint64
            or history_routes.shape != (total,)
            or history_routes.dtype != np.uint32):
        raise ValueError("published capture count/index arrays have invalid geometry")
    expected_rank_ids = np.repeat(np.arange(4, dtype=np.uint32), published_counts)
    if not np.array_equal(rank_ids, expected_rank_ids):
        raise ValueError("published capture rank IDs are not in destination order")

    history, restored_counts = _restore_archived_history(
        frontier_archive, root_counts=(1, 0, 0, 0),
        move_count=len(puzzle.move_names))
    if tuple(restored_counts) != tuple(root_counts):
        raise AssertionError("restored depth-2 counts differ from scorer frontier")
    final_records_by_rank = []
    cursor = 0
    for rank, count in enumerate(published_counts):
        records = []
        for target in range(count):
            index = cursor + target
            records.append((target, HistoryEntry(
                int(history_parents[index]), int(history_routes[index]))))
        final_records_by_rank.append(records)
        cursor += count
    replay_history = history.stage_all_rank_layer(
        final_records_by_rank, target_counts=published_counts, depth=2)

    rank_offsets = np.cumsum((0,) + tuple(root_counts[:-1]), dtype=np.int64)
    generators = np.asarray(puzzle.moves, dtype=np.int32)
    if generators.shape != (len(puzzle.move_names), 150):
        raise AssertionError("CPU replay generators must be int32 [moves,150]")
    all_selected_hashes = set()
    destinations = []
    replayed = 0
    ordinal_base = 0
    for destination, selected_rows in enumerate(selection["by_destination"]):
        destination_records = []
        offset = sum(published_counts[:destination])
        for target, (expected_record, ordinal) in enumerate(selected_rows):
            if int(ordinal) != ordinal_base + target:
                raise AssertionError("CPU selected records are not in ordered destination ranges")
            index = offset + target
            entry = replay_history.read_entry(destination, 2, target)
            expected_parent = int(expected_record[4]) | (int(expected_record[5]) << 32)
            expected_route = int(expected_record[7])
            if (entry.parent_idx != expected_parent
                    or entry.route_packed != expected_route):
                raise AssertionError(
                    f"published route/parent differs from the CPU oracle at "
                    f"{destination}:{target}")
            source = entry.route_packed >> 16
            s3_owner = (entry.route_packed >> 8) & 0xff
            move = entry.route_packed & 0xff
            if (source >= 4 or s3_owner >= 4 or move >= len(puzzle.move_names)
                    or entry.parent_idx >= root_counts[source]):
                raise ValueError("published route/parent points outside source frontier")
            parent_row = int(rank_offsets[source]) + entry.parent_idx
            if parent_row >= len(frontier_states):
                raise ValueError("published history parent exceeds depth-2 frontier")
            expected_child = np.asarray(
                frontier_states[parent_row][generators[move]], dtype=np.uint8)
            observed_child = published_states[index]
            if not np.array_equal(observed_child, expected_child):
                raise AssertionError(
                    f"published target bytes differ from parent/move at "
                    f"{destination}:{target}")
            observed_hash = tuple(map(int, _hash128_children(
                observed_child[None, :], zobrist)[0]))
            expected_hash = tuple(map(int, expected_record[:4]))
            if (observed_hash != expected_hash
                    or observed_hash in all_selected_hashes
                    or int(donor_gate._owner(observed_hash)) != s3_owner
                    or int(_hash_shard(observed_hash)) != _hash_shard(expected_hash)):
                raise AssertionError(
                    f"published target Hash128/owner is invalid at "
                    f"{destination}:{target}")
            all_selected_hashes.add(observed_hash)
            path = reconstruct_history(
                entry, depth=3, world_size=4,
                move_count=len(puzzle.move_names),
                read_entry=replay_history.read_entry)
            replay = replay_move_sequence(
                task.initial_state, generators, path.moves, observed_child)
            if (not replay.reached_goal
                    or not np.array_equal(
                        np.asarray(replay.final_state, dtype=np.uint8), observed_child)):
                raise AssertionError(
                    f"published history does not replay to its state bytes at "
                    f"{destination}:{target}")
            replayed += 1
            if progress_callback is not None and replayed % 100 == 0:
                progress_callback(replayed)
            destination_records.append({
                "ordinal": int(ordinal),
                "source_rank": int(source),
                "s3_owner": int(s3_owner),
                "published_destination": int(destination),
                "shard": int(_hash_shard(observed_hash)),
                "parent_idx": int(entry.parent_idx),
                "move": int(move),
                "score_key": int(expected_record[6]),
                "hash128": list(observed_hash),
                "path_move_ids": list(path.moves),
                "cross_owner_publication": s3_owner != destination,
            })
        destinations.append({
            "rank": destination,
            "count": len(selected_rows),
            "records": destination_records,
        })
        ordinal_base += len(selected_rows)
    if replayed != expected_count or len(all_selected_hashes) != expected_count:
        raise AssertionError("published history is incomplete or has duplicate Hash128")
    if any(len(layers) != 3 for layers in replay_history._layers):
        raise AssertionError("published history did not restore three complete layers")
    return {
        "published_depth": 3,
        "replayed_records": replayed,
        "destination_counts": list(published_counts),
        "unique_hashes": len(all_selected_hashes),
        "destinations": destinations,
        "history_layer_count_by_rank": [len(layers) for layers in replay_history._layers],
        "replay_contract": "saved frontier/history + CPU ordered records + int32 permutations",
    }


def _cpu_preflight_three_layer_replay(*, task, puzzle, frontier_archive,
                                     frontier_states, root_counts, selection,
                                     zobrist):
    """Build the CPU-selected capture and send it through the shared verifier."""
    rank_offsets = np.cumsum((0,) + tuple(root_counts[:-1]), dtype=np.int64)
    generators = np.asarray(puzzle.moves, dtype=np.int32)
    published_counts = tuple(len(rows) for rows in selection["by_destination"])
    states, parents, routes = [], [], []
    for selected_rows in selection["by_destination"]:
        for record, _ in selected_rows:
            parent = int(record[4]) | (int(record[5]) << 32)
            route = int(record[7])
            source, move = route >> 16, route & 0xff
            row = int(rank_offsets[source]) + parent
            states.append(np.asarray(frontier_states[row][generators[move]], np.uint8))
            parents.append(parent)
            routes.append(route)
    capture = {
        "depth": np.asarray([3], dtype=np.uint32),
        "frontier_counts": np.asarray(published_counts, dtype=np.uint32),
        "frontier_rank_ids": np.repeat(
            np.arange(4, dtype=np.uint32), published_counts),
        "frontier_states": np.asarray(states, dtype=np.uint8),
        "history_parent_indices": np.asarray(parents, dtype=np.uint64),
        "history_route_packed": np.asarray(routes, dtype=np.uint32),
    }
    result = _verify_published_history_capture(
        task=task, puzzle=puzzle, frontier_archive=frontier_archive,
        frontier_states=frontier_states, root_counts=root_counts,
        selection=selection, capture=capture, zobrist=zobrist,
        expected_count=sum(published_counts))
    return {
        "status": "passed",
        **{key: result[key] for key in (
            "published_depth", "replayed_records", "destination_counts",
            "unique_hashes", "history_layer_count_by_rank", "replay_contract")},
    }

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "beam_cube555_fixed_key_cutoff_physical_gate.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8")
    temporary.replace(target)
    return target


def _capture_published_frontier_history(published, output, *, prefix):
    """Persist device publication bytes and history before host assertions."""
    if published is None:
        return None
    depth = int(published.depth)
    if depth < 1:
        return None
    counts = tuple(map(int, published.counts))
    rank_count = len(counts)
    states = np.concatenate([
        np.asarray(published.frontiers[rank])[:counts[rank], :150]
        for rank in range(rank_count)
    ], axis=0)
    rank_ids = np.repeat(np.arange(rank_count, dtype=np.uint32), counts)
    parents = []
    routes = []
    layer = depth - 1
    for rank, count in enumerate(counts):
        entries = [published.history.read_entry(rank, layer, target)
                   for target in range(count)]
        parents.append(np.asarray(
            [entry.parent_idx for entry in entries], dtype=np.uint64))
        routes.append(np.asarray(
            [entry.route_packed for entry in entries], dtype=np.uint32))
    history_parents = np.concatenate(parents) if parents else np.zeros((0,), np.uint64)
    history_routes = np.concatenate(routes) if routes else np.zeros((0,), np.uint32)
    path = Path(output) / f"{prefix}-depth-{depth:02d}-published-frontier-history.npz"
    np.savez_compressed(
        path,
        depth=np.asarray([depth], dtype=np.uint32),
        frontier_counts=np.asarray(counts, dtype=np.uint32),
        frontier_rank_ids=rank_ids,
        frontier_states=states,
        history_parent_indices=history_parents,
        history_route_packed=history_routes,
    )
    return {
        "artifact": path,
        "artifact_sha256": sha256_file(path),
        "depth": depth,
        "counts": list(counts),
        "frontier_state_shape": list(states.shape),
        "history_entries": int(history_parents.size),
    }


def run_gate(*, frontier_archive, score_archive, dataset, output,
             source_head="unknown", source_bundle_sha256="unknown",
             beam_count=1000, producer_only=False, bank_capacity=None,
             receive_capacity=None):
    """Run one complete physical depth with the captured production keys."""
    from benchmarks.beam_cube555_model_search_physical_gate import (
        load_competition_task,
        make_zobrist_table,
        sha256_file as model_sha256_file,
    )
    from benchmarks.beam_cube555_scorer_frontier_physical_gate import (
        _hash128_children,
        numpy_score_keys,
    )
    from benchmarks.layernorm_quality import load_puzzle

    if bank_capacity is not None:
        if (type(bank_capacity) is not int or bank_capacity < 128
                or bank_capacity & (bank_capacity - 1)):
            raise ValueError("bank_capacity must be a power of two >= 128")
        donor_gate.BANK_CAPACITY = bank_capacity
    if receive_capacity is not None:
        max_receive = (donor_gate.RANKS - 1) * donor_gate.CANDIDATE_CAPACITY
        if (type(receive_capacity) is not int
                or not 0 <= receive_capacity <= max_receive):
            raise ValueError(
                f"receive_capacity must be in [0,{max_receive}] for this geometry")
        donor_gate.RECEIVE_CAPACITY = receive_capacity
    if (type(beam_count) is not int or beam_count <= 0
            or beam_count > donor_gate.FRONTIER_CAPACITY):
        raise ValueError("beam_count exceeds the configured published frontier")
    required_reservation = (
        donor_gate.CANDIDATE_CAPACITY + donor_gate.RECEIVE_CAPACITY + beam_count)
    if donor_gate.BANK_CAPACITY < required_reservation:
        raise ValueError(
            f"bank capacity {donor_gate.BANK_CAPACITY} is below the required "
            f"candidate+incoming+resident reservation {required_reservation}")

    frontier_archive = Path(frontier_archive).resolve()
    score_archive = Path(score_archive).resolve()
    dataset = Path(dataset).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    frontier_sha = sha256_file(frontier_archive)
    scores_sha = sha256_file(score_archive)
    root = Path(__file__).resolve().parents[1]
    puzzle_path = dataset / "model" / "puzzle_info.json"
    test_csv = dataset / "competition" / "test.csv"

    report = {
        "status": "running",
        "exact": False,
        "stage": "host_preflight",
        "source_head": source_head,
        "source_bundle_sha256": source_bundle_sha256,
        "donor_head": "7a64b79524ec0a81d7fa8c08bf0082639a9a8a40",
        "scope": (
            "one physical v5e-4 depth from the published row-37 depth-2 frontier; "
            "fixed production TPU score keys; exact producer S2, source-ring S3, "
            "owner/shard A/B, request-2 threshold, ordered top-k, materialization, "
            "balanced destination and history replay; scorer drift is out of scope"
        ),
        "inputs": {
            "frontier_archive": frontier_archive.name,
            "frontier_archive_sha256": frontier_sha,
            "score_archive": score_archive.name,
            "score_archive_sha256": scores_sha,
            "puzzle_info_sha256": sha256_file(puzzle_path),
            "competition_test_sha256": sha256_file(test_csv),
            "benchmark_sha256": sha256_file(Path(__file__).resolve()),
            "beam_collector_sha256": sha256_file(
                root / "src" / "tpu_beam_search" / "beam_collector.py"),
            "beam_stream2_sha256": sha256_file(
                root / "src" / "tpu_beam_search" / "beam_stream2.py"),
            "beam_final_selection_sha256": sha256_file(
                root / "src" / "tpu_beam_search" / "beam_final_selection.py"),
        },
        "configuration": {
            "source_depth": 2,
            "published_depth": 3,
            "beam_count": int(beam_count),
            "final_selection_kmax": int(beam_count),
            "final_selection_capacity": max(128, 1 << (int(beam_count) - 1).bit_length()),
            "stop_on_found": False,
            "k1_bfs_touch": False,
            "score_key_source": "captured production TPU BF16 keys from scorer frontier gate",
            "producer_only_diagnostic": bool(producer_only),
            "parents_per_rank_per_ring": 256,
            "candidate_capacity": donor_gate.CANDIDATE_CAPACITY,
            "bank_capacity": donor_gate.BANK_CAPACITY,
            "receive_capacity": donor_gate.RECEIVE_CAPACITY,
            "round_reservation_required": required_reservation,
            "logical_shards_per_rank": donor_gate.SHARD_COUNT,
            "state_len": 150,
            "state_storage_width": 160,
            "zobrist_seed": 0x555E4,
        },
    }
    _save_report(report, output)
    try:
        for path in (frontier_archive, score_archive, puzzle_path, test_csv):
            if not path.is_file():
                raise FileNotFoundError(path)
        puzzle = load_puzzle(puzzle_path, state_len=150, move_count=30)
        task = load_competition_task(test_csv, puzzle, initial_state_id=37,
                                     solution_depth=3)
        if task.known_solution is None:
            raise AssertionError("row 37 no longer has a depth-3 CPU solution")
        generators = np.tile(np.arange(160, dtype=np.int32), (30, 1))
        generators[:, :150] = puzzle.moves
        central = np.zeros((160,), dtype=np.uint8)
        central[:150] = puzzle.solved
        zobrist = make_zobrist_table(
            state_width=160, class_count=150, active_positions=150,
            seed=0x555E4)

        with np.load(frontier_archive, allow_pickle=False) as archive:
            frontier_data = {name: archive[name] for name in archive.files}
        with np.load(score_archive, allow_pickle=False) as archive:
            score_data = {name: archive[name] for name in archive.files}
        counts = tuple(int(value) for value in frontier_data["frontier_counts"])
        parent_states = np.asarray(frontier_data["frontier_states"])
        parent_rank_ids = np.asarray(score_data["parent_rank_ids"])
        parent_local_indices = np.asarray(score_data["parent_local_indices"])
        score_parent_states = np.asarray(score_data["parent_states"])
        score_keys = np.asarray(score_data["tpu_keys"])
        candidate_identities = np.asarray(score_data["candidate_identities"])
        candidate_hashes = np.asarray(score_data["candidate_hash128"])
        tpu_scores = np.asarray(score_data["tpu_scores"])
        if (len(counts) != 4 or sum(counts) != 736
                or counts != (184, 184, 184, 184)
                or int(np.asarray(frontier_data["depth"]).reshape(-1)[0]) != 2):
            raise ValueError(f"row-37 depth-2 frontier geometry changed: {counts}")
        if (parent_states.shape != (736, 150) or parent_states.dtype != np.uint8
                or score_parent_states.shape != parent_states.shape
                or score_parent_states.dtype != np.uint8
                or not np.array_equal(parent_states, score_parent_states)):
            raise ValueError("captured scorer parents differ from published depth-2 frontier")
        if (score_keys.shape != (736, 30) or score_keys.dtype != np.uint32
                or tpu_scores.shape != (736, 30)
                or candidate_hashes.shape != (22080, 4)
                or candidate_identities.shape != (22080, 3)):
            raise ValueError("captured scorer archive has invalid row-37 geometry")
        if not np.array_equal(score_keys, numpy_score_keys(tpu_scores)):
            raise ValueError("captured TPU score keys do not match captured TPU outputs")

        expected_parent_ranks = np.repeat(np.arange(4, dtype=np.uint32), counts)
        expected_parent_locals = np.concatenate([
            np.arange(count, dtype=np.uint32) for count in counts])
        if (not np.array_equal(parent_rank_ids, expected_parent_ranks)
                or not np.array_equal(parent_local_indices, expected_parent_locals)):
            raise ValueError("captured scorer parent order differs from published rank order")
        expected_identities = np.stack((
            np.repeat(expected_parent_ranks, 30),
            np.repeat(expected_parent_locals, 30),
            np.tile(np.arange(30, dtype=np.uint32), 736),
        ), axis=1)
        if not np.array_equal(candidate_identities, expected_identities):
            raise ValueError("captured candidate identities are not rank/parent/action ordered")
        candidate_parent_rows = (
            candidate_identities[:, 0].astype(np.int64) * 184
            + candidate_identities[:, 1].astype(np.int64))
        candidate_states = np.take(score_parent_states, candidate_parent_rows, axis=0)
        candidate_states = np.take_along_axis(
            candidate_states,
            np.broadcast_to(puzzle.moves[candidate_identities[:, 2]],
                            candidate_states.shape),
            axis=1)
        if "candidate_states" in score_data and not np.array_equal(
                candidate_states, score_data["candidate_states"]):
            raise ValueError("captured candidate state bytes do not replay from parent/action")
        observed_hashes = _hash128_children(candidate_states, zobrist)
        if not np.array_equal(observed_hashes, candidate_hashes):
            raise ValueError("captured Hash128 values differ from independent state replay")
        rows_per_rank = 256
        fixed_tiles = pack_fixed_score_tiles(
            score_keys, parent_rank_ids, parent_local_indices,
            np.asarray(counts, dtype=np.uint32), move_count=30,
            rows_per_rank=rows_per_rank)
        if fixed_tiles.shape != (1024, 30):
            raise AssertionError("fixed score tile ABI is not [4*256,30]")

        candidate_records = []
        for index, identity in enumerate(candidate_identities):
            source, parent_index, move = (int(value) for value in identity)
            candidate_records.append({
                "hash128": tuple(int(value) for value in candidate_hashes[index]),
                "source_rank": source,
                "parent_idx": parent_index,
                "move": move,
                "candidate_id": parent_index * 30 + move,
                "score_key": int(score_keys[source * 184 + parent_index, move]),
            })
        s3_oracle = _cpu_source_ring_oracle(candidate_records)
        selection = _cpu_select_unique_final_records(
            s3_oracle["records_by_owner"], expected_total=beam_count)
        if (len(candidate_records) != 22080
                or s3_oracle["distinct_hash_count_after_source_ring_dedup"] != 17790
                or s3_oracle["cross_source_duplicate_hash_count"] != 2410):
            raise AssertionError("captured row-37 fixed-key S3 oracle counts changed")
        cutoff_summary = _assert_cpu_cutoff_summary(selection, beam_count)
        if (beam_count == 1000
                and (selection["expected_threshold"] != 6272
                     or selection["selected_below_threshold"] != 990
                     or selection["selected_at_threshold"] != 10)):
            raise AssertionError("captured row-37 K=1000 cutoff/tie oracle changed")
        report["status"] = "preflight_passed"
        report["stage"] = "physical_tpu"
        report["task"] = {
            "initial_state_id": 37,
            "initial_state_sha256": hashlib.sha256(task.initial_state.tobytes()).hexdigest(),
            "known_solution_move_ids": list(task.known_solution),
            "known_solution_move_names": [puzzle.move_names[i] for i in task.known_solution],
        }
        report["oracle"] = {
            "input_candidates": len(candidate_records),
            "candidate_identity_order": "source rank, local parent index, move ID",
            "source_ring_winners": len(s3_oracle["source_ring_winners"]),
            "cross_source_duplicate_hashes": s3_oracle[
                "cross_source_duplicate_hash_count"],
            "global_unique_after_owner_shard_ab_dedup": selection[
                "pre_cap_unique_records"],
            "exact_threshold": selection["expected_threshold"],
            "unique_records_below_threshold": selection["selected_below_threshold"],
            "equal_records_available_by_owner": selection["equal_by_rank"],
            "equal_records_selected": selection["selected_at_threshold"],
            "selected_records": cutoff_summary["selected_records"],
            "selected_by_destination": [
                len(rows) for rows in selection["by_destination"]],
            "cross_owner_routes_after_balancing": selection["cross_owner_routes"],
            "s3_winner_rule": "minimum (score_key, original ring payload ID) per source/hash",
            "a_b_winner_rule": "pinned donor final A/B Hash128 duplicate order",
            "cutoff_tie_rule": "owner, shard, Hash128 high64 then low64",
        }
        report["score_keys_sha256"] = hashlib.sha256(score_keys.tobytes()).hexdigest()
        report["stage"] = "cpu_history_replay_preflight"
        report["cpu_history_replay_preflight"] = _cpu_preflight_three_layer_replay(
            task=task,
            puzzle=puzzle,
            frontier_archive=frontier_archive,
            frontier_states=parent_states,
            root_counts=counts,
            selection=selection,
            zobrist=zobrist,
        )
        report["receipts"] = {
            "cpu_preflight": {
                "stage": "cpu_history_replay_preflight",
                "status": "passed",
                "replayed_records": report["cpu_history_replay_preflight"][
                    "replayed_records"],
            }
        }
        report["stage"] = "physical_tpu"
        _save_report(report, output)

        import jax
        import jax.numpy as jnp

        from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
        from tpu_beam_search.beam_depth_driver import (
            initialize_candidate_round_state,
            make_sharded_search_calls,
            run_sharded_beam_depth,
        )
        from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
        from tpu_beam_search.beam_final_publication import PublishedBeamDepth
        from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs

        devices = jax.devices()
        if len(devices) != 4 or any(device.platform != "tpu" for device in devices):
            raise RuntimeError("requires the existing physical TPU v5e-4")
        mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
        P = jax.sharding.PartitionSpec
        replicated = jax.sharding.NamedSharding(mesh, P())
        frontier_capacity = donor_gate.FRONTIER_CAPACITY
        frontier_storage = np.zeros((4, frontier_capacity, 160), np.uint8)
        archive_rank_ids = np.asarray(frontier_data["frontier_rank_ids"])
        for rank, count in enumerate(counts):
            states = parent_states[archive_rank_ids == rank]
            if states.shape != (count, 150):
                raise ValueError(f"frontier archive rank {rank} state count changed")
            frontier_storage[rank, :count, :150] = states

        history, previous_counts = _restore_archived_history(
            frontier_archive, root_counts=(1, 0, 0, 0), move_count=30)
        if previous_counts != counts or any(len(layers) != 2 for layers in history._layers):
            raise ValueError("restored parent history is not aligned to depth 2")
        frontiers = tuple(jax.device_put(frontier_storage[rank], devices[rank])
                          for rank in range(4))
        current = PublishedBeamDepth(2, frontiers, counts, history)

        weights = jax.device_put(np.zeros((1,), np.float32), replicated)
        generators_device = jax.device_put(generators, replicated)
        central_device = jax.device_put(central, replicated)
        zobrist_device = jax.device_put(zobrist, replicated)
        beam_values = np.zeros((2, 128), np.uint32)
        beam_values[0, 0] = np.uint32(beam_count)
        beam = jax.device_put(beam_values, replicated)
        force = jax.device_put(np.asarray([0], np.uint32), replicated)
        neutral_values = np.zeros((8, donor_gate.CANDIDATE_CAPACITY), np.uint32)
        neutral_values[6] = np.uint32(0xFFFFFFFF)
        neutral = jax.device_put(neutral_values, replicated)
        fixed_tile_device = jax.device_put(
            fixed_tiles, jax.sharding.NamedSharding(mesh, P("core", None)))

        class CapturingPool(CandidateOuterRingPool):
            capture = None

            def publish_ready(self, *, epoch, ring):
                self.capture = {
                    "epoch": epoch,
                    "words": np.asarray(jax.device_get(ring.batch.words)),
                    "payload": np.asarray(jax.device_get(ring.batch.payload)),
                    "count": np.asarray(jax.device_get(ring.batch.count)),
                    "valid_mask": np.asarray(jax.device_get(ring.valid_mask)),
                    "live_count": np.asarray(jax.device_get(ring.live_count)),
                    "batch_error": np.asarray(jax.device_get(ring.batch.error)),
                    "ring_error": np.asarray(jax.device_get(ring.error)),
                }
                return super().publish_ready(epoch=epoch, ring=ring)

        pool = CapturingPool(
            ring_count=donor_gate.RING_COUNT,
            candidate_capacity=donor_gate.CANDIDATE_CAPACITY,
            rank_count=4)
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
            resident_reserve=beam_count,
            max_beam_count=beam_count,
            parents_per_slot=donor_gate.PARENTS_PER_SLOT,
            slot_count=donor_gate.SLOT_COUNT,
            move_count=30,
            state_len=150,
            weights_example=weights,
            score_ring=lambda states, runtime_weights: fixed_tile_device,
            receive_capacity=donor_gate.RECEIVE_CAPACITY,
            score_scale=1024,
            score_max_q=300.0,
            interpret=False,
        )
        state_specs = candidate_round_state_specs()
        round_state = initialize_candidate_round_state(donor_gate._empty_round_state())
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
        final_specs = FinalMaterializationState(*(P("core") for _ in range(7)))
        materialization = jax.device_put(
            materialization,
            jax.tree.map(lambda spec: jax.sharding.NamedSharding(mesh, spec), final_specs))
        start = time.perf_counter()
        if producer_only:
            frontier_device = jax.device_put(
                frontier_storage,
                jax.sharding.NamedSharding(mesh, P("core", None, None)))
            rank_counts_device = jax.device_put(
                np.asarray(counts, np.uint32), replicated)
            ring_index_device = jax.device_put(np.asarray([0], np.uint32), replicated)
            ring = calls.frontier_calls.producer(
                frontier_device, rank_counts_device, ring_index_device,
                weights, generators_device, central_device, zobrist_device,
                None, None)
            jax.block_until_ready(ring)
            pool.capture = {
                "epoch": 0,
                "words": np.asarray(jax.device_get(ring.batch.words)),
                "payload": np.asarray(jax.device_get(ring.batch.payload)),
                "count": np.asarray(jax.device_get(ring.batch.count)),
                "valid_mask": np.asarray(jax.device_get(ring.valid_mask)),
                "live_count": np.asarray(jax.device_get(ring.live_count)),
                "batch_error": np.asarray(jax.device_get(ring.batch.error)),
                "ring_error": np.asarray(jax.device_get(ring.error)),
            }
            result = None
        else:
            result = run_sharded_beam_depth(
                current, calls.frontier_calls, pool, round_state,
                calls.final_depth_call, materialization, weights,
                generators_device, central_device, zobrist_device,
                beam=beam, force=force, neutral=neutral,
                parents_per_slot=donor_gate.PARENTS_PER_SLOT,
                slot_count=donor_gate.SLOT_COUNT)
            jax.block_until_ready((result.published.frontiers, result.round_state))
        elapsed = time.perf_counter() - start
        publication_capture = _capture_published_frontier_history(
            None if result is None else result.published,
            output, prefix="row37")
        if publication_capture is not None:
            publication_capture_path = publication_capture["artifact"]
            publication_capture_sha = publication_capture["artifact_sha256"]
            report["device_publication_capture"] = {
                key: value for key, value in publication_capture.items()
                if key != "artifact"
            }
            report["stage"] = "device_publication_captured"
            _save_report(report, output)
        if pool.capture is None or pool.capture["epoch"] != 0:
            raise AssertionError("the physical run did not produce its expected first ring")
        capture = pool.capture
        words, payload = capture["words"], capture["payload"]
        candidate_capture_path = output / "row37-depth-03-fixed-key-candidates.npz"
        owners = np.asarray([donor_gate._owner(row["hash128"])
                             for row in candidate_records], np.uint32)
        shards = np.asarray([_hash_shard(row["hash128"])
                             for row in candidate_records], np.uint32)
        np.savez_compressed(
            candidate_capture_path,
            hash128=candidate_hashes,
            owner=owners,
            shard=shards,
            source_rank=candidate_identities[:, 0],
            parent_idx=candidate_identities[:, 1],
            move=candidate_identities[:, 2],
            score_key=score_keys.reshape(-1),
            candidate_id=(candidate_identities[:, 1] * np.uint32(30)
                          + candidate_identities[:, 2]),
            words=words,
            payload=payload,
            count=capture["count"],
            valid_mask=capture["valid_mask"],
            live_count=capture["live_count"],
            batch_error=capture["batch_error"],
            ring_error=capture["ring_error"],
        )
        candidate_capture_sha = sha256_file(candidate_capture_path)
        batch_error_lane0 = capture["batch_error"][:, :, 0].tolist()
        ring_error_lane0 = capture["ring_error"][:, :, 0].tolist()
        live_count_lane0 = capture["live_count"][:, :, 0].tolist()
        report["s2_producer_capture"] = {
            "artifact": candidate_capture_path.name,
            "artifact_sha256": candidate_capture_sha,
            "batch_error_lane0": batch_error_lane0,
            "ring_error_lane0": ring_error_lane0,
            "live_count_lane0": live_count_lane0,
            "padded_count_by_rank": capture["count"][:, 0].tolist(),
            "valid_count_by_rank": [
                int(np.count_nonzero(capture["valid_mask"][rank, 0]))
                for rank in range(4)],
        }
        _save_report(report, output)
        producer_failed = (_producer_has_error(capture["batch_error"])
                           or _producer_has_error(capture["ring_error"]))
        if producer_only and producer_failed:
            report["status"] = "producer_capture_with_error"
            report["stage"] = "producer_only"
            report["exact"] = False
            report["physical_run_seconds"] = elapsed
            _save_report(report, output)
            print(json.dumps({
                "status": report["status"],
                "seconds": elapsed,
                "batch_error_lane0": batch_error_lane0,
                "ring_error_lane0": ring_error_lane0,
                "live_count_lane0": live_count_lane0,
            }, sort_keys=True), flush=True)
            return report
        valid = capture["valid_mask"][:, 0] != 0
        expected_valid_count = list(counts[i] * 30 for i in range(4))
        actual_valid_count = [int(np.count_nonzero(valid[rank])) for rank in range(4)]
        if actual_valid_count != expected_valid_count:
            raise AssertionError(f"S2 live counts differ: {actual_valid_count}")
        for source, parent_index, move in candidate_identities.astype(np.int64):
            lane = int(parent_index) * 30 + int(move)
            key_row = int(source) * 184 + int(parent_index)
            expected_route = int(move)
            observed = (
                tuple(int(x) for x in words[source, :4, lane]),
                int(words[source, 4, lane]), int(words[source, 5, lane]),
                int(words[source, 6, lane]), int(words[source, 7, lane]),
                int(payload[source, 0, lane]), int(capture["valid_mask"][source, 0, lane]),
            )
            expected = (
                tuple(int(x) for x in candidate_hashes[
                    (int(source) * 184 + int(parent_index)) * 30 + int(move)]),
                int(parent_index), 0, int(score_keys[key_row, int(move)]),
                expected_route, lane, 1,
            )
            if observed != expected:
                raise AssertionError(
                    f"physical S2 record mismatch at source={source} parent={parent_index} "
                    f"move={move}: {observed} != {expected}")
        for source in range(4):
            live_prefix = counts[source] * 30
            if np.any(valid[source, live_prefix:]):
                raise AssertionError(f"source rank {source} has live S2 padding")
        if producer_failed:
            raise AssertionError(
                "physical S2 producer reported an error: "
                f"batch={batch_error_lane0} ring={ring_error_lane0}")

        report.setdefault("receipts", {})["producer"] = {
            "stage": "s2_complete",
            "status": "passed",
            "exact_records": len(candidate_records),
            "capture_sha256": candidate_capture_sha,
            "live_candidates_by_source": actual_valid_count,
        }
        report["stage"] = "s2_complete"
        _save_report(report, output)

        if producer_only:
            report["status"] = "producer_capture_complete"
            report["stage"] = "producer_only"
            report["exact"] = True
            report["physical_run_seconds"] = elapsed
            report["input_geometry"] = {
                "rank_parent_counts": list(counts),
                "parent_tiles_shape": [1024, 160],
                "fixed_score_tiles_shape": list(fixed_tiles.shape),
                "live_candidates_by_source": actual_valid_count,
                "captured_s2_records_exact": True,
            }
            _save_report(report, output)
            print(json.dumps({
                "status": report["status"],
                "exact": report["exact"],
                "seconds": elapsed,
                "live_candidates": sum(actual_valid_count),
                "candidate_capture_sha256": candidate_capture_sha,
            }, sort_keys=True), flush=True)
            return report

        report["stage"] = "final_device_validation"
        _save_report(report, output)
        if result.status != "published" or result.published.depth != 3:
            raise AssertionError(
                f"expected exact publication depth 3, got {result.status}/"
                f"{result.published.depth}")
        if result.final_outputs is None:
            raise AssertionError("request-2 finalization omitted diagnostics")
        thresholds = np.asarray(result.final_outputs.exact_threshold).tolist()
        if thresholds != [selection["expected_threshold"]] * 4:
            raise AssertionError(f"TPU exact threshold differs: {thresholds}")
        phase_counts = np.asarray(result.final_outputs.selection_counts)
        actual_less = phase_counts[0, :4].astype(np.uint64).tolist()
        actual_equal = phase_counts[1, :4].astype(np.uint64).tolist()
        if actual_less != selection["less_by_rank"]:
            raise AssertionError(f"below-cutoff owner counts differ: {actual_less}")
        if actual_equal != selection["equal_by_rank"]:
            raise AssertionError(f"at-cutoff owner counts differ: {actual_equal}")
        target_counts = np.asarray(result.final_outputs.target_counts).tolist()
        expected_destination_counts = cutoff_summary["destination_counts"]
        if (target_counts != expected_destination_counts
                or tuple(result.published.counts) != tuple(expected_destination_counts)):
            raise AssertionError(
                f"balanced output counts differ: actual={target_counts}/"
                f"{result.published.counts}, expected={expected_destination_counts}")
        for name in (
                "materialization_error", "response_error", "history_error",
                "selection_error", "delivery_error", "prior_error", "flush_error"):
            if np.any(np.asarray(getattr(result.final_outputs, name))):
                raise AssertionError(f"final stage reported {name}")

        expected_ab = _cpu_deduplicate_final_records(s3_oracle["records_by_owner"])
        expected_bank_records = sorted(value[1][0] for value in expected_ab.values())
        actual_bank_records = []
        actual_records_by_pair = {}
        streams = result.round_state.streams
        a = np.asarray(streams.a)
        b = np.asarray(streams.b)
        controls = np.asarray(streams.controls)
        bank_counts = []
        for owner in range(4):
            owner_count = 0
            for shard in range(donor_gate.SHARD_COUNT):
                control = controls[owner, shard]
                count_a = int(control[0, 0]) + int(control[2, 0])
                count_b = int(control[1, 0]) + int(control[3, 0])
                if count_a > donor_gate.BANK_CAPACITY or count_b > donor_gate.BANK_CAPACITY:
                    raise AssertionError("physical A/B bank exceeded its capacity")
                pair_records = [
                    tuple(map(int, row)) for row in a[owner, shard, :, :count_a].T]
                pair_records.extend(
                    tuple(map(int, row)) for row in b[owner, shard, :, :count_b].T)
                actual_records_by_pair[(owner, shard)] = pair_records
                actual_bank_records.extend(pair_records)
                owner_count += count_a + count_b
            bank_counts.append(owner_count)
        expected_records_by_pair = {}
        for (owner, shard, _), (_, (record, _)) in expected_ab.items():
            expected_records_by_pair.setdefault((owner, shard), []).append(record)
        pair_audit = _assert_ab_records_by_owner_shard(
            actual_records_by_pair, expected_records_by_pair)
        if sorted(actual_bank_records) != expected_bank_records:
            raise AssertionError(
                f"A/B banks differ from exact source/owner oracle: "
                f"actual={len(actual_bank_records)} expected={len(expected_bank_records)}")
        if sum(bank_counts) != len(expected_bank_records):
            raise AssertionError("A/B bank counts do not cover the deduplicated record set")
        report["physical_ab"] = {
            "unique_records_before_final_cutoff": len(actual_bank_records),
            "records_by_owner": bank_counts,
            "records_by_owner_shard": pair_audit["records_by_owner_shard"],
            "exact_cpu_record_multiset_match_by_owner_shard": True,
        }
        report.setdefault("receipts", {})["a_b"] = {
            "stage": "a_b_complete",
            "status": "passed",
            "exact_owner_shard_records": len(actual_bank_records),
            "records_by_owner_shard": pair_audit["records_by_owner_shard"],
        }
        report["stage"] = "a_b_complete"
        _save_report(report, output)

        published = result.published
        if publication_capture is None:
            raise AssertionError("device publication capture was not persisted")
        publication_counts = tuple(publication_capture["counts"])
        report["status"] = "published_before_replay"
        report["stage"] = "host_replay"
        report["physical_publication_capture"] = {
            "artifact": Path(publication_capture_path).name,
            "artifact_sha256": publication_capture_sha,
            "depth": publication_capture["depth"],
            "counts": list(publication_counts),
            "frontier_state_shape": publication_capture["frontier_state_shape"],
            "history_entries": publication_capture["history_entries"],
        }
        report.setdefault("receipts", {}).update({
            "device_publication": {
                "stage": "device_publication_complete",
                "status": "passed",
                "capture_sha256": publication_capture_sha,
                "depth": published.depth,
                "counts": list(publication_counts),
            },
            "host_replay": {
                "stage": "host_replay",
                "status": "running",
                "replayed_records": 0,
                "expected_records": int(beam_count),
            },
        })
        report["stage"] = "host_replay"
        _save_report(report, output)
        def update_replay_progress(replayed):
            report["receipts"]["host_replay"].update(
                {"status": "running", "replayed_records": int(replayed)})
            _save_report(report, output)

        with np.load(publication_capture_path, allow_pickle=False) as archive:
            publication_capture = {name: archive[name] for name in archive.files}
        replay_started = time.perf_counter()
        publication_verification = _verify_published_history_capture(
            task=task,
            puzzle=puzzle,
            frontier_archive=frontier_archive,
            frontier_states=parent_states,
            root_counts=counts,
            selection=selection,
            capture=publication_capture,
            zobrist=zobrist,
            expected_count=beam_count,
            progress_callback=update_replay_progress,
        )
        history_replays = publication_verification["replayed_records"]
        host_replay_seconds = time.perf_counter() - replay_started
        destinations = publication_verification["destinations"]
        unique_selected_hashes = publication_verification["unique_hashes"]
        report["receipts"]["host_replay"].update({
            "status": "passed",
            "replayed_records": history_replays,
            "unique_hashes": unique_selected_hashes,
            "seconds": host_replay_seconds,
        })
        report["stage"] = "post_replay_drain"
        _save_report(report, output)
        for layers in published.history._layers:
            if len(layers) != 3:
                raise AssertionError("published history did not retain all three layers")
        if any(state != "Free" for _, state in pool.snapshot()) or pool.next_epoch != 1:
            raise AssertionError(f"outer ring did not drain cleanly: {pool.snapshot()}")
        errors = np.asarray(result.round_state.error)[:, 0, 0].tolist()
        stops = np.asarray(result.round_state.stop)[:, 0, 0].tolist()
        if any(errors) or any(stops):
            raise AssertionError(f"terminal controls changed: {errors}/{stops}")

        report.update({
            "status": "complete",
            "stage": "complete",
            "exact": True,
            "devices": [
                {"id": d.id, "kind": d.device_kind,
                 "process_index": d.process_index, "platform": d.platform}
                for d in devices],
            "runtime_versions": {
                "jax": jax.__version__,
                "jaxlib": __import__("jaxlib").__version__,
                "numpy": np.__version__,
            },
            "physical_run_seconds": elapsed,
            "timing": {
                "jax_driver_compile_device_execution_and_drain_seconds": elapsed,
                "host_history_replay_seconds": host_replay_seconds,
                "compile_separated_from_device_drain": False,
            },
            "input_geometry": {
                "rank_parent_counts": list(counts),
                "parent_tiles_shape": [1024, 160],
                "fixed_score_tiles_shape": list(fixed_tiles.shape),
                "live_candidates_by_source": actual_valid_count,
                "padded_candidate_slots_per_source": [8192 - x for x in expected_valid_count],
                "captured_s2_records_exact": True,
            },
            "physical_ab": {
                "unique_records_before_final_cutoff": len(actual_bank_records),
                "records_by_owner": bank_counts,
            "records_by_owner_shard": pair_audit["records_by_owner_shard"],
            "exact_cpu_record_multiset_match_by_owner_shard": True,
                "exact_cpu_record_set_match": True,
            },
            "publication": {
                "published_depth": published.depth,
                "published_counts": list(published.counts),
                "exact_threshold_by_rank": thresholds,
                "selected_below_threshold_by_owner": actual_less,
                "available_equal_threshold_by_owner": actual_equal,
                "selected_equal_threshold": selection["selected_at_threshold"],
                "destination_counts": target_counts,
                "history_replays": history_replays,
                "unique_selected_hashes": unique_selected_hashes,
                "outer_ring_next_epoch": pool.next_epoch,
                "outer_ring_snapshot": [list(x) for x in pool.snapshot()],
                "terminal_error": errors,
                "terminal_stop": stops,
                "destinations": destinations,
            },
            "cpu_host_replay": {
                key: publication_verification[key] for key in (
                    "published_depth", "replayed_records", "destination_counts",
                    "unique_hashes", "history_layer_count_by_rank", "replay_contract")
            },
            "artifacts": {
                "candidate_capture": candidate_capture_path.name,
                "candidate_capture_sha256": candidate_capture_sha,
                "published_frontier_history": publication_capture_path.name,
                "published_frontier_history_sha256": publication_capture_sha,
            },
        })
        _save_report(report, output)
        print(json.dumps({
            "status": report["status"],
            "exact": report["exact"],
            "physical_run_seconds": elapsed,
            "candidates": len(candidate_records),
            "threshold": selection["expected_threshold"],
            "unique_banks": len(actual_bank_records),
            "selected": history_replays,
            "candidate_capture_sha256": candidate_capture_sha,
        }, sort_keys=True), flush=True)
        return report
    except BaseException as error:
        report["status"] = "failed"
        failed_stage = report.get("stage", "physical_tpu")
        report["stage"] = failed_stage
        report["failure"] = {
            "stage": failed_stage,
            "type": type(error).__name__,
            "reason": str(error),
            "traceback": traceback.format_exc(),
        }
        _save_report(report, output)
        raise


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier-archive", required=True)
    parser.add_argument("--score-archive", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--source-bundle-sha256", default="unknown")
    parser.add_argument("--beam-count", type=int, default=1000)
    parser.add_argument("--bank-capacity", type=int, default=None)
    parser.add_argument("--receive-capacity", type=int, default=None)
    parser.add_argument("--producer-only", action="store_true")
    args = parser.parse_args()
    run_gate(
        frontier_archive=args.frontier_archive,
        score_archive=args.score_archive,
        dataset=args.dataset,
        output=args.output,
        source_head=args.source_head,
        source_bundle_sha256=args.source_bundle_sha256,
        beam_count=args.beam_count,
        producer_only=args.producer_only,
        bank_capacity=args.bank_capacity,
        receive_capacity=args.receive_capacity,
    )


if __name__ == "__main__":
    _main()
