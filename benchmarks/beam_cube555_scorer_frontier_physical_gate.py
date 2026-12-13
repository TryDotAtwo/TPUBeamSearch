"""Compare donor CPU and production TPU scorer keys on saved Cube555 frontiers.

This is a scorer diagnostic, not a CUDA parity gate or a full search. It
reuses the exact frontier/history archives emitted by the trained search and
keeps candidate IDs in parent-major/action-major order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.beam_cube555_model_search_physical_gate import (
    _load_module_from_path,
    load_competition_task,
    make_zobrist_table,
    numpy_score_keys,
    sha256_file,
)
from benchmarks.layernorm_quality import load_puzzle, tensor_metrics


DONOR_HEAD = "7a64b79524ec0a81d7fa8c08bf0082639a9a8a40"
DEFAULT_SEED = 0x555E4


def prepare_frontier_score_batch(states, route_packed, moves, inverse):
    """Keep production's all-action expansion and expose inverse-mask sensitivity."""
    states = np.asarray(states)
    route = np.asarray(route_packed)
    moves = np.asarray(moves)
    inverse = np.asarray(inverse)
    if states.ndim != 2 or states.dtype != np.uint8:
        raise ValueError("states must be a uint8 [parents,state_len] array")
    if route.ndim != 1 or route.shape[0] != states.shape[0]:
        raise ValueError("route_packed must contain one route per parent")
    if not np.issubdtype(route.dtype, np.integer):
        raise ValueError("route_packed must contain integers")
    if (moves.ndim != 2 or moves.shape[1] != states.shape[1]
            or not np.issubdtype(moves.dtype, np.integer)):
        raise ValueError("moves must be an integer [moves,state_len] array")
    move_count = moves.shape[0]
    if (inverse.shape != (move_count,)
            or not np.issubdtype(inverse.dtype, np.integer)):
        raise ValueError("inverse must contain one integer per move")
    if np.any(moves < 0) or np.any(moves >= states.shape[1]):
        raise ValueError("moves contain an out-of-range state index")
    if (np.any(inverse < 0) or np.any(inverse >= move_count)
            or not np.array_equal(inverse[inverse], np.arange(move_count))):
        raise ValueError("inverse must be an involution over all moves")

    last_moves = np.bitwise_and(route.astype(np.uint64), 0xFF).astype(np.int64)
    if np.any(last_moves >= move_count):
        raise ValueError("route contains an unknown move")
    production_valid = np.ones((states.shape[0], move_count), dtype=np.bool_)
    inverse_masked_valid = production_valid.copy()
    inverse_masked_valid[np.arange(states.shape[0]), inverse[last_moves]] = False
    return np.ascontiguousarray(states), production_valid, inverse_masked_valid


def _hash128_children(states, zobrist, *, state_width=160, class_count=150):
    """Mirror the model gate's four-plane NumPy Hash128 oracle."""
    states = np.asarray(states, dtype=np.uint8)
    if states.ndim != 2 or states.shape[1] != class_count:
        raise ValueError("states must use the configured logical state width")
    table = np.asarray(zobrist, dtype=np.uint32).reshape(
        4, state_width, class_count
    )
    positions = np.arange(class_count, dtype=np.int64)
    hashes = np.empty((states.shape[0], 4), dtype=np.uint32)
    for index, state in enumerate(states):
        hashes[index] = np.bitwise_xor.reduce(
            table[:, positions, state.astype(np.int64)], axis=1
        )
    return hashes


def _captured_first_ring_records(words, count, valid_mask):
    words = np.asarray(words, dtype=np.uint32)
    count = np.asarray(count, dtype=np.uint32)
    valid_mask = np.asarray(valid_mask, dtype=np.uint32)
    if words.ndim != 3 or words.shape[1] != 8 or words.shape[2] < 1:
        raise ValueError("words must be [ranks,8,candidate_capacity]")
    if count.shape != (words.shape[0], 1):
        raise ValueError("count must be [ranks,1]")
    if valid_mask.shape != (words.shape[0], 1, words.shape[2]):
        raise ValueError("valid_mask must be [ranks,1,candidate_capacity]")
    if np.any(count[:, 0] > words.shape[2]):
        raise ValueError("first-ring count exceeds candidate capacity")
    rows = []
    live_counts = []
    candidate_positions = np.arange(words.shape[2])
    for rank in range(words.shape[0]):
        live = np.flatnonzero(
            (valid_mask[rank, 0] != 0)
            & (candidate_positions < count[rank, 0])
        )
        live_counts.append(int(live.size))
        hashes = np.take(words[rank, :4, :], live, axis=1).T
        if hashes.shape != (live.size, 4):
            raise ValueError("first-ring Hash128 rows have an invalid shape")
        for local_index, slot in enumerate(live):
            route_packed = int(words[rank, 7, slot])
            parent_idx = int(words[rank, 4, slot]) | (
                int(words[rank, 5, slot]) << 32
            )
            rows.append({
                "source_rank": int(rank),
                "slot": int(slot),
                "hash128": [int(word) for word in hashes[local_index]],
                "action_id": route_packed & 0xff,
                "score_key": int(words[rank, 6, slot]),
                "parent_idx": parent_idx,
            })
    return rows, live_counts


def _preflight_first_ring_npz(path, expected_root_hashes, *, move_count):
    path = Path(path)
    expected_root_hashes = np.asarray(expected_root_hashes, dtype=np.uint32)
    if (expected_root_hashes.shape != (move_count, 4)
            or type(move_count) is not int or move_count <= 0):
        raise ValueError("expected root hashes must be [move_count,4]")
    with np.load(path, allow_pickle=False) as archive:
        required = {"words", "count", "valid_mask"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"first-ring NPZ is missing arrays: {sorted(missing)}")
        rows, live_counts = _captured_first_ring_records(
            archive["words"], archive["count"], archive["valid_mask"],
        )
    if len(live_counts) != 4:
        raise ValueError("first-ring capture must contain exactly four ranks")
    expected_rank_counts = [move_count, 0, 0, 0]
    if live_counts != expected_rank_counts:
        raise ValueError(
            f"first-ring live counts {live_counts} do not match "
            f"the expected root distribution {expected_rank_counts}"
        )
    if len(rows) != move_count:
        raise ValueError(f"first-ring has {len(rows)} live records; expected {move_count}")
    action_ids = [row["action_id"] for row in rows]
    if action_ids != list(range(move_count)):
        raise ValueError("first-ring action IDs do not match parent-major action order")
    if any(row["parent_idx"] != 0 for row in rows):
        raise ValueError("root first-ring records must refer to parent index zero")

    expected_by_action = {
        action_id: [int(word) for word in expected_root_hashes[action_id]]
        for action_id in range(move_count)
    }
    if len({tuple(value) for value in expected_by_action.values()}) != move_count:
        raise ValueError("CPU root actions do not have unique Hash128 values")
    for row in rows:
        if row["hash128"] != expected_by_action[row["action_id"]]:
            raise ValueError(
                f"first-ring Hash128 does not match action {row['action_id']}"
            )
    unique_hash_count = len({tuple(row["hash128"]) for row in rows})
    if unique_hash_count != move_count:
        raise ValueError("first-ring Hash128 records are not unique")
    return {
        "npz_sha256": sha256_file(path),
        "rank_live_counts": live_counts,
        "empty_rank_ids": [rank for rank, count in enumerate(live_counts) if count == 0],
        "candidate_count": len(rows),
        "unique_hash_count": unique_hash_count,
        "hash_set_matches_root_actions": True,
        "action_order_exact": True,
        "records": rows,
    }


def _candidate_identities(rank_ids, rank_counts, parent_count, move_count):
    rank_ids = np.asarray(rank_ids, dtype=np.int64)
    rank_counts = np.asarray(rank_counts, dtype=np.int64)
    if rank_ids.shape != (parent_count,):
        raise ValueError("frontier rank IDs do not match the saved states")
    if np.any(rank_ids < 0) or np.any(rank_ids >= rank_counts.size):
        raise ValueError("frontier contains a rank outside frontier_counts")
    seen = np.zeros(rank_counts.size, dtype=np.int64)
    local = np.empty(parent_count, dtype=np.uint32)
    for parent_index, rank in enumerate(rank_ids):
        local[parent_index] = seen[rank]
        seen[rank] += 1
    if not np.array_equal(seen, rank_counts):
        raise ValueError("frontier rank IDs disagree with saved rank counts")
    parent_rank = np.repeat(rank_ids.astype(np.uint32), move_count)
    parent_local = np.repeat(local, move_count)
    move_ids = np.tile(np.arange(move_count, dtype=np.uint32), parent_count)
    return np.stack((parent_rank, parent_local, move_ids), axis=1)


def _rank_summary(reference_keys, candidate_keys, valid, identities, beam_count):
    valid = np.asarray(valid, dtype=np.bool_).reshape(-1)
    reference = np.asarray(reference_keys, dtype=np.uint32).reshape(-1)
    candidate = np.asarray(candidate_keys, dtype=np.uint32).reshape(-1)
    identities = np.asarray(identities, dtype=np.uint32)
    if reference.shape != candidate.shape or reference.shape != valid.shape:
        raise ValueError("key arrays and validity mask must have matching shapes")
    if identities.shape != (valid.size, 3):
        raise ValueError("candidate identity rows must match key count")
    ids = np.flatnonzero(valid)
    keep = min(beam_count, int(ids.size))
    if keep == 0:
        raise ValueError("no valid candidates remain under the supplied validity mask")
    ref_order = ids[np.lexsort((ids, reference[ids]))]
    cand_order = ids[np.lexsort((ids, candidate[ids]))]
    ref_top = ref_order[:keep]
    cand_top = cand_order[:keep]
    shared = np.intersect1d(ref_top, cand_top).size
    threshold_index = beam_count - 1
    delta = np.abs(reference[ids].astype(np.int64) - candidate[ids].astype(np.int64))
    if ids.size >= beam_count:
        ref_threshold = int(reference[ref_order[threshold_index]])
        cand_threshold = int(candidate[cand_order[threshold_index]])
        ref_next = int(reference[ref_order[beam_count]]) if ids.size > beam_count else None
        cand_next = int(candidate[cand_order[beam_count]]) if ids.size > beam_count else None
    else:
        ref_threshold = cand_threshold = ref_next = cand_next = None
    return {
        "valid_candidate_count": int(ids.size),
        "beam_k": int(beam_count),
        "tie_break": "flat parent/action ID for diagnostic ties; CUDA tie traversal not reproduced",
        "selected_count": int(keep),
        "top_k_identity_overlap_count": int(shared),
        "top_k_identity_overlap_fraction": float(shared / keep),
        "top_k_order_agreement_count": int(np.count_nonzero(ref_top == cand_top)),
        "score_key_mismatches": int(np.count_nonzero(reference[ids] != candidate[ids])),
        "max_abs_score_key_delta": int(delta.max(initial=0)),
        "mean_abs_score_key_delta": float(delta.mean()) if delta.size else 0.0,
        "reference_top_k_identity_sha256": hashlib.sha256(
            identities[ref_top].tobytes()
        ).hexdigest(),
        "candidate_top_k_identity_sha256": hashlib.sha256(
            identities[cand_top].tobytes()
        ).hexdigest(),
        "reference_k_identity": identities[ref_order[threshold_index]].tolist()
        if ids.size >= beam_count else None,
        "candidate_k_identity": identities[cand_order[threshold_index]].tolist()
        if ids.size >= beam_count else None,
        "reference_k_plus_1_identity": identities[ref_order[beam_count]].tolist()
        if ids.size > beam_count else None,
        "candidate_k_plus_1_identity": identities[cand_order[beam_count]].tolist()
        if ids.size > beam_count else None,
        "reference_k_key": ref_threshold,
        "candidate_k_key": cand_threshold,
        "reference_k_plus_1_key": ref_next,
        "candidate_k_plus_1_key": cand_next,
        "reference_k_tie_count": int(np.count_nonzero(reference[ids] == ref_threshold))
        if ref_threshold is not None else None,
        "candidate_k_tie_count": int(np.count_nonzero(candidate[ids] == cand_threshold))
        if cand_threshold is not None else None,
        "reference_valid_keys_sha256": hashlib.sha256(
            reference[ids].tobytes()
        ).hexdigest(),
        "candidate_valid_keys_sha256": hashlib.sha256(
            candidate[ids].tobytes()
        ).hexdigest(),
    }


def _hash128_min_score_winner_mask(score_keys, candidate_hashes, valid):
    """Mirror CUDA Stream3 ReduceByKey's min((score_key << 32) | input_id)."""
    score_keys = np.asarray(score_keys, dtype=np.uint32).reshape(-1)
    candidate_hashes = np.asarray(candidate_hashes, dtype=np.uint32)
    valid = np.asarray(valid, dtype=np.bool_).reshape(-1)
    if candidate_hashes.shape != (score_keys.size, 4):
        raise ValueError("candidate_hashes must be [candidate_count,4]")
    if valid.shape != score_keys.shape:
        raise ValueError("valid mask must match score key count")

    winner_by_hash = {}
    for candidate_id in np.flatnonzero(valid):
        hash_key = tuple(int(word) for word in candidate_hashes[candidate_id])
        previous = winner_by_hash.get(hash_key)
        if previous is None or (int(score_keys[candidate_id]), int(candidate_id)) < (
            int(score_keys[previous]), int(previous)
        ):
            winner_by_hash[hash_key] = int(candidate_id)
    winners = np.zeros(score_keys.size, dtype=np.bool_)
    if winner_by_hash:
        winners[np.fromiter(winner_by_hash.values(), dtype=np.int64)] = True
    return winners


def _dedup_rank_summary(reference_keys, candidate_keys, candidate_hashes,
                        valid, identities, beam_count):
    reference = np.asarray(reference_keys, dtype=np.uint32).reshape(-1)
    candidate = np.asarray(candidate_keys, dtype=np.uint32).reshape(-1)
    hashes = np.asarray(candidate_hashes, dtype=np.uint32)
    valid = np.asarray(valid, dtype=np.bool_).reshape(-1)
    identities = np.asarray(identities, dtype=np.uint32)
    if (reference.shape != candidate.shape or reference.shape != valid.shape
            or hashes.shape != (valid.size, 4)
            or identities.shape != (valid.size, 3)):
        raise ValueError("keys, hashes, mask, and identities must align")

    reference_keep = _hash128_min_score_winner_mask(reference, hashes, valid)
    candidate_keep = _hash128_min_score_winner_mask(candidate, hashes, valid)
    reference_ids = np.flatnonzero(reference_keep)
    candidate_ids = np.flatnonzero(candidate_keep)
    reference_order = reference_ids[np.lexsort(
        (reference_ids, reference[reference_ids])
    )]
    candidate_order = candidate_ids[np.lexsort(
        (candidate_ids, candidate[candidate_ids])
    )]
    selected_count = min(beam_count, reference_order.size, candidate_order.size)
    reference_top = reference_order[:selected_count]
    candidate_top = candidate_order[:selected_count]
    shared_top = np.intersect1d(reference_top, candidate_top).size

    reference_by_hash = {
        tuple(int(word) for word in hashes[index]): int(index)
        for index in reference_ids
    }
    candidate_by_hash = {
        tuple(int(word) for word in hashes[index]): int(index)
        for index in candidate_ids
    }
    common_hashes = reference_by_hash.keys() & candidate_by_hash.keys()
    same_hash_winners = sum(
        reference_by_hash[key] == candidate_by_hash[key] for key in common_hashes
    )
    shared_winner_ids = np.intersect1d(reference_ids, candidate_ids)
    reference_threshold = (
        int(reference[reference_order[beam_count - 1]])
        if reference_order.size >= beam_count else None
    )
    candidate_threshold = (
        int(candidate[candidate_order[beam_count - 1]])
        if candidate_order.size >= beam_count else None
    )
    reference_next = (
        int(reference[reference_order[beam_count]])
        if reference_order.size > beam_count else None
    )
    candidate_next = (
        int(candidate[candidate_order[beam_count]])
        if candidate_order.size > beam_count else None
    )
    return {
        "dedup_contract": "per Hash128 keep min(score_key, flat parent/action candidate ID)",
        "tie_break": "flat candidate ID for diagnostic global ranking; CUDA tie traversal not reproduced",
        "reference_unique_hash_count": int(reference_ids.size),
        "candidate_unique_hash_count": int(candidate_ids.size),
        "common_hash_count": int(len(common_hashes)),
        "same_hash_winner_count": int(same_hash_winners),
        "different_hash_winner_count": int(len(common_hashes) - same_hash_winners),
        "reference_only_hash_count": int(len(reference_by_hash.keys() - candidate_by_hash.keys())),
        "candidate_only_hash_count": int(len(candidate_by_hash.keys() - reference_by_hash.keys())),
        "shared_winner_score_key_mismatches": int(np.count_nonzero(
            reference[shared_winner_ids] != candidate[shared_winner_ids]
        )),
        "beam_k": int(beam_count),
        "selected_count": int(selected_count),
        "top_k_identity_overlap_count": int(shared_top),
        "top_k_identity_overlap_fraction": float(shared_top / selected_count)
        if selected_count else 0.0,
        "top_k_order_agreement_count": int(np.count_nonzero(
            reference_top == candidate_top
        )),
        "reference_top_k_identity_sha256": hashlib.sha256(
            identities[reference_top].tobytes()
        ).hexdigest(),
        "candidate_top_k_identity_sha256": hashlib.sha256(
            identities[candidate_top].tobytes()
        ).hexdigest(),
        "reference_k_identity": identities[reference_order[beam_count - 1]].tolist()
        if reference_threshold is not None else None,
        "candidate_k_identity": identities[candidate_order[beam_count - 1]].tolist()
        if candidate_threshold is not None else None,
        "reference_k_plus_1_identity": identities[reference_order[beam_count]].tolist()
        if reference_next is not None else None,
        "candidate_k_plus_1_identity": identities[candidate_order[beam_count]].tolist()
        if candidate_next is not None else None,
        "reference_k_key": reference_threshold,
        "candidate_k_key": candidate_threshold,
        "reference_k_plus_1_key": reference_next,
        "candidate_k_plus_1_key": candidate_next,
        "reference_k_tie_count": int(np.count_nonzero(
            reference[reference_ids] == reference_threshold
        )) if reference_threshold is not None else None,
        "candidate_k_tie_count": int(np.count_nonzero(
            candidate[candidate_ids] == candidate_threshold
        )) if candidate_threshold is not None else None,
        "reference_winner_identity_sha256": hashlib.sha256(
            identities[reference_ids].tobytes()
        ).hexdigest(),
        "candidate_winner_identity_sha256": hashlib.sha256(
            identities[candidate_ids].tobytes()
        ).hexdigest(),
    }


def _score_cpu(model, states, torch, *, chunk_size=4096):
    scores = []
    with torch.inference_mode():
        for start in range(0, states.shape[0], chunk_size):
            batch = torch.from_numpy(states[start:start + chunk_size].copy())
            scores.append(model(batch).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(scores, axis=0)


def _pack_production_scorer_batch(states, rank_ids, rank_counts, *, rows_per_rank):
    states = np.asarray(states)
    rank_ids = np.asarray(rank_ids)
    rank_counts = np.asarray(rank_counts)
    if states.ndim != 2 or states.dtype != np.uint8:
        raise ValueError("states must be uint8 [parents,state_len]")
    if rank_counts.ndim != 1 or rank_counts.size != 4:
        raise ValueError("rank_counts must contain one count for each of four ranks")
    if not np.issubdtype(rank_counts.dtype, np.integer) or np.any(rank_counts < 0):
        raise ValueError("rank_counts must be nonnegative integers")
    if rank_ids.shape != (states.shape[0],) or not np.issubdtype(
        rank_ids.dtype, np.integer
    ):
        raise ValueError("rank_ids must contain one integer rank per parent")
    if np.any(rank_ids < 0) or np.any(rank_ids >= rank_counts.size):
        raise ValueError("rank_ids contain a rank outside rank_counts")
    if type(rows_per_rank) is not int or rows_per_rank <= 0:
        raise ValueError("rows_per_rank must be a positive integer")
    observed_counts = np.bincount(
        rank_ids.astype(np.int64), minlength=rank_counts.size
    )
    if not np.array_equal(observed_counts, rank_counts.astype(np.int64)):
        raise ValueError("rank_ids disagree with rank_counts")
    if np.any(rank_counts > rows_per_rank):
        raise ValueError("a rank frontier exceeds the production scorer tile")

    packed = np.zeros(
        (rank_counts.size, rows_per_rank, states.shape[1]), dtype=np.uint8
    )
    packed_parent_ids = np.full(
        (rank_counts.size, rows_per_rank), -1, dtype=np.int64
    )
    for rank in range(rank_counts.size):
        parent_ids = np.flatnonzero(rank_ids == rank)
        live_count = int(rank_counts[rank])
        packed[rank, :live_count] = states[parent_ids]
        packed_parent_ids[rank, :live_count] = parent_ids
    layout = {
        "rank_count": int(rank_counts.size),
        "rows_per_rank": int(rows_per_rank),
        "rank_live_counts": rank_counts.astype(np.int64).tolist(),
        "producer_batch_shape": [
            int(rank_counts.size * rows_per_rank), int(states.shape[1])
        ],
        "padded_parent_rows": int(rank_counts.size * rows_per_rank - states.shape[0]),
    }
    return packed.reshape((-1, states.shape[1])), packed_parent_ids.reshape(-1), layout


def _score_tpu(engine, prepared, states, rank_ids, rank_counts,
               jax, mesh, P, *, rows_per_rank=256):
    packed_states, packed_parent_ids, layout = _pack_production_scorer_batch(
        states, rank_ids, rank_counts, rows_per_rank=rows_per_rank,
    )
    sharding = jax.sharding.NamedSharding(mesh, P("core", None))
    device_states = jax.device_put(packed_states, sharding)
    started = time.perf_counter()
    output = engine(device_states, prepared)
    jax.block_until_ready(output)
    elapsed = time.perf_counter() - started
    packed_scores = np.asarray(output, dtype=np.float32)
    if packed_scores.shape != (packed_states.shape[0], 30):
        raise AssertionError("TPU scorer output does not match the production parent tile")
    scores = np.empty((states.shape[0], 30), dtype=np.float32)
    live = packed_parent_ids >= 0
    scores[packed_parent_ids[live]] = packed_scores[live]
    return scores, str(output.dtype), elapsed, layout


def run_gate(*, dataset, artgor_source, donor_source, checkpoint,
             frontier_dir, first_ring, output, initial_state_id=37,
             solution_depth=3, beam_count=1000, seed=DEFAULT_SEED,
             torch_threads=8, source_head="unknown",
             donor_head=DONOR_HEAD, source_bundle_sha256="unknown"):
    dataset = Path(dataset).resolve()
    artgor_source = Path(artgor_source).resolve()
    donor_source = Path(donor_source).resolve()
    checkpoint = Path(checkpoint).resolve()
    frontier_dir = Path(frontier_dir).resolve()
    first_ring = Path(first_ring).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    puzzle_path = dataset / "model" / "puzzle_info.json"
    layout_path = dataset / "model" / "piece_layout_555.json"
    test_csv = dataset / "competition" / "test.csv"
    frontier_paths = sorted(frontier_dir.glob("published-frontier-history-depth-*.npz"))
    if not frontier_paths or not first_ring.is_file():
        raise FileNotFoundError("saved row 37 frontiers or first candidate ring are missing")
    for required in (checkpoint, puzzle_path, layout_path, test_csv,
                     artgor_source / "jax_model.py", donor_source / "models.py"):
        if not required.is_file():
            raise FileNotFoundError(required)

    puzzle = load_puzzle(puzzle_path, state_len=150, move_count=30)
    task = load_competition_task(
        test_csv, puzzle, initial_state_id=initial_state_id,
        solution_depth=solution_depth,
    )
    if task.known_solution is None:
        raise AssertionError("row 37 no longer has the pinned depth-3 CPU oracle")
    generators = np.asarray(puzzle.moves, dtype=np.int32)
    zobrist = make_zobrist_table(
        state_width=160, class_count=150, active_positions=150, seed=seed,
    )
    root_children = np.take(task.initial_state, generators, axis=0)
    root_hashes = _hash128_children(root_children, zobrist)
    host_preflight_report = {
        "status": "running",
        "stage": "host_preflight",
        "source_head": source_head,
        "source_bundle_sha256": source_bundle_sha256,
        "donor_head": donor_head,
        "inputs": {
            "first_candidate_ring_sha256": sha256_file(first_ring),
        },
    }
    _save_report(host_preflight_report, output)
    try:
        first_ring_preflight = _preflight_first_ring_npz(
            first_ring, root_hashes, move_count=generators.shape[0],
        )
    except Exception as exc:
        host_preflight_report.update({
            "status": "failed",
            "stage": "host_preflight",
            "failure": {
                "type": type(exc).__name__,
                "reason": str(exc),
            },
        })
        _save_report(host_preflight_report, output)
        raise
    host_preflight_report["status"] = "passed"
    host_preflight_report["host_preflight"] = first_ring_preflight
    _save_report(host_preflight_report, output)

    import jax
    import torch

    from tpu_beam_search.artgor_exact_inference import (
        ArtgorExactConfig,
        prepare_artgor_exact_inference,
    )

    devices = jax.devices()
    if len(devices) != 4 or any(device.platform != "tpu" for device in devices):
        raise RuntimeError("requires exactly four physical TPU v5e devices")
    mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
    P = jax.sharding.PartitionSpec
    replicated = jax.sharding.NamedSharding(mesh, P())

    donor_models = _load_module_from_path(
        "tpu_gate_frontier_donor_models", donor_source / "models.py"
    )
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    torch.set_num_threads(torch_threads)
    donor_model, donor_config = donor_models.load_model(checkpoint, layout)

    jax_model = _load_module_from_path(
        "tpu_gate_frontier_artgor_jax_model", artgor_source / "jax_model.py"
    )
    params = jax_model.load_params_from_pt(checkpoint)
    engine, prepared, architecture = prepare_artgor_exact_inference(
        params, mesh=mesh, config=ArtgorExactConfig(prefix_bm=256),
    )
    prepared = jax.tree.map(
        lambda value: None if value is None else jax.device_put(value, replicated),
        prepared,
    )
    report = {
        "status": "running",
        "scope": (
            "same saved row-37 parent frontiers scored by donor PyTorch CPU FP32 "
            "and production Artgor TPU BF16; production all-action expansion and "
            "donor score-key quantization applied; inverse-masked sensitivity is "
            "reported separately; whole-layer Hash128 dedup is applied to both "
            "key sets; no CUDA execution"
        ),
        "source_head": source_head,
        "source_bundle_sha256": source_bundle_sha256,
        "donor_head": donor_head,
        "candidate_enumeration_contract": {
            "pinned_cuda_source": (
                "https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/"
                f"{donor_head}/cuda/stream2.cu"
            ),
            "pinned_cuda_source_sha256": "2ce0d84010d5b0a997bf23ebc07963b00f8149fdf9330fa7f5da2fd0e93e5938",
            "cuda_parent_index": "candidate_index // MOVE_COUNT",
            "cuda_move_index": "candidate_index % MOVE_COUNT",
            "previous_inverse_action_masked_in_production": False,
            "diagnostic_order": "parent-major then donor MOVE_COUNT action order",
            "pinned_cuda_dedup_source": (
                "https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/"
                f"{donor_head}/cuda/stream3.cu"
            ),
            "pinned_cuda_dedup_source_sha256": "629e89c9a9b0d01a9e4acaed2c6151bfce94a8c9608767ded72d96fb04493b743",
            "cuda_hash128_reduction": (
                "CUB sort Hash128, then ReduceByKey minimum of "
                "(score_key << 32) | flat candidate ID"
            ),
        },
        "configuration": {
            "initial_state_id": initial_state_id,
            "beam_count": beam_count,
            "score_scale": 1024,
            "score_max_q": 300.0,
            "zobrist_seed": seed,
            "torch_threads": torch_threads,
            "producer_parents_per_rank": 256,
            "producer_slot_count": 1,
        },
        "host_preflight": first_ring_preflight,
        "devices": [
            {"id": d.id, "kind": d.device_kind, "platform": d.platform,
             "process_index": d.process_index}
            for d in devices
        ],
        "runtime_versions": {
            "jax": jax.__version__,
            "jaxlib": __import__("jaxlib").__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "model_contract": {
            "donor_config": donor_config,
            "donor_cpu_parameter_dtype": str(next(donor_model.parameters()).dtype),
            "tpu_state_len": architecture.STATE_LEN,
            "tpu_classes": architecture.NUM_CLASSES,
            "tpu_embedding_dim": architecture.EMBED_DIM,
            "tpu_residual_blocks": architecture.RESIDUAL_COUNT,
        },
        "inputs": {
            "checkpoint_sha256": sha256_file(checkpoint),
            "puzzle_sha256": sha256_file(puzzle_path),
            "piece_layout_sha256": sha256_file(layout_path),
            "test_csv_sha256": sha256_file(test_csv),
            "donor_models_sha256": sha256_file(donor_source / "models.py"),
            "artgor_jax_model_sha256": sha256_file(artgor_source / "jax_model.py"),
            "scorer_gate_sha256": sha256_file(Path(__file__).resolve()),
            "model_gate_benchmark_sha256": sha256_file(
                Path(__file__).resolve().with_name(
                    "beam_cube555_model_search_physical_gate.py"
                )
            ),
            "beam_score_sha256": sha256_file(
                Path(__file__).resolve().parents[1]
                / "src" / "tpu_beam_search" / "beam_score.py"
            ),
            "beam_collector_sha256": sha256_file(
                Path(__file__).resolve().parents[1]
                / "src" / "tpu_beam_search" / "beam_collector.py"
            ),
            "first_candidate_ring_sha256": sha256_file(first_ring),
            "frontier_archives": [
                {"file": path.name, "sha256": sha256_file(path)}
                for path in frontier_paths
            ],
            "initial_state_sha256": hashlib.sha256(
                task.initial_state.tobytes()
            ).hexdigest(),
            "move_table_sha256": hashlib.sha256(generators.tobytes()).hexdigest(),
            "inverse_map_sha256": hashlib.sha256(
                np.asarray(puzzle.inverse, dtype=np.int32).tobytes()
            ).hexdigest(),
            "zobrist_table_sha256": hashlib.sha256(zobrist.tobytes()).hexdigest(),
        },
        "frontiers": [],
    }
    _save_report(report, output)

    # First producer ring: prove the standalone TPU scorer reconstructs the
    # exact 30 keys already captured from the physical model search.
    root_state = np.asarray(task.initial_state, dtype=np.uint8)[None, :]
    root_rank_ids = np.asarray([0], dtype=np.uint32)
    root_rank_counts = np.asarray([1, 0, 0, 0], dtype=np.uint32)
    cpu_started = time.perf_counter()
    root_cpu = _score_cpu(donor_model, root_state, torch)
    root_cpu_seconds = time.perf_counter() - cpu_started
    root_tpu, root_tpu_dtype, root_tpu_seconds, root_tpu_layout = _score_tpu(
        engine, prepared, root_state, root_rank_ids, root_rank_counts,
        jax, mesh, P, rows_per_rank=256,
    )
    root_cpu_keys = numpy_score_keys(root_cpu)
    root_tpu_keys = numpy_score_keys(root_tpu)
    captured_records = first_ring_preflight["records"]
    captured_by_hash = {
        tuple(row["hash128"]): int(row["score_key"])
        for row in captured_records
    }
    captured_action_by_hash = {
        tuple(row["hash128"]): int(row["action_id"])
        for row in captured_records
    }
    root_action_by_hash = {
        tuple(int(x) for x in row): int(action_id)
        for action_id, row in enumerate(root_hashes)
    }
    root_tpu_by_hash = {
        tuple(int(x) for x in row): int(key)
        for row, key in zip(root_hashes, root_tpu_keys.reshape(-1), strict=True)
    }
    root_cpu_by_hash = {
        tuple(int(x) for x in row): int(key)
        for row, key in zip(root_hashes, root_cpu_keys.reshape(-1), strict=True)
    }
    if (len(captured_by_hash) != len(captured_records)
            or len(root_tpu_by_hash) != len(root_hashes)):
        raise AssertionError("first-ring Hash128 values are not unique")
    per_action_records = []
    for record in captured_records:
        action_id = int(record["action_id"])
        captured_key = int(record["score_key"])
        tpu_key = int(root_tpu_keys.reshape(-1)[action_id])
        cpu_key = int(root_cpu_keys.reshape(-1)[action_id])
        per_action_records.append({
            **record,
            "cpu_score_key": cpu_key,
            "tpu_score_key": tpu_key,
            "tpu_key_matches_capture": captured_key == tpu_key,
        })
    action_ids_exact = [row["action_id"] for row in captured_records] == list(
        range(root_hashes.shape[0])
    )
    ring_matches = {
        "captured_candidate_count": int(len(captured_records)),
        "root_child_count": int(root_hashes.shape[0]),
        "rank_live_counts": first_ring_preflight["rank_live_counts"],
        "empty_rank_ids": first_ring_preflight["empty_rank_ids"],
        "action_ids_exact_parent_major_order": action_ids_exact,
        "action_id_by_hash_exact": captured_action_by_hash == root_action_by_hash,
        "hash_set_exact": set(captured_by_hash) == set(root_tpu_by_hash),
        "tpu_score_keys_exact_by_hash": captured_by_hash == root_tpu_by_hash,
        "tpu_score_keys_exact_by_action_id": all(
            row["tpu_key_matches_capture"] for row in per_action_records
        ),
        "captured_key_sha256": hashlib.sha256(
            np.asarray([captured_by_hash[key] for key in sorted(captured_by_hash)],
                       dtype=np.uint32).tobytes()
        ).hexdigest(),
        "tpu_recomputed_key_sha256": hashlib.sha256(
            np.asarray([root_tpu_by_hash[key] for key in sorted(root_tpu_by_hash)],
                       dtype=np.uint32).tobytes()
        ).hexdigest(),
        "records_by_action": per_action_records,
    }
    root_valid = np.ones((1, root_children.shape[0]), dtype=np.bool_)
    root_identities = np.stack(
        (np.zeros(root_children.shape[0], np.uint32),
         np.zeros(root_children.shape[0], np.uint32),
         np.arange(root_children.shape[0], dtype=np.uint32)), axis=1,
    )
    report["first_producer_ring"] = {
        "captured_tpu_key_replay": ring_matches,
        "cpu_vs_captured_production_keys_by_hash": {
            "candidate_count": int(len(captured_by_hash)),
            "score_key_mismatches": int(sum(
                captured_by_hash[key] != root_cpu_by_hash[key]
                for key in captured_by_hash.keys() & root_cpu_by_hash.keys()
            )),
            "max_abs_score_key_delta": int(max((
                abs(captured_by_hash[key] - root_cpu_by_hash[key])
                for key in captured_by_hash.keys() & root_cpu_by_hash.keys()
            ), default=0)),
            "mean_abs_score_key_delta": float(np.mean([
                abs(captured_by_hash[key] - root_cpu_by_hash[key])
                for key in captured_by_hash.keys() & root_cpu_by_hash.keys()
            ])) if captured_by_hash else 0.0,
        },
        "cpu_seconds": root_cpu_seconds,
        "tpu_seconds_including_first_call": root_tpu_seconds,
        "tpu_producer_layout": root_tpu_layout,
        "tpu_output_dtype": root_tpu_dtype,
        "cpu_vs_tpu_raw_metrics": tensor_metrics(root_cpu, root_tpu),
        "cpu_vs_tpu_score_keys": _rank_summary(
            root_cpu_keys, root_tpu_keys, root_valid, root_identities, beam_count,
        ),
    }
    if (not ring_matches["hash_set_exact"]
            or not ring_matches["action_ids_exact_parent_major_order"]
            or not ring_matches["action_id_by_hash_exact"]
            or not ring_matches["tpu_score_keys_exact_by_hash"]
            or not ring_matches["tpu_score_keys_exact_by_action_id"]):
        report["status"] = "failed"
        report["failure"] = {
            "stage": "root_production_scorer_replay",
            "reason": "TPU root score keys do not exactly reproduce captured first ring",
            "first_mismatch_action_id": next((
                row["action_id"] for row in per_action_records
                if not row["tpu_key_matches_capture"]
            ), None),
        }
        _save_report(report, output)
        raise AssertionError(
            "standalone TPU scores do not match the captured first producer ring"
        )

    for frontier_path in frontier_paths:
        with np.load(frontier_path, allow_pickle=False) as archive:
            depth = int(np.asarray(archive["depth"]).reshape(-1)[0])
            states = np.asarray(archive["frontier_states"], dtype=np.uint8)
            routes = np.asarray(archive["history_route_packed"], dtype=np.uint32)
            ranks = np.asarray(archive["frontier_rank_ids"], dtype=np.uint32)
            counts = np.asarray(archive["frontier_counts"], dtype=np.uint32)
        score_inputs, production_valid, inverse_masked_valid = prepare_frontier_score_batch(
            states, routes, generators, puzzle.inverse,
        )
        identities = _candidate_identities(ranks, counts, states.shape[0], 30)
        candidate_children = np.take(states, generators, axis=1).reshape(
            states.shape[0] * 30, states.shape[1]
        )
        candidate_hashes = _hash128_children(candidate_children, zobrist)
        cpu_started = time.perf_counter()
        cpu_scores = _score_cpu(donor_model, score_inputs, torch)
        cpu_seconds = time.perf_counter() - cpu_started
        tpu_scores, tpu_dtype, tpu_seconds, tpu_layout = _score_tpu(
            engine, prepared, score_inputs, ranks, counts,
            jax, mesh, P, rows_per_rank=256,
        )
        if (cpu_scores.shape != tpu_scores.shape
                or cpu_scores.shape != (score_inputs.shape[0], 30)):
            raise AssertionError("CPU and TPU scorer shapes differ from parent/action expansion")
        cpu_keys = numpy_score_keys(cpu_scores)
        tpu_keys = numpy_score_keys(tpu_scores)
        production_valid_flat = production_valid.reshape(-1)
        inverse_masked_valid_flat = inverse_masked_valid.reshape(-1)
        production_rank = _rank_summary(
            cpu_keys, tpu_keys, production_valid_flat, identities, beam_count,
        )
        production_rank["raw_score_metrics"] = tensor_metrics(
            cpu_scores.reshape(production_valid.shape)[production_valid],
            tpu_scores.reshape(production_valid.shape)[production_valid],
        )
        inverse_masked_rank = _rank_summary(
            cpu_keys, tpu_keys, inverse_masked_valid_flat, identities, beam_count,
        )
        inverse_masked_rank["raw_score_metrics"] = tensor_metrics(
            cpu_scores.reshape(inverse_masked_valid.shape)[inverse_masked_valid],
            tpu_scores.reshape(inverse_masked_valid.shape)[inverse_masked_valid],
        )
        production_dedup_rank = _dedup_rank_summary(
            cpu_keys, tpu_keys, candidate_hashes, production_valid_flat,
            identities, beam_count,
        )
        inverse_masked_dedup_rank = _dedup_rank_summary(
            cpu_keys, tpu_keys, candidate_hashes, inverse_masked_valid_flat,
            identities, beam_count,
        )
        depth_rank = {
            "production_all_actions": {
                "pre_hash128_dedup": production_rank,
                "post_hash128_dedup": production_dedup_rank,
            },
            "inverse_masked_sensitivity": {
                "pre_hash128_dedup": inverse_masked_rank,
                "post_hash128_dedup": inverse_masked_dedup_rank,
            },
        }
        artifact_path = output / f"row37-depth-{depth:02d}-scorer-frontier.npz"
        np.savez_compressed(
            artifact_path,
            parent_rank_ids=ranks,
            parent_local_indices=identities.reshape(-1, 30, 3)[:, 0, 1],
            candidate_identities=identities,
            parent_states=states,
            candidate_states=candidate_children,
            candidate_hash128=candidate_hashes,
            production_valid_mask=production_valid,
            inverse_masked_sensitivity_mask=inverse_masked_valid,
            cpu_scores=cpu_scores.astype(np.float32),
            tpu_scores=tpu_scores.astype(np.float32),
            cpu_keys=cpu_keys.astype(np.uint32),
            tpu_keys=tpu_keys.astype(np.uint32),
        )
        report["frontiers"].append({
            "depth": depth,
            "parent_count": int(states.shape[0]),
            "candidate_count": int(candidate_children.shape[0]),
            "production_candidate_count": int(production_valid_flat.sum()),
            "inverse_masked_candidate_count": int(inverse_masked_valid_flat.sum()),
            "parent_states_sha256": hashlib.sha256(states.tobytes()).hexdigest(),
            "routes_sha256": hashlib.sha256(routes.tobytes()).hexdigest(),
            "candidate_states_sha256": hashlib.sha256(candidate_children.tobytes()).hexdigest(),
            "candidate_hash128_sha256": hashlib.sha256(candidate_hashes.tobytes()).hexdigest(),
            "cpu_seconds": cpu_seconds,
            "tpu_seconds": tpu_seconds,
            "tpu_producer_layout": tpu_layout,
            "tpu_padding_parent_rows": tpu_layout["padded_parent_rows"],
            "tpu_output_dtype": tpu_dtype,
            "scores_and_keys": depth_rank,
            "artifact": {
                "file": artifact_path.name,
                "sha256": sha256_file(artifact_path),
            },
        })
        _save_report(report, output)

    report["status"] = "complete"
    _save_report(report, output)
    return report


def _save_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "beam_cube555_scorer_frontier_physical_gate.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--artgor-source", required=True)
    parser.add_argument("--donor-source", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frontier-dir", required=True)
    parser.add_argument("--first-ring", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--initial-state-id", type=int, default=37)
    parser.add_argument("--solution-depth", type=int, default=3)
    parser.add_argument("--beam-count", type=int, default=1000)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=DEFAULT_SEED)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--donor-head", default=DONOR_HEAD)
    parser.add_argument("--source-bundle-sha256", default="unknown")
    args = parser.parse_args(argv)
    report = run_gate(**vars(args))
    print(json.dumps({
        "status": report["status"],
        "first_producer_ring": report["first_producer_ring"],
        "frontiers": [
            {"depth": item["depth"], "parent_count": item["parent_count"],
             "production_candidate_count": item["production_candidate_count"],
             "production_score_key_mismatches": item["scores_and_keys"]["production_all_actions"]["pre_hash128_dedup"]["score_key_mismatches"],
             "production_dedup_top_k_overlap_fraction": item["scores_and_keys"]["production_all_actions"]["post_hash128_dedup"]["top_k_identity_overlap_fraction"],
             "production_reference_k_key": item["scores_and_keys"]["production_all_actions"]["post_hash128_dedup"]["reference_k_key"],
             "production_candidate_k_key": item["scores_and_keys"]["production_all_actions"]["post_hash128_dedup"]["candidate_k_key"],
             "inverse_masked_dedup_top_k_overlap_fraction": item["scores_and_keys"]["inverse_masked_sensitivity"]["post_hash128_dedup"]["top_k_identity_overlap_fraction"],
             "cpu_seconds": item["cpu_seconds"], "tpu_seconds": item["tpu_seconds"]}
            for item in report["frontiers"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
