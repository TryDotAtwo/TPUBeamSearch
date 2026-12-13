"""Four-chip S3 owner-routing and short-tail transport diagnostic.

This physical gate feeds the 30 distinct first-move Cube555 children for
competition row 37 through the real Pallas S3 dedup/split, ICI exchange, and
local/remote A/B collectors. It deliberately isolates that boundary from
model scoring, frontier production, S4/S5, and final publication.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.beam_cube555_model_search_physical_gate import (
    load_competition_task,
    make_zobrist_table,
)
from benchmarks.layernorm_quality import load_puzzle
from tpu_beam_search.beam_remote_exchange import make_stream3_collect_call


RANKS = 4
CANDIDATE_CAPACITY = 128
BANK_CAPACITY = 128
MOVE_COUNT = 30
DEFAULT_SHARD_COUNT = 1


def _sha256(value) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _owner(hash128: int, ranks: int) -> int:
    mask = (1 << 64) - 1
    low = hash128 & mask
    high = (hash128 >> 64) & mask
    swapped_high = ((high & 0xFFFFFFFF) << 32) | (high >> 32)

    def mix64(value):
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & mask
        value = (value ^ (value >> 27)) * 0x94D049BB133111EB & mask
        return value ^ (value >> 31)

    added = (high + 0x9E3779B97F4A7C15) & mask
    mixed = mix64(low ^ swapped_high ^ 0x243F6A8885A308D3 ^ mix64(added))
    return mixed & (ranks - 1) if ranks & (ranks - 1) == 0 else mixed % ranks


def _write_report(report: dict, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    target = output / "beam_s3_row37_tail_transport_physical_gate.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8")
    temporary.replace(target)
    return target


def _build_fixture(dataset: Path, *, state_id: int, seed: int):
    puzzle = load_puzzle(dataset / "model" / "puzzle_info.json",
                         state_len=150, move_count=MOVE_COUNT)
    task = load_competition_task(
        dataset / "competition" / "test.csv", puzzle,
        initial_state_id=state_id, solution_depth=3)
    children = np.stack([task.initial_state[move] for move in puzzle.moves])
    if len({child.tobytes() for child in children}) != MOVE_COUNT:
        raise AssertionError("row 37 first-move child states are not unique")

    width = 160
    zobrist = make_zobrist_table(
        state_width=width, class_count=150, active_positions=150,
        seed=seed).reshape(4, width, 150)
    padded_children = np.zeros((MOVE_COUNT, width), np.int64)
    padded_children[:, :150] = children.astype(np.int64)
    hashes = np.bitwise_xor.reduce(
        zobrist[:, np.arange(width)[None, :], padded_children], axis=2)
    hash_words = hashes.astype(np.uint32)
    owners = np.asarray([
        _owner(sum(int(hash_words[plane, move]) << (32 * plane)
                   for plane in range(4)), RANKS)
        for move in range(MOVE_COUNT)
    ], dtype=np.int32)

    words = np.zeros((RANKS, 8, CANDIDATE_CAPACITY), np.uint32)
    words[:, 6, :] = np.uint32(0xFFFFFFFF)
    words[0, :4, :MOVE_COUNT] = hash_words
    words[0, 4, :MOVE_COUNT] = 0
    words[0, 5, :MOVE_COUNT] = 0
    words[0, 6, :MOVE_COUNT] = np.arange(MOVE_COUNT, dtype=np.uint32)
    words[0, 7, :MOVE_COUNT] = np.arange(MOVE_COUNT, dtype=np.uint32)
    payload = np.zeros((RANKS, 1, CANDIDATE_CAPACITY), np.uint32)
    payload[0, 0, :MOVE_COUNT] = np.arange(MOVE_COUNT, dtype=np.uint32)
    counts = np.full((RANKS, 1), CANDIDATE_CAPACITY, np.uint32)
    valid = np.zeros((RANKS, 1, CANDIDATE_CAPACITY), np.uint32)
    valid[0, 0, :MOVE_COUNT] = 1
    expected = []
    for move in range(MOVE_COUNT):
        owner = int(owners[move])
        route = (owner << 8) | move
        expected.append(tuple(int(value) for value in (
            *hash_words[:, move], 0, 0, move, route)))
    expected_counts = np.bincount(owners, minlength=RANKS).tolist()
    return puzzle, task, zobrist, words, payload, counts, valid, owners, expected, expected_counts


def run_gate(dataset, output, *, state_id=37, seed=349668,
             source_head="unknown", donor_head="7a64b79524ec0a81d7fa8c08bf0082639a9a8a40",
             captured_ring=None, shard_count=DEFAULT_SHARD_COUNT,
             remote_collector_only=False, bank_capacity=BANK_CAPACITY,
             receive_capacity=None):
    dataset = Path(dataset).resolve()
    output = Path(output)
    if type(shard_count) is not int or not 1 <= shard_count <= 64:
        raise ValueError("logical shard count must be in [1,64]")
    if (type(bank_capacity) is not int or bank_capacity < 128
            or bank_capacity % 128):
        raise ValueError("bank capacity must be a positive multiple of 128")
    report = {
        "status": "running",
        "exact": False,
        "source_head": source_head,
        "donor_head": donor_head,
        "scope": (
            "four physical TPU v5e devices; Pallas S3 dedup/owner/split, "
            "variable-count ICI, local and aggregate remote A/B collection; "
            "no model/S4/S5/final"),
        "configuration": {
            "state_id": state_id,
            "zobrist_seed": seed,
            "candidate_capacity": None,
            "bank_capacity": bank_capacity,
            "logical_shard_count": shard_count,
            "receive_capacity": receive_capacity,
            "moves": None,
            "remote_collector_only": remote_collector_only,
        },
    }
    _write_report(report, output)
    try:
        devices = jax.devices()
        if len(devices) != RANKS or any(device.platform != "tpu" for device in devices):
            raise RuntimeError("requires exactly four physical TPU devices")
        mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
        P = jax.sharding.PartitionSpec
        rank_words = jax.sharding.NamedSharding(mesh, P("core", None, None))
        rank_counts = jax.sharding.NamedSharding(mesh, P("core", None))
        rank_banks = jax.sharding.NamedSharding(mesh, P("core", None, None, None))
        rank_controls = jax.sharding.NamedSharding(mesh, P("core", None, None, None))
        puzzle, task, zobrist, fixture_words, fixture_payload, fixture_counts, fixture_valid, fixture_owners, fixture_expected, fixture_expected_counts = _build_fixture(
            dataset, state_id=state_id, seed=seed)
        source_capture = None
        if captured_ring is None:
            words_np, payload_np, counts_np, valid_np = (
                fixture_words, fixture_payload, fixture_counts, fixture_valid)
            owners = fixture_owners.tolist()
            expected = fixture_expected
            expected_counts = fixture_expected_counts
            capacity = CANDIDATE_CAPACITY
        else:
            capture_path = Path(captured_ring).resolve()
            with np.load(capture_path) as captured:
                words_np = np.asarray(captured["words"], np.uint32)
                payload_np = np.asarray(captured["payload"], np.uint32)
                counts_np = np.asarray(captured["count"], np.uint32)
                valid_np = np.asarray(captured["valid_mask"], np.uint32)
            if (words_np.ndim != 3 or words_np.shape[:2] != (RANKS, 8)
                    or words_np.shape[2] < 128
                    or words_np.shape[2] & (words_np.shape[2] - 1)
                    or payload_np.shape != (RANKS, 1, words_np.shape[2])
                    or counts_np.shape != (RANKS, 1)
                    or valid_np.shape != (RANKS, 1, words_np.shape[2])):
                raise ValueError("captured candidate ring has an invalid S3 ABI")
            capacity = words_np.shape[2]
            expected = []
            owners = []
            candidate_hashes = []
            for source_rank in range(RANKS):
                live = np.flatnonzero(
                    (valid_np[source_rank, 0] != 0)
                    & (np.arange(capacity) < counts_np[source_rank, 0]))
                for index in live:
                    record = words_np[source_rank, :, index]
                    owner = _owner(sum(int(record[plane]) << (32 * plane)
                                       for plane in range(4)), RANKS)
                    owners.append(owner)
                    candidate_hashes.append(tuple(int(x) for x in record[:4]))
                    route = (source_rank << 16) | (owner << 8) | (int(record[7]) & 0xff)
                    expected.append(tuple(int(x) for x in (*record[:7], route)))
            if len(set(candidate_hashes)) != len(candidate_hashes):
                raise AssertionError("captured ring contains duplicate hashes; winner oracle is required")
            fixture_hashes = {
                tuple(int(x) for x in row)
                for row in fixture_words[0, :4, :MOVE_COUNT].T
            }
            if set(candidate_hashes) != fixture_hashes:
                raise AssertionError("captured model ring hashes differ from CPU row-37 children")
            expected_counts = np.bincount(owners, minlength=RANKS).tolist()
            source_capture = {
                "path": str(capture_path),
                "sha256": hashlib.sha256(capture_path.read_bytes()).hexdigest(),
                "record_count": len(expected),
                "unique_hash_count": len(set(candidate_hashes)),
                "cpu_row37_hash_set_exact": True,
                "words_sha256": _sha256(words_np),
                "payload_sha256": _sha256(payload_np),
                "valid_mask_sha256": _sha256(valid_np),
                "owner_counts": expected_counts,
            }
        report["configuration"]["candidate_capacity"] = capacity
        if receive_capacity is None:
            receive_capacity = capacity
        if type(receive_capacity) is not int or not 0 <= receive_capacity <= 0xffffffff:
            raise ValueError("receive capacity must fit uint32")
        report["configuration"]["bank_capacity"] = bank_capacity
        report["configuration"]["receive_capacity"] = receive_capacity
        report["configuration"]["moves"] = len(expected)
        if remote_collector_only:
            if source_capture is None:
                raise ValueError("remote collector mode requires a captured producer ring")
            expected = [record for record in expected
                        if ((record[7] >> 8) & 0xff) != 0]
            expected_counts = np.bincount(
                [((record[7] >> 8) & 0xff) for record in expected],
                minlength=RANKS).tolist()
            owners = [((record[7] >> 8) & 0xff) for record in expected]
            report["configuration"]["moves"] = len(expected)
        report["runtime"] = {
            "jax": importlib.metadata.version("jax"),
            "jaxlib": importlib.metadata.version("jaxlib"),
            "libtpu": importlib.metadata.version("libtpu"),
            "devices": [
                {"id": device.id, "kind": device.device_kind,
                 "process_index": device.process_index}
                for device in devices
            ],
        }
        report["input"] = {
            "initial_state_sha256": _sha256(task.initial_state),
            "puzzle_sha256": puzzle.sha256,
            "zobrist_sha256": _sha256(zobrist),
            "words_sha256": _sha256(words_np),
            "payload_sha256": _sha256(payload_np),
            "valid_mask_sha256": _sha256(valid_np),
            "unique_child_states": (
                source_capture["record_count"] if source_capture is not None
                else len(expected)),
            "cpu_owner_counts": expected_counts,
            "cpu_owner_by_move": list(owners),
            "captured_ring": source_capture,
        }
        if remote_collector_only:
            report["input"]["remote_only_record_count"] = len(expected)
        _write_report(report, output)

        a_np = np.zeros((RANKS, shard_count, 8, bank_capacity), np.uint32)
        b_np = np.zeros_like(a_np)
        a_np[:, :, 6, :] = np.uint32(0xFFFFFFFF)
        b_np[:, :, 6, :] = np.uint32(0xFFFFFFFF)
        controls_np = np.zeros((RANKS, shard_count, 8, 128), np.uint32)
        neutral_np = np.zeros((RANKS, 8, capacity), np.uint32)
        neutral_np[:, 6, :] = np.uint32(0xFFFFFFFF)
        threshold_np = np.asarray([0xFFFFFFFF], np.uint32)
        a = jax.device_put(a_np, rank_banks)
        b = jax.device_put(b_np, rank_banks)
        controls = jax.device_put(controls_np, rank_controls)
        words = jax.device_put(words_np, rank_words)
        payload = jax.device_put(payload_np, rank_words)
        counts = jax.device_put(counts_np, rank_counts)
        valid = jax.device_put(valid_np, rank_words)
        neutral = jax.device_put(neutral_np, rank_words)
        threshold = jax.device_put(threshold_np, jax.sharding.NamedSharding(mesh, P()))

        if remote_collector_only:
            from tpu_beam_search.beam_collector import pallas_collect_segments

            segments_np = np.zeros((RANKS, RANKS - 1, 8, capacity), np.uint32)
            segments_np[:, :, 6, :] = np.uint32(0xffffffff)
            segment_counts_np = np.zeros((RANKS, RANKS - 1, 128), np.uint32)
            source_live = np.flatnonzero(
                (valid_np[0, 0] != 0)
                & (np.arange(capacity) < counts_np[0, 0]))
            for receiver in range(RANKS):
                senders = [rank for rank in range(RANKS) if rank != receiver]
                segment_index = senders.index(0) if 0 in senders else None
                if segment_index is None:
                    continue
                cursor = 0
                for source_index in source_live:
                    record = words_np[0, :, source_index].copy()
                    owner = _owner(sum(int(record[plane]) << (32 * plane)
                                       for plane in range(4)), RANKS)
                    if owner != receiver or owner == 0:
                        continue
                    record[7] = np.uint32((owner << 8) | (int(record[7]) & 0xff))
                    segments_np[receiver, segment_index, :, cursor] = record
                    cursor += 1
                segment_counts_np[receiver, segment_index, 0] = np.uint32(cursor)

            segments = jax.device_put(
                segments_np, jax.sharding.NamedSharding(mesh, P("core", None, None, None)))
            segment_counts = jax.device_put(
                segment_counts_np, jax.sharding.NamedSharding(mesh, P("core", None, None)))

            def local_collect(local_a, local_b, local_controls,
                              local_segments, local_counts):
                next_a, next_b, next_controls, fatal = pallas_collect_segments(
                    local_a[0], local_b[0], local_segments[0], local_counts[0],
                local_controls[0], max_total_count=receive_capacity)
                return (next_a[None, ...], next_b[None, ...],
                        next_controls[None, ...], fatal[None, ...])

            call = jax.jit(jax.shard_map(
                local_collect, mesh=mesh,
                in_specs=(P("core", None, None, None),
                          P("core", None, None, None),
                          P("core", None, None, None),
                          P("core", None, None, None),
                          P("core", None, None)),
                out_specs=(P("core", None, None, None),
                           P("core", None, None, None),
                           P("core", None, None, None),
                           P("core", None, None)),
                check_vma=False))
            call_args = (a, b, controls, segments, segment_counts)
        else:
            collect = make_stream3_collect_call(
                mesh, capacity=capacity, receive_capacity=receive_capacity)

            def local_collect(local_a, local_b, local_controls, local_words,
                              local_payload, local_count, local_threshold,
                              local_neutral, local_valid):
                next_a, next_b, next_controls, fatal = collect(
                    local_a[0], local_b[0], local_controls[0], local_words[0],
                    local_payload[0], local_count[0], local_threshold,
                    local_neutral[0], valid_mask=local_valid[0])
                return (next_a[None, ...], next_b[None, ...],
                        next_controls[None, ...], fatal[None, ...])

            call = jax.jit(jax.shard_map(
                local_collect,
                mesh=mesh,
                in_specs=(P("core", None, None, None),
                          P("core", None, None, None),
                          P("core", None, None, None),
                          P("core", None, None),
                          P("core", None, None), P("core", None), P(),
                          P("core", None, None), P("core", None, None)),
                out_specs=(P("core", None, None, None),
                           P("core", None, None, None),
                           P("core", None, None, None),
                           P("core", None, None)),
                check_vma=False,
            ))
            call_args = (a, b, controls, words, payload, counts,
                         threshold, neutral, valid)
        started = time.perf_counter()
        compiled = call.lower(*call_args).compile()
        report["compile_seconds"] = time.perf_counter() - started
        hlo = compiled.as_text()
        hlo_path = output / "beam_s3_row37_tail_transport.hlo.txt"
        hlo_path.write_text(hlo, encoding="utf-8")
        report["hlo"] = {
            "file": hlo_path.name,
            "bytes": len(hlo.encode("utf-8")),
            "sha256": hashlib.sha256(hlo.encode("utf-8")).hexdigest(),
        }
        _write_report(report, output)

        started = time.perf_counter()
        actual_a, actual_b, actual_controls, fatal = compiled(*call_args)
        jax.block_until_ready((actual_a, actual_b, actual_controls, fatal))
        report["execute_seconds"] = time.perf_counter() - started
        control_host = np.asarray(actual_controls)
        fatal_host = np.asarray(fatal)
        a_host = np.asarray(actual_a)
        b_host = np.asarray(actual_b)
        actual_records = []
        rank_results = []
        for rank in range(RANKS):
            aggregate = np.zeros((8,), np.int64)
            for shard in range(shard_count):
                c = control_host[rank, shard, :, 0]
                aggregate += c.astype(np.int64)
                count_a = int(c[0] + c[2])
                count_b = int(c[1] + c[3])
                if count_a and count_b:
                    raise AssertionError("short-tail diagnostic unexpectedly used both A and B")
                bank = a_host if count_a else b_host
                amount = count_a or count_b
                if amount:
                    for column in range(amount):
                        record = tuple(int(x) for x in bank[rank, shard, :, column])
                        actual_records.append(record)
            rank_results.append({
                "clean_a": int(aggregate[0]), "clean_b": int(aggregate[1]),
                "dirty_a": int(aggregate[2]), "dirty_b": int(aggregate[3]),
                "resident_records": int(aggregate[0:4].sum()),
                "fatal": int(aggregate[7]),
            })
        expected_sorted = sorted(expected)
        actual_sorted = sorted(actual_records)
        report["result"] = {
            "rank_results": rank_results,
            "fatal_by_rank": fatal_host[:, 0, 0].tolist(),
            "actual_record_count": len(actual_records),
            "actual_records_sha256": _sha256(np.asarray(actual_sorted, np.uint32)),
            "expected_records_sha256": _sha256(np.asarray(expected_sorted, np.uint32)),
            "exact_record_multiset_match": actual_sorted == expected_sorted,
            "actual_owner_counts": [
                sum(record[7] >> 8 & 0xFF == rank for record in actual_records)
                for rank in range(RANKS)
            ],
        }
        exact = (len(actual_records) == len(expected)
                 and actual_sorted == expected_sorted
                 and report["result"]["actual_owner_counts"] == expected_counts
                 and not np.asarray(fatal_host).any()
                 and not control_host[:, :, 7, 0].any())
        report["exact"] = bool(exact)
        report["status"] = "complete" if exact else "failed"
        if not exact:
            raise AssertionError(f"physical short-tail S3 transport mismatch: {report['result']}")
        _write_report(report, output)
        print(json.dumps(report, sort_keys=True), flush=True)
        return report
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        _write_report(report, output)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--state-id", type=int, default=37)
    parser.add_argument("--seed", type=int, default=349668)
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--donor-head", default="7a64b79524ec0a81d7fa8c08bf0082639a9a8a40")
    parser.add_argument("--captured-ring", type=Path,
                        help="S2 producer ring NPZ to feed into physical S3")
    parser.add_argument("--logical-shard-count", type=int,
                        default=DEFAULT_SHARD_COUNT)
    parser.add_argument("--bank-capacity", type=int, default=BANK_CAPACITY)
    parser.add_argument("--receive-capacity", type=int)
    parser.add_argument("--remote-collector-only", action="store_true",
                        help="bypass S3/ICI and feed captured remote records to the aggregate collector")
    args = parser.parse_args()
    run_gate(args.dataset, args.output, state_id=args.state_id, seed=args.seed,
             source_head=args.source_head, donor_head=args.donor_head,
             captured_ring=args.captured_ring,
             shard_count=args.logical_shard_count,
             remote_collector_only=args.remote_collector_only,
             bank_capacity=args.bank_capacity,
             receive_capacity=args.receive_capacity)


if __name__ == "__main__":
    main()
