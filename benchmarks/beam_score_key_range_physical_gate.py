"""Four-TPU fail-closed check for the production fixed-score S2 ABI.

The gate injects one live out-of-range key on rank 0, then runs the ordinary
CandidateRound consumer. It checks that the distributed fatal reaches every
rank before any S3/A/B write. A second execution replaces ``bins`` with the
uint32 sentinel while reusing the same compiled TPU executable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_candidate_round import CandidateRoundState, make_candidate_round_call
from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs
from tpu_beam_search.beam_runner import StreamRoundState


RANKS = 4
BINS = 8
MOVE_COUNT = 30
CANDIDATE_CAPACITY = 8192
BANK_CAPACITY = 16384
RECEIVE_CAPACITY = (RANKS - 1) * MOVE_COUNT
U32_MAX = np.uint32(0xFFFFFFFF)


def _array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _empty_state() -> CandidateRoundState:
    a = np.zeros((RANKS, 1, 8, BANK_CAPACITY), np.uint32)
    b = np.zeros_like(a)
    a[:, :, 6, :] = U32_MAX
    b[:, :, 6, :] = U32_MAX
    streams = StreamRoundState(
        jnp.asarray(a),
        jnp.asarray(b),
        jnp.zeros((RANKS, 1, 8, 128), jnp.uint32),
        jnp.zeros((RANKS, 2, 128), jnp.uint32),
        jnp.zeros((RANKS, 2, 128), jnp.uint32),
        jnp.zeros((RANKS, 1, 128), jnp.uint32),
        jnp.zeros((RANKS, 4, 128), jnp.uint32),
        jnp.zeros((RANKS, 2, 128), jnp.uint32),
        jnp.zeros((RANKS, 2, 128), jnp.uint32),
        jnp.zeros((RANKS, 1, 128), jnp.uint32),
    )
    return CandidateRoundState(
        streams,
        jnp.zeros((RANKS, 10, 128), jnp.uint32),
        jnp.zeros((RANKS, 4, 128), jnp.uint32),
        jnp.zeros((RANKS, 1, 128), jnp.uint32),
        jnp.zeros((RANKS, 1, 128), jnp.uint32),
    )


def _fixture(mesh):
    P = jax.sharding.PartitionSpec
    replicated = jax.sharding.NamedSharding(mesh, P())
    state_specs = candidate_round_state_specs()
    state_sharding = jax.tree.map(
        lambda spec: jax.sharding.NamedSharding(mesh, spec), state_specs)
    state = jax.device_put(_empty_state(), state_sharding)

    parents = jax.device_put(
        np.ones((RANKS, 256, 128), np.uint8),
        jax.sharding.NamedSharding(mesh, P("core", None, None)))
    generators = jax.device_put(
        np.tile(np.arange(128, dtype=np.int32), (MOVE_COUNT, 1)), replicated)
    central = jax.device_put(np.zeros((128,), np.uint8), replicated)
    zobrist = np.zeros((4, 384), np.uint32)
    zobrist[0, 1] = np.uint32(1)
    zobrist = jax.device_put(zobrist, replicated)
    parent_counts = jax.device_put(
        np.asarray([[1], [1], [0], [1]], np.uint32),
        jax.sharding.NamedSharding(mesh, P("core", None)))
    score_keys = np.zeros((RANKS, 256, MOVE_COUNT), np.uint32)
    score_keys[1, 0] = BINS - 1
    score_keys[2] = U32_MAX
    scores = jax.device_put(
        score_keys, jax.sharding.NamedSharding(mesh, P("core", None, None)))
    parent_bases = jax.device_put(
        np.zeros((RANKS, 2), np.uint32),
        jax.sharding.NamedSharding(mesh, P("core", None)))
    payload_bases = jax.device_put(
        np.arange(RANKS, dtype=np.uint32)[:, None] * np.uint32(MOVE_COUNT),
        jax.sharding.NamedSharding(mesh, P("core", None)))
    depth = jax.device_put(np.asarray([1], np.uint32), replicated)
    beam_host = np.zeros((2, 128), np.uint32)
    beam_host[0, 0] = 1
    beam = jax.device_put(beam_host, replicated)
    force = jax.device_put(np.asarray([0], np.uint32), replicated)
    neutral_host = np.zeros((8, CANDIDATE_CAPACITY), np.uint32)
    neutral_host[6] = U32_MAX
    neutral = jax.device_put(neutral_host, replicated)
    return (state, parents, generators, central, zobrist, parent_counts,
            scores, parent_bases, payload_bases, depth, beam, force, neutral,
            state_specs)


def _compile_call(mesh, state_specs):
    P = jax.sharding.PartitionSpec
    round_call = make_candidate_round_call(
        mesh,
        bins=BINS,
        period=1,
        clean_ready_threshold=120,
        dirty_trigger=1,
        stop_on_found=False,
        candidate_capacity=CANDIDATE_CAPACITY,
        receive_capacity=RECEIVE_CAPACITY,
        max_live_candidates=MOVE_COUNT,
        bank_capacity=BANK_CAPACITY,
        resident_reserve=1,
        score_scale=1,
        score_max_q=float(BINS - 1),
        interpret=False,
    )

    def local(state, parents, generators, central, zobrist, parent_counts,
              scores, parent_bases, payload_bases, depth, beam, force, neutral):
        local_state = jax.tree.map(lambda value: value[0], state)
        batch = round_call.produce(
            parents[0], generators, central, zobrist, parent_counts[0],
            scores[0], parent_bases[0], payload_bases[0])
        next_state, jobs = round_call.consume(
            local_state, batch, depth, beam, force, neutral)
        return (
            jax.tree.map(lambda value: value[None, ...], next_state),
            jobs[None, ...],
            batch.count[None, ...],
            batch.error[None, ...],
            batch.found[None, ...],
        )

    call = jax.jit(jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(state_specs, P("core", None, None), P(), P(), P(),
                  P("core", None), P("core", None, None),
                  P("core", None), P("core", None), P(), P(), P(), P()),
        out_specs=(state_specs, P("core", None, None, None),
                   P("core", None), P("core", None, None),
                   P("core", None, None)),
        check_vma=False,
    ))
    return round_call, call


def _run_scenario(executable, fixture, bad_key: int, name: str) -> dict:
    (state, parents, generators, central, zobrist, parent_counts, scores,
     parent_bases, payload_bases, depth, beam, force, neutral, _) = fixture
    score_host = np.asarray(jax.device_get(scores)).copy()
    score_host[0, 0, 0] = np.uint32(bad_key)
    scenario_scores = jax.device_put(score_host, scores.sharding)

    before_a, before_b = jax.device_get((state.streams.a, state.streams.b))
    result = executable(
        state, parents, generators, central, zobrist, parent_counts,
        scenario_scores, parent_bases, payload_bases, depth, beam, force,
        neutral)
    jax.block_until_ready(result)
    next_state, jobs, batch_count, batch_error, batch_found = jax.device_get(result)

    batch_error_counts = batch_error[:, 0, 0]
    batch_first_bad = batch_error[:, 1, 0]
    expected_batch_counts = np.asarray([0, MOVE_COUNT, 0, MOVE_COUNT], np.uint32)
    expected_batch_errors = np.asarray([1, 0, 0, 0], np.uint32)
    expected_first_bad = np.asarray([0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF], np.uint32)
    common_error = next_state.error[:, 0, 0]
    common_stop = next_state.stop[:, 0, 0]
    fatal_controls = next_state.streams.controls[:, 0, 7, 0]
    actual_a, actual_b = next_state.streams.a, next_state.streams.b
    banks_unchanged = (np.array_equal(actual_a, before_a)
                       and np.array_equal(actual_b, before_b))

    checks = {
        "one_rank_reports_one_bad_key": np.array_equal(
            batch_error_counts, expected_batch_errors),
        "first_bad_ordinal_is_zero": np.array_equal(
            batch_first_bad, expected_first_bad),
        "bins_minus_one_and_valid_keys_are_admitted_locally": np.array_equal(
            batch_count[:, 0], expected_batch_counts),
        "empty_rank_uint32_sentinel_is_ignored": batch_error_counts[2] == 0,
        "solution_channel_has_no_false_goal_hits": not bool(batch_found.any()),
        "common_error_reaches_all_ranks": np.array_equal(
            common_error, np.ones((RANKS,), np.uint32)),
        "common_stop_reaches_all_ranks": np.array_equal(
            common_stop, np.ones((RANKS,), np.uint32)),
        "fatal_control_reaches_all_ranks": np.array_equal(
            fatal_controls, np.ones((RANKS,), np.uint32)),
        "A_B_banks_unchanged": banks_unchanged,
        "S4_jobs_empty": not bool(jobs.any()),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    passed = all(checks.values())
    return {
        "name": name,
        "injected_bad_key": int(bad_key),
        "batch_count_by_rank": batch_count[:, 0].astype(int).tolist(),
        "batch_error_count_by_rank": batch_error_counts.astype(int).tolist(),
        "batch_first_bad_ordinal_by_rank": batch_first_bad.astype(int).tolist(),
        "batch_found_by_rank": batch_found.reshape(RANKS, -1).sum(axis=1).astype(int).tolist(),
        "common_error_by_rank": common_error.astype(int).tolist(),
        "common_stop_by_rank": common_stop.astype(int).tolist(),
        "fatal_control_by_rank": fatal_controls.astype(int).tolist(),
        "A_B_before_sha256": _array_sha256(before_a, before_b),
        "A_B_after_sha256": _array_sha256(actual_a, actual_b),
        "S4_jobs_nonzero": int(np.count_nonzero(jobs)),
        "checks": checks,
        "status": "passed" if passed else "failed",
    }


def run(output: Path, expected_bundle_sha256: str | None) -> dict:
    report = {
        "status": "running",
        "stage": "preflight",
        "donor_head": "7a64b79524ec0a81d7fa8c08bf0082639a9a8a40",
        "scope": "four physical v5e TPU ranks; ordinary CandidateRound S2 and distributed consumer; live key bins and uint32 sentinel fault injection; no model scoring or quality claim",
        "configuration": {
            "ranks": RANKS,
            "bins": BINS,
            "move_count": MOVE_COUNT,
        "candidate_capacity": CANDIDATE_CAPACITY,
            "bank_capacity": BANK_CAPACITY,
            "receive_capacity": RECEIVE_CAPACITY,
            "parent_input_capacity_per_rank": 256,
            "live_parent_counts_by_rank": [1, 1, 0, 1],
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "beam_score_key_range_physical_gate.json"
    _write_report(report_path, report)
    try:
        devices = jax.devices()
        if len(devices) != RANKS or any(device.platform != "tpu" for device in devices):
            raise RuntimeError("requires exactly four physical TPU devices")
        mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
        report["devices"] = [
            {"id": int(device.id), "kind": device.device_kind,
             "process_index": int(device.process_index)}
            for device in devices
        ]
        report["runtime"] = {
            "backend": jax.default_backend(),
            "jax": jax.__version__,
            "device_count": len(devices),
        }
        source_files = [
            Path("benchmarks/beam_score_key_range_physical_gate.py"),
            Path("src/tpu_beam_search/beam_candidate_metadata.py"),
            Path("src/tpu_beam_search/beam_candidate_round.py"),
            Path("src/tpu_beam_search/beam_stream2_batch.py"),
            Path("src/tpu_beam_search/beam_score.py"),
        ]
        report["source_files_sha256"] = {
            str(path): _source_sha256(path) for path in source_files
        }
        report["source_bundle_sha256"] = (
            None if expected_bundle_sha256 is None else expected_bundle_sha256.strip())
        fixture = _fixture(mesh)
        round_call, call = _compile_call(mesh, fixture[-1])
        del round_call
        args = fixture[:-1]
        report["input_sha256"] = _array_sha256(
            np.asarray(jax.device_get(fixture[1])),
            np.asarray(jax.device_get(fixture[2])),
            np.asarray(jax.device_get(fixture[4])),
            np.asarray(jax.device_get(fixture[5])),
            np.asarray(jax.device_get(fixture[7])),
        )

        report["stage"] = "compile"
        _write_report(report_path, report)
        started = time.perf_counter()
        executable = call.lower(*args).compile()
        report["compile_seconds"] = time.perf_counter() - started
        report["stage"] = "compiled"
        _write_report(report_path, report)

        results = []
        for name, bad_key in (("key_equal_to_bins", BINS),
                              ("uint32_max_live", 0xFFFFFFFF)):
            started = time.perf_counter()
            result = _run_scenario(executable, fixture, bad_key, name)
            result["execution_seconds"] = time.perf_counter() - started
            results.append(result)
            report["scenarios"] = results
            report["stage"] = name
            _write_report(report_path, report)
            print(f"SCENARIO {name} {result['status']}", flush=True)
            if result["status"] != "passed":
                raise AssertionError(f"physical range scenario failed: {name}")

        report["status"] = "complete"
        report["stage"] = "complete"
        report["timing_scope"] = "compile and execution recorded separately; no warmed performance claim"
        _write_report(report_path, report)
        print("PASS score-key-range physical gate", flush=True)
        return report
    except BaseException as error:
        report["status"] = "failed"
        report["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        _write_report(report_path, report)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-bundle-sha256", default=None)
    args = parser.parse_args()
    run(args.output, args.source_bundle_sha256)


if __name__ == "__main__":
    main()
