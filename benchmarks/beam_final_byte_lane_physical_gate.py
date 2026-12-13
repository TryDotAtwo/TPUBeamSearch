"""Large four-device isolation gate for final uint8 materialization/transport."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import traceback

import jax
import numpy as np

from benchmarks import beam_candidate_donor_default_physical_gate as donor_gate
from tpu_beam_search.beam_final_materialize import pallas_materialize_final
from tpu_beam_search.beam_final_response import pallas_unpack_response
from tpu_beam_search.beam_final_scatter import pallas_scatter_compact_final_responses
from tpu_beam_search.beam_final_transport import (
    pallas_planes_to_wire,
    pallas_wire_to_planes,
)


RANKS = donor_gate.RANKS
REQUESTS_PER_RANK = 8192
STATE_WIDTH = donor_gate.STATE_WIDTH
STATE_LEN = donor_gate.LOGICAL_STATE_WIDTH
MOVE_COUNT = donor_gate.MOVE_COUNT


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _save(report, output):
    path = output / "beam_final_byte_lane_physical_gate.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8")
    temporary.replace(path)


def _summary(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {
            "exact": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "actual_dtype": str(actual.dtype),
            "expected_dtype": str(expected.dtype),
        }
    mismatch = actual != expected
    indices = np.argwhere(mismatch)
    result = {"exact": not len(indices), "mismatch_count": int(len(indices))}
    if actual.ndim == 3 and actual.shape[-1] == STATE_WIDTH:
        result["byte_lane_mismatches"] = [
            int(mismatch[..., lane::4].sum()) for lane in range(4)]
    if len(indices):
        first = tuple(map(int, indices[0]))
        result["first_mismatch"] = list(first)
        result["actual_value"] = int(actual[first])
        result["expected_value"] = int(expected[first])
    return result


def _build_inputs(problem):
    requests = np.zeros((RANKS, 4, REQUESTS_PER_RANK), np.uint32)
    row = np.arange(REQUESTS_PER_RANK, dtype=np.uint32)
    parent_indices = np.empty((RANKS, REQUESTS_PER_RANK), np.uint32)
    moves = np.empty_like(parent_indices)
    target_indices = np.broadcast_to(row[None, :], parent_indices.shape).copy()
    for rank in range(RANKS):
        parent_indices[rank] = (
            row * np.uint32(37) + np.uint32(rank * 101)
        ) % np.uint32(donor_gate.FRONTIER_COUNT)
        moves[rank] = (
            row * np.uint32(7) + np.uint32(rank * 3)
        ) % np.uint32(MOVE_COUNT)
        requests[rank, 0] = parent_indices[rank]
        requests[rank, 2] = target_indices[rank]
        requests[rank, 3] = moves[rank] << np.uint32(16)

    expected_wire = np.zeros(
        (RANKS, REQUESTS_PER_RANK, STATE_WIDTH), np.uint8)
    for rank in range(RANKS):
        parents = problem.frontier[rank, parent_indices[rank].astype(np.int64)]
        generators = problem.generators[moves[rank].astype(np.int64)]
        children = np.take_along_axis(parents, generators, axis=1)
        expected_wire[rank, :, :STATE_LEN] = children[:, :STATE_LEN]
        expected_wire[rank, :, STATE_LEN:STATE_LEN + 4] = target_indices[
            rank].view(np.uint8).reshape((REQUESTS_PER_RANK, 4))

    expected_planes = (expected_wire.reshape(
        RANKS, REQUESTS_PER_RANK, STATE_WIDTH // 4, 4)
        .view("<u4").reshape(RANKS, REQUESTS_PER_RANK, STATE_WIDTH // 4)
        .transpose(0, 2, 1).copy())
    expected_clean = expected_wire.copy()
    expected_clean[:, :, STATE_LEN:] = 0
    expected_targets = target_indices[:, None, :].copy()
    expected_scattered = np.zeros_like(expected_wire)
    expected_scattered[:, :, :STATE_LEN] = expected_wire[:, :, :STATE_LEN]
    return {
        "parents": problem.frontier[:, :donor_gate.FRONTIER_COUNT].copy(),
        "generators": problem.generators,
        "requests": requests,
        "count": np.full((RANKS, 1), REQUESTS_PER_RANK, np.uint32),
        "target_count": np.full((RANKS, 1), REQUESTS_PER_RANK, np.uint32),
        "frontier": np.zeros_like(expected_wire),
        "expected_wire": expected_wire,
        "expected_planes": expected_planes,
        "expected_clean": expected_clean,
        "expected_targets": expected_targets,
        "expected_scattered": expected_scattered,
    }


def run_gate(output, *, source_head="unknown", donor_head="unknown",
             source_bundle_sha256="unknown"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running",
        "exact": False,
        "source_head": source_head,
        "donor_head": donor_head,
        "source_bundle_sha256": source_bundle_sha256,
        "scope": (
            "four physical TPU devices; 8,192 final requests per rank; "
            "32,768 total materialized rows; exact CPU child-state, "
            "wire/uint32 round-trip, unpack, and compact-scatter comparison"
        ),
        "jax": jax.__version__,
        "jaxlib": _version("jaxlib"),
        "libtpu": _version("libtpu"),
        "requests_per_rank": REQUESTS_PER_RANK,
        "total_requests": RANKS * REQUESTS_PER_RANK,
    }
    _save(report, output)
    try:
        devices = jax.devices()
        if len(devices) != RANKS or any(device.platform != "tpu" for device in devices):
            raise RuntimeError("requires exactly four physical TPU devices (v5e-4)")
        report["devices"] = [
            {"id": device.id, "kind": device.device_kind,
             "process_index": device.process_index}
            for device in devices
        ]

        start = time.perf_counter()
        problem = donor_gate._build_problem()
        fixture = _build_inputs(problem)
        report["fixture_seconds"] = time.perf_counter() - start
        report["fixture_bytes"] = {
            name: int(value.nbytes)
            for name, value in fixture.items()
            if isinstance(value, np.ndarray)
        }

        mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
        P = jax.sharding.PartitionSpec
        placements = (
            jax.sharding.NamedSharding(mesh, P("core", None, None)),
            jax.sharding.NamedSharding(mesh, P()),
            jax.sharding.NamedSharding(mesh, P("core", None, None)),
            jax.sharding.NamedSharding(mesh, P("core", None)),
            jax.sharding.NamedSharding(mesh, P("core", None)),
            jax.sharding.NamedSharding(mesh, P("core", None, None)),
            jax.sharding.NamedSharding(mesh, P("core", None, None)),
        )
        args = tuple(jax.device_put(fixture[name], place) for name, place in zip(
            ("parents", "generators", "requests", "count", "target_count",
             "frontier", "expected_planes"),
            placements, strict=True))

        def local(parents, generators, requests, count, target_count,
                  frontier, golden_planes):
            wire, materialize_error = pallas_materialize_final(
                parents[0], generators, requests[0], count[0], target_count[0],
                state_len=STATE_LEN, interpret=False)
            planes = pallas_wire_to_planes(wire, interpret=False)
            roundtrip = pallas_planes_to_wire(planes, interpret=False)
            direct_reverse = pallas_planes_to_wire(golden_planes[0], interpret=False)
            clean, targets = pallas_unpack_response(
                roundtrip, state_len=STATE_LEN, interpret=False)
            scattered, scatter_error = pallas_scatter_compact_final_responses(
                frontier[0], roundtrip, count[0], state_len=STATE_LEN,
                interpret=False, prior_error=materialize_error[:1, :])
            return tuple(value[None, ...] for value in (
                wire, materialize_error, planes, roundtrip, clean,
                targets, scattered, scatter_error, direct_reverse))

        in_specs = (
            P("core", None, None), P(), P("core", None, None),
            P("core", None), P("core", None), P("core", None, None),
            P("core", None, None),
        )
        out_specs = (
            P("core", None, None), P("core", None, None),
            P("core", None, None), P("core", None, None),
            P("core", None, None), P("core", None, None),
            P("core", None, None), P("core", None, None),
            P("core", None, None),
        )
        distributed = jax.shard_map(
            local, mesh=mesh, in_specs=in_specs, out_specs=out_specs,
            check_vma=False)
        compiled = jax.jit(distributed)
        compile_start = time.perf_counter()
        executable = compiled.lower(*args).compile()
        report["compile_seconds"] = time.perf_counter() - compile_start
        run_start = time.perf_counter()
        outputs = jax.block_until_ready(executable(*args))
        report["run_seconds"] = time.perf_counter() - run_start

        actual = [np.asarray(value) for value in outputs]
        expected_error_summary = np.zeros((RANKS, 2, 128), np.uint32)
        expected_error_summary[:, 1, 0] = np.uint32(0xffffffff)
        comparisons = {
            "materializer_wire": _summary(actual[0], fixture["expected_wire"]),
            "materializer_error": _summary(actual[1], expected_error_summary),
            "wire_to_planes": _summary(actual[2], fixture["expected_planes"]),
            "planes_to_wire": _summary(actual[3], fixture["expected_wire"]),
            "unpack_clean_state": _summary(actual[4], fixture["expected_clean"]),
            "unpack_target": _summary(actual[5], fixture["expected_targets"]),
            "compact_scatter": _summary(actual[6], fixture["expected_scattered"]),
            "scatter_error": _summary(actual[7], expected_error_summary),
            "planes_to_wire_from_cpu_planes": _summary(
                actual[8], fixture["expected_wire"]),
        }
        report["comparisons"] = comparisons
        report["exact"] = all(item["exact"] for item in comparisons.values())
        report["status"] = "complete" if report["exact"] else "failed"
        _save(report, output)
        print(json.dumps(report, sort_keys=True), flush=True)
        if not report["exact"]:
            raise AssertionError("one or more byte/materialization stages differ from the CPU oracle")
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
    args = parser.parse_args()
    run_gate(args.output, source_head=args.source_head, donor_head=args.donor_head,
             source_bundle_sha256=args.source_bundle_sha256)


if __name__ == "__main__":
    main()
