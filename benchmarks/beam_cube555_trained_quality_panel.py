"""Run the public two-rank Cube555 solver and compare replayed paths with native CUDA.

From the checkout with PYTHONPATH=src:. supply --dataset PAYLOAD --output OUT
and --artgor-source ARTGOR. Add --native-report panel-report.json for the
paired comparison. Use --tpu-report OUT/tpu-panel-report.json instead of
--artgor-source to compare completed searches offline.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.beam_cube555_model_search_physical_gate import (
    _prepare_cube555_scorer,
    load_competition_task,
    sha256_file,
)
from benchmarks.layernorm_quality import load_puzzle


# Release row, moves applied before either search, full solution witness.
# Remaining lengths are upper bounds. Only the first three starts are raw rows.
_STARTS = (
    (41, 0, "-f0.-d4.f4.-d0.r1.d2.-r1"),
    (42, 0, "d3.-f1.-d0.-r3.d0.f3"),
    (43, 0, "-r2.-d2.-d4.f1.-r0.-f3.r4.-d4.r0"),
    (44, 5, "-r2.-f3.r1.-r3.f0.r3.d0.-d2.-d4.r3"),
    (45, 5, "-r3.-f3.f1.d0.f2.-d2.f2.-r1.r2.d0.f1"),
    (46, 5, "-r3.-r0.f0.d1.-f4.-r4.-r2.-f2.f0.-d2.-d0.f2"),
    (47, 5, "-f2.-f4.-f0.d3.-d2.r1.-r2.f2.d0.-f4.-f4.d0.-f1"),
    (48, 5, "-f1.-r1.d0.f3.d4.d3.d1.f3.-r2.-r2.-d3.-r2.-d1.-r0"),
    (49, 8, "-r1.-r3.f1.-f2.r3.d4.-f2.-r2.-r2.f4.d1.-f0.-f3"),
    (50, 8, "-d3.d1.d0.d2.r4.f3.f4.r0.-f3.f1.r0.-r4.d3.-r4"),
    (51, 10, "r2.d3.d2.-r1.-d4.-f4.-r4.f2.-d2.-f0.-d0.-f0.-d2.-f1.-r1.f3.-f2"),
    (52, 6, "d1.-r3.d3.-r3.-r3.d2.d3.f2.f3.-d2.-d2.r1.-r2.r4"),
)
_CHECKPOINT = "q555_2k_BEST.pt"
_STEPS = 9


def _apply(puzzle, start, names):
    state = np.asarray(start, np.uint8)
    for name in names:
        state = state[puzzle.moves[puzzle.move_names.index(name)]]
    return state


def prepare_panel(payload):
    puzzle = load_puzzle(payload / "model/puzzle_info.json")
    cases = []
    for row, offset, witness in _STARTS:
        task = load_competition_task(payload / "competition/test.csv", puzzle,
                                     initial_state_id=row, solution_depth=0)
        moves = witness.split(".")
        start = _apply(puzzle, task.initial_state, moves[:offset])
        if not np.array_equal(_apply(puzzle, start, moves[offset:]), puzzle.solved):
            raise ValueError(f"Invalid witness for release row {row}")
        cases.append(dict(row=row, origin="derived" if offset else "release", depth_cap=_STEPS,
                          prefix=moves[:offset], initial_state=start.tolist(), certified_path=moves[offset:]))
    return puzzle, dict(beam=1000, world_size=2, checkpoint=_CHECKPOINT,
                        checkpoint_sha256=sha256_file(payload / "model" / _CHECKPOINT),
                        move_names=list(puzzle.move_names), goal=puzzle.solved.tolist(), cases=cases)


def run_tpu(puzzle, panel, payload, artgor, target):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search import prepare_permutation_search

    devices = jax.local_devices(backend="tpu")[:panel["world_size"]]
    if len(devices) != panel["world_size"]:
        raise ValueError("Two local TPU devices are required")
    mesh = Mesh(np.asarray(devices), ("core",))
    report = dict(status="running", configuration=panel, jax=jax.__version__,
                  devices=list(map(str, devices)), solution_mode="first",
                  touch_bfs_radius=0, solved_count=0, cases=[])
    scorer, weights = _prepare_cube555_scorer(
        payload / "model" / _CHECKPOINT, artgor, mesh, NamedSharding(mesh, P()), report)
    session = prepare_permutation_search(
        puzzle.moves, puzzle.solved, scorer, weights, mesh=mesh, beam_width=panel["beam"],
        max_steps=_STEPS, parents_per_slot=256, shard_count=64, rings_per_consume=1,
        solution_mode="first", touch_bfs_radius=0, sparse_s2=True)
    report["geometry"] = asdict(session.geometry)
    for case in panel["cases"]:
        start = np.asarray(case["initial_state"], np.uint8)
        tic = perf_counter()
        result, paths = session.search(start)
        jax.block_until_ready(result.published.frontiers)
        result.published.history.wait_for_transfers()
        elapsed = perf_counter() - tic
        if not ((result.status == "stop" and len(paths) == 1)
                or (result.status == "depth_limit" and not paths and result.published.depth == _STEPS)):
            raise RuntimeError(f"Row {case['row']} ended with {result.status}, {len(paths)} paths")
        solutions = []
        for path in paths:
            names = [puzzle.move_names[int(m)] for m in path.path.moves]
            if not (path.replay.reached_goal and 0 < len(names) <= _STEPS
                    and np.array_equal(_apply(puzzle, start, names), puzzle.solved)):
                raise ValueError(f"Invalid replay for row {case['row']}")
            solutions.append(dict(move_names=names, length=len(names), replay_valid=True))
        report["solved_count"] += int(bool(paths))
        report["cases"].append(dict(
            row=case["row"], origin=case["origin"], depth_cap=_STEPS,
            status="solved" if paths else "no_solution", solved=bool(paths),
            solutions=solutions, replay_valid=True if paths else None, driver_status=result.status,
            published_depth=int(result.published.depth), wall_seconds=elapsed))
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        del result, paths
    report["status"] = "PASS"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _paths(report, panel, puzzle):
    if report["status"] != "PASS" or any(report["configuration"].get(k) != v for k, v in panel.items()):
        raise ValueError("Incomplete report or mismatched graph, checkpoint, starts or search limits")
    for entry, case in zip(report["cases"], panel["cases"], strict=True):
        if entry["row"] != case["row"] or entry["depth_cap"] != _STEPS:
            raise ValueError("Mismatched row or search limit")
        if entry["status"] == "no_solution" and not entry["solutions"] and not entry["solved"]:
            yield None
            continue
        solution, = entry["solutions"]
        names = solution["move_names"]
        if not (entry["status"] == "solved" and entry["solved"] and entry["replay_valid"]
                and solution["replay_valid"] and 0 < solution["length"] == len(names) <= _STEPS
                and np.array_equal(_apply(puzzle, case["initial_state"], names), puzzle.solved)):
            raise ValueError(f"Failed replay for row {case['row']}")
        yield names


def compare(puzzle, panel, native, tpu):
    if (tpu["solution_mode"] != "first" or tpu["touch_bfs_radius"] != 0
            or tpu["geometry"]["rank_count"] != 2 or tpu["geometry"]["beam_width"] != 1000):
        raise ValueError("TPU search settings differ from the two-rank first-solution panel")
    rows = []
    for case, a, b in zip(panel["cases"], _paths(native, panel, puzzle), _paths(tpu, panel, puzzle),
                          strict=True):
        if a and b:
            outcome = ("same_path" if a == b else "same_length" if len(a) == len(b)
                       else "cuda_shorter" if len(a) < len(b) else "tpu_shorter")
        else:
            outcome = "cuda_only" if a else "tpu_only" if b else "neither"
        rows.append(dict(row=case["row"], origin=case["origin"], outcome=outcome, native_cuda=a, tpu=b))
    return dict(total=len(rows), solved_cuda=sum(bool(r["native_cuda"]) for r in rows),
                solved_tpu=sum(bool(r["tpu"]) for r in rows),
                outcomes=Counter(r["outcome"] for r in rows), cases=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--artgor-source", type=Path, help="Model loader used by the Cube555 benchmark")
    source.add_argument("--tpu-report", type=Path, help="Use an existing TPU result offline")
    cli.add_argument("--native-report", type=Path, help="Native CUDA panel-report.json")
    args = cli.parse_args()
    if args.tpu_report and not args.native_report:
        cli.error("--tpu-report requires --native-report")
    args.output.mkdir(parents=True, exist_ok=True)
    puzzle, panel = prepare_panel(args.dataset)
    tpu = (json.loads(args.tpu_report.read_bytes()) if args.tpu_report else
           run_tpu(puzzle, panel, args.dataset, args.artgor_source, args.output / "tpu-panel-report.json"))
    if args.native_report:
        result = compare(puzzle, panel, json.loads(args.native_report.read_bytes()), tpu)
        (args.output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["outcomes"]))
    print(f"TPU solved {tpu['solved_count']}/{len(panel['cases'])}")


if __name__ == "__main__":
    main()
