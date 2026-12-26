"""A single hosted Cube555 comparison. Run from the repository root."""
import json
import os
from pathlib import Path
import subprocess
import sys

from inputs import prepare

MODULE = "benchmarks.beam_cube555_scale_physical_gate"
REPORT = "beam_cube555_scale_physical_gate.json"
ARMS = ("control", "candidate")


def comparison():
    request = json.loads(Path(__file__).with_name("request.json").read_text())
    kind = request.get("comparison", "combined")
    if kind not in ("combined", "history", "retirement", "pressure", "line_moves", "score_cdf"):
        raise ValueError("Unknown physical comparison")
    return kind


def options(work, arm, *, output=None):
    output = work / arm if output is None else output
    args = [
        "--dataset", str(work / "payload"), "--artgor-source", str(work),
        "--output", str(output), "--chips", "8", "--beam", "1048576",
        "--shards", "16", "--rings", "16", "--parents", "512",
        "--final-chunk", "4096", "--s3-peer-batch-size", "4",
        "--reuse-frontier", "--packed-frontier-moves",
        "--scramble-seed", "20261122", "--scramble-depth", "20",
        "--warmup-limit", "32", "--full-layers", "4", "--deadline-seconds", "1500",
        "--paired-frontier-directory", str(output / "capture"),
    ]
    kind = comparison()
    if ((kind == "retirement" and arm == "control")
            or (kind in ("pressure", "score_cdf") and arm == "candidate")):
        # All 16 windows of the separate ninth depth. The three warm
        # measurements and the input snapshot finish before the profiler.
        args.extend(["--candidate-trace-after-full-layers", "3", "--candidate-trace-windows", "16"])
    else:
        args.append("--profile-paged-phases")
        if kind == "pressure" or (kind == "line_moves" and arm == "candidate"):
            args.append("--paged-final-trace")
    if arm == "candidate":
        if kind == "combined":
            args.append("--tune-paged-gather")
        args += ["--paired-reference", str(work / "control" / REPORT)]
    return args


def environment(work, arm):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TPUBS_EXPERIMENTAL_")}
    env.update(JAX_PLATFORMS="tpu", JAX_ENABLE_X64="0", PYTHONPATH="src:.",
               JAX_COMPILATION_CACHE_DIR=str(work / "xla"),
               JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="none",
               TPUBS_EXPERIMENTAL_WORD_FEATURES="1")
    kind = comparison()
    enabled = set()
    if kind in ("pressure", "line_moves", "score_cdf"):
        enabled.update(("HISTORY", "RETIRE"))
    # Reproduce prior comparisons even after a policy becomes the default.
    env["TPUBS_EXPERIMENTAL_LINE_MOVES"] = "0"
    env["TPUBS_EXPERIMENTAL_PRESSURE_CDF"] = "0"
    if kind == "score_cdf":
        enabled.add("UNION")
        env["TPUBS_EXPERIMENTAL_LINE_MOVES"] = "1"
        env["TPUBS_EXPERIMENTAL_PRESSURE_CDF"] = "1" if arm == "candidate" else "0"
    if kind == "line_moves":
        env["TPUBS_EXPERIMENTAL_LINE_MOVES"] = "1" if arm == "candidate" else "0"
        enabled.add("UNION")
    elif kind == "retirement":
        enabled.add("HISTORY")
    if arm == "candidate":
        enabled.add("HISTORY")
        if kind in ("retirement", "combined"):
            enabled.add("RETIRE")
        if kind in ("combined", "pressure"):
            enabled.add("UNION")
    for name in ("HISTORY", "RETIRE", "UNION"):
        env["TPUBS_EXPERIMENTAL_R8_" + name] = "1" if name in enabled else "0"
    if arm == "control" or kind != "combined":
        env["TPUBS_EXPERIMENTAL_R8_GATHER"] = "0"
    return env


def check(work, *, root_only=False):
    """Exercise the real loader, scramble and CLI up to TPU discovery."""
    from unittest.mock import patch
    from benchmarks import beam_cube555_scale_physical_gate as scale
    from benchmarks.beam_cube555_model_search_physical_gate import _load_module_from_path
    from benchmarks.layernorm_quality import load_puzzle

    model = work / "payload/model"
    puzzle = load_puzzle(model / "puzzle_info.json", state_len=150, move_count=30)
    kind = comparison()
    if kind != "combined":
        base, variant = (environment(work, name) for name in ARMS)
        changed = {key for key in base.keys() | variant.keys() if base.get(key) != variant.get(key)}
        axis = {"history": "R8_HISTORY", "retirement": "R8_RETIRE",
                "pressure": "R8_UNION", "line_moves": "LINE_MOVES",
                "score_cdf": "PRESSURE_CDF"}[kind]
        if changed != {"TPUBS_EXPERIMENTAL_" + axis}:
            raise ValueError("Unexpected additional switch in " + kind)
    if not root_only:
        loader = _load_module_from_path("tpu_gate_pinned_artgor_jax_model", work / "jax_model.py")
        if not loader.load_params_from_pt(model / "q555_2k_BEST.pt"):
            raise ValueError("Empty model")
    verify = json.loads(Path(__file__).with_name("request.json").read_text()).get("verify_root")

    def before_device(args, report, target, started):
        task, _ = scale.make_scrambled_task(
            puzzle, scramble_depth=args.scramble_depth, seed=args.scramble_seed)
        if (task.initial_state == puzzle.solved).all():
            raise ValueError("Empty scramble")
        if root_only:
            from root_history import check_delivery
            check_delivery(puzzle, args, work / "root.json")
        elif verify and not args.paired_reference:
            from root_history import check_readback
            check_readback(puzzle, args, task.initial_state)
        report.update(status="arguments_only", stage="before_device")

    if root_only:
        workdir = work / "root-probe"
        with patch.object(scale, "run_scale", before_device):
            scale.main(options(work, "control", output=workdir))
        outcome = json.loads((workdir / REPORT).read_text())
        if outcome["status"] != "arguments_only":
            trace = work / "root.json"
            partial = json.loads(trace.read_text()) if trace.exists() else {}
            partial["error_type"] = outcome.get("failure_kind", "unknown")
            partial["locations"] = [line.strip().split('", line ')[-1] for line in
                                    outcome.get("traceback", "").splitlines()
                                    if line.strip().startswith('File "') and '", line ' in line][-6:]
            trace.write_text(json.dumps(partial))
            raise RuntimeError("Root trial failed")
        return

    with patch.object(scale, "run_scale", before_device):
        for arm in ARMS:
            scale.main(options(work, arm))
            if json.loads((work / arm / REPORT).read_text())["status"] != "arguments_only":
                raise RuntimeError("Invalid arguments for " + arm)
    print("Loaded real model and puzzle on CPU. Parsed both commands. TPU execution excluded.")


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    work = Path(path).resolve()
    if mode in ("prepare", "check"):
        prepare(work)
        if mode == "check":
            check(work)
    elif mode == "root":
        os.environ.update(environment(work, "candidate"))
        check(work, root_only=True)
    elif mode in ARMS:
        # No command-line secrets. Replace this process so the launcher's
        # deadline also applies while the JAX backend compiles.
        os.execve(sys.executable, [sys.executable, "-B", "-m", MODULE, *options(work, mode)],
                  environment(work, mode))
    else:
        raise ValueError("Unknown mode")
