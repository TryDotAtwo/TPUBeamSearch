"""This file is sent verbatim to the TPU as an instance startup script."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def send(bucket, run, name, data):
    """Use the attached create-only account. Never overwrite an earlier result."""
    blob = isinstance(data, Path)
    key = data.name if blob else name + ".json"
    query = urlencode({"uploadType": "media", "ifGenerationMatch": "0",
                       "name": f"actions/{run}/{key}"})
    endpoint = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{query}"
    if not blob:
        payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    for delay in (0, 2, 5, 10, 20):
        time.sleep(delay)
        try:
            request = Request(
                "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                headers={"Metadata-Flavor": "Google"})
            with urlopen(request, timeout=8) as r:
                token = json.load(r)["access_token"]
            if blob:
                with data.open("rb") as stream:
                    request = Request(endpoint, data=stream, headers={
                        "Content-Type": "application/zip", "Authorization": "Bearer " + token,
                        "Content-Length": str(data.stat().st_size)})
                    with urlopen(request, timeout=240) as r:
                        r.read()
            else:
                request = Request(endpoint, data=payload, headers={
                    "Content-Type": "application/json", "Authorization": "Bearer " + token})
                with urlopen(request, timeout=25) as r:
                    r.read()
            return
        except HTTPError as e:
            if e.code == 412:
                return
            if e.code not in (403, 408, 429, 500, 502, 503, 504):
                raise
        except (URLError, OSError):
            pass
    raise RuntimeError("Could not deliver result")


def run(sha, bucket, launch):
    root = Path(tempfile.mkdtemp(prefix="tpubs-"))
    repo = root / "repo"
    work = root / "cube"
    repo.mkdir()
    started = time.monotonic()
    receipt = {"sha": sha, "launch": launch, "ok": False, "arms": {}}

    def step(name, cmd, seconds, **kw):
        receipt["stage"] = name
        with (root / (name + ".log")).open("wb") as out:
            subprocess.run(cmd, check=True, cwd=kw.pop("cwd", repo), timeout=seconds,
                           stdout=out, stderr=subprocess.STDOUT, **kw)

    try:
        send(bucket, launch, "started", {"sha": sha})
        step("source", ["curl", "--proto", "=https", "--proto-redir", "=https",
                        "-fsSL", "--retry", "2", "--max-time", "100",
                        f"https://codeload.github.com/TryDotAtwo/TPUBeamSearch/tar.gz/{sha}",
                        "-o", str(root / "source.tgz")], 240)
        step("unpack", ["tar", "-xzf", str(root / "source.tgz"),
                        "--no-same-owner", "--strip-components=1"], 120)
        step("environment", ["bash", "ops/tpu/runtime.sh", str(root)], 420)
        command = [str(root / "venv/bin/python"), "-B", "ops/tpu/paired.py"]
        request = json.loads((repo / "ops/tpu/request.json").read_text())
        if request.get("workload") == "portable":
            import mmap
            uv = str(root / "tools/bin/uv")
            python = str(root / "venv/bin/python")
            step("wheel", [uv, "pip", "install", "--python", python, "--no-deps", "."],
                 180, env=dict(os.environ, UV_CACHE_DIR=str(root / "uv-cache")))
            receipt["prepare_seconds"] = time.monotonic() - started
            output = root / "search.json"
            spec = request["case"]
            env = dict(os.environ, JAX_PLATFORMS="tpu", JAX_ENABLE_X64="0",
                       JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="none")
            env.pop("PYTHONPATH", None)

            def boundary():
                path = root / "score_boundary.json"
                try:
                    step("score_boundary", [python, "-B", str(repo / "ops/tpu/score_boundary.py"),
                         str(work), str(path)], 240, cwd=root,
                         env=dict(env, JAX_COMPILATION_CACHE_DIR=str(root / "score-xla")))
                    receipt["score_boundary"] = json.loads(path.read_text())
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    receipt["score_boundary"] = {"reason": type(exc).__name__}
                    trace = root / "score_boundary.log"
                    if trace.exists():
                        receipt["score_diagnosis"] = trace.read_text(errors="replace")[-4096:]

            if spec.get("score_only"):
                boundary()
                receipt.update(ok="keys" in receipt["score_boundary"], stage="score_only")
                return

            command_prefix = [str(root / "venv/bin/tpubeam")]
            if spec.get("implicit"):
                b, depth = spec["prefix_tree"]
                command_prefix = [python, "-B", str(repo / "examples/layered_graph.py")]
                task = [str(b), str(depth), "--implicit", "--first", str(spec.get("first", 0)),
                        "--parallel-prefix", str(spec.get("parallel_prefix", 0)),
                        "--root-prefix", str(spec.get("root_prefix", 0)), "--"]
            elif "prefix_tree" in spec:
                b, depth = spec["prefix_tree"]
                graph = root / "layered.npz"
                step("graph", [python, "examples/layered_graph.py", str(b), str(depth), str(graph),
                               "--parallel-prefix", str(spec.get("parallel_prefix", 0)),
                               "--root-prefix", str(spec.get("root_prefix", 0))], 120)
                task = ["solve", str(graph)]
            elif "star_positions" in spec:
                # An ordinary graph JSON. No case logic is imported by the solver.
                step("graph", [python, "examples/star_transpositions.py", str(spec["star_positions"]),
                               "--copies", str(spec.get("star_copies", 1))], 60)
                task = ["solve", str(root / "graph.log")]
            else:
                task = ["cube555", "--row", str(spec["row"]), "--scramble", str(spec["scramble"]),
                        "--seed", str(spec["seed"])]
            args = [*command_prefix, *task,
                    "--beam", str(spec["beam"]), "--max-steps", str(spec["depth"]),
                    "--cache-dir", str(work), "--timings", "--output", str(output)]
            if spec.get("measure_full_layer"):
                args.append("--measure-full-layer")
                if "budget_seconds" in spec:
                    args.extend(["--forecast-budget-seconds", str(spec["budget_seconds"])])
            if spec.get("verify_frontier"):
                args.append("--verify-frontier")
            if spec.get("tune_gather"):
                args.append("--tune-paged-gather")
            if spec.get("export_cache"):
                # Nested Mosaic bytecode can retain installation paths
                # even if JAX strips the outer computation's debug info.
                env.update(JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS="1",
                           JAX_TRACEBACK_IN_LOCATIONS_LIMIT="0")
            if spec.get("cache_replay"):
                env.update(JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
                           JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
                           JAX_COMPILATION_CACHE_MAX_SIZE="-1",
                           JAX_COMPILATION_CACHE_DIR=str(work / "xla"))
            if spec.get("profile"):
                for lib in (root / "venv/lib").glob("python*/site-packages/libtpu/libtpu.so"):
                    with lib.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as image:
                        if image.find(b"xla_xprof_register_llo_debug_info") != -1:
                            env["LIBTPU_INIT_ARGS"] = (env.get("LIBTPU_INIT_ARGS", "") +
                                                      " --xla_xprof_register_llo_debug_info=true").strip()
                            receipt["llo_flag"] = True
                args.extend(["--trace-dir", str(root / "trace"), "--trace-depth", str(spec["depth"])])
            try:
                step("installed", args, 2400, env=env, cwd=root)
                receipt["worker_through_search_seconds"] = time.monotonic() - started
            finally:
                if output.is_file():
                    receipt["search"] = json.loads(output.read_text())
                else:
                    # Private diagnostics only. The publisher has no path to this log.
                    with (root / "installed.log").open("rb") as log:
                        log.seek(max(0, os.fstat(log.fileno()).st_size - 16384))
                        receipt["diagnosis"] = log.read().decode(errors="replace")
            if receipt["search"]["status"] != "complete":
                raise RuntimeError("Portable search incomplete")
            if spec.get("profile"):
                try:
                    step("profile", [python, "ops/tpu/xprof_report.py", str(root)], 480)
                    receipt["profile"] = json.loads((root / "profile.json").read_text())
                except Exception as exc:
                    if (root / "profile.json").is_file():
                        receipt["profile"] = json.loads((root / "profile.json").read_text())
                    else:
                        receipt["profile"] = {"status": "unavailable", "reason": type(exc).__name__}
            if spec.get("estimate_capacity"):
                # The model is already cached. Size a fresh process only after
                # recording the measured search, without another search or trace.
                capacity = root / "capacity.json"
                try:
                    step("capacity", [args[0], "cube555", "--row", str(spec["row"]),
                                      "--cache-dir", str(work), "--plan", "--beam", "max",
                                      "--max-steps", str(spec["depth"]), "--output", str(capacity)],
                         180, env=env, cwd=root)
                    receipt["capacity"] = json.loads(capacity.read_text())
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    receipt["capacity"] = {"status": "unavailable", "reason": type(exc).__name__}
            if spec.get("export_cache"):
                # The notebook gets a clean writable cache and its own copy
                # of the pinned inputs, as on a new Kaggle session.
                archive = root / "tpubeamsearch-xla-cache.zip"
                try:
                    step("pack_cache", [python, "-B", "-m", "tpu_beam_search.beam_cache_seed",
                         str(work / "xla"), str(archive)], 240, cwd=root)
                    info = json.loads((root / "pack_cache.log").read_text().splitlines()[-1])
                    target = receipt["search"]["cache_target"]
                    if not target:
                        raise ValueError("Unidentified wheel or topology")
                    notebook_env = dict(env, JAX_COMPILATION_CACHE_DIR=str(root / "notebook-xla"),
                                        XDG_CACHE_HOME=str(root / "notebook-home"),
                                        UV_CACHE_DIR=str(root / "uv-cache"),
                                        PATH=str(root / "tools/bin") + os.pathsep + os.environ["PATH"])
                    before = time.monotonic()
                    step("notebook", [python, "-B", str(repo / "ops/tpu/run_release_notebook.py"),
                         "--revision", sha, str(archive), info["sha256"], target], 1200, env=notebook_env, cwd=root)
                    warm = json.loads((root / "cube555-result.json").read_text())
                    receipt["cache_replay"] = dict(process_seconds=time.monotonic() - before,
                        entries=info["entries"], seed_bytes=info["seed_bytes"], result=warm)
                    stats = warm["cache_stats"]
                    if (warm.get("cache_seed", {}).get("status") == "installed"
                            and warm["cache_target"] == target
                            and stats["used_keys"] == stats["hit_keys"] > 0
                            and not stats["missed_keys"]):
                        send(bucket, launch, "cache", archive)
                        receipt["cache_archive"] = dict(info, target=target)
                except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
                    receipt.setdefault("cache_replay", {"reason": type(exc).__name__})
                    log = root / (receipt["stage"] + ".log")
                    if log.is_file():
                        receipt["cache_diagnosis"] = log.read_text(errors="replace")[-4096:]
            elif spec.get("cache_replay"):
                # A new process sees a clean cache populated only with the
                # compiler entries from this search. Keep model inputs in place.
                import shutil
                import re
                replica = root / "replay-xla"
                fresh = root / "fresh.json"
                try:
                    replica.mkdir(mode=0o700)
                    count = size = 0
                    for path in (work / "xla").glob("*-cache"):
                        if (not re.fullmatch(r"[A-Za-z0-9_.$-]+-[0-9a-f]{64}-cache", path.name)
                                or path.is_symlink() or not path.is_file()):
                            continue
                        shutil.copyfile(path, replica / path.name)
                        count += 1
                        size += path.stat().st_size
                    if not count:
                        raise ValueError("No prewarmed entries")
                    before = time.monotonic()
                    step("cache_replay", [args[0], "cube555", "--row", str(spec["row"]),
                         "--beam", str(spec["beam"]), "--max-steps", str(spec["depth"]),
                         "--cache-dir", str(work), "--cache-stats", "--timings", "--output", str(fresh)],
                         720, env=dict(env, JAX_COMPILATION_CACHE_DIR=str(replica)), cwd=root)
                    receipt["cache_replay"] = dict(process_seconds=time.monotonic() - before,
                        entries=count, seed_bytes=size, result=json.loads(fresh.read_text()))
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    receipt["cache_replay"] = {"reason": type(exc).__name__}
            if spec.get("score_boundary"):
                boundary()
            receipt.update(ok=True, stage="complete")
            return
        step("inputs", [*command, "prepare", str(work)], 240)
        receipt["prepare_seconds"] = time.monotonic() - started
        if request.get("verify_root") is True:
            try:
                step("root", [*command, "root", str(work)], 360,
                     env=dict(os.environ, PYTHONPATH="src:.", JAX_PLATFORMS="tpu"))
            finally:
                if (work / "root.json").is_file():
                    receipt["root"] = json.loads((work / "root.json").read_text())
            if receipt.get("root", {}).get("phase") != "verified":
                raise ValueError("Root not accepted")
            send(bucket, launch, "root", {"sha": sha, "ok": True})
        for arm in ("control", "candidate"):
            try:
                step(arm, [*command, arm, str(work)], 1560)
            finally:
                path = work / arm / "beam_cube555_scale_physical_gate.json"
                if path.is_file():
                    # Only the private project outbox can receive the driver's
                    # diagnostics. The controller projects public measurements.
                    receipt["arms"][arm] = json.loads(path.read_text())
            if receipt["arms"][arm]["status"] != "passed":
                raise RuntimeError("Search did not complete")
            if arm == "control":
                send(bucket, launch, "control", receipt)
        receipt.update(ok=True, stage="complete")
    except Exception as exc:
        receipt["error"] = type(exc).__name__
        if isinstance(exc, subprocess.CalledProcessError):
            receipt["exit"] = exc.returncode
    finally:
        receipt["elapsed_seconds"] = time.monotonic() - started
        send(bucket, launch, "result", receipt)


if __name__ == "__main__":
    run(*sys.argv[1:])
