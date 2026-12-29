"""This file is sent verbatim to the TPU as an instance startup script."""
import json
import os
from pathlib import Path
import re
import shutil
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


# One deadline for the whole Cloud TPU allocation. Queue wait is separate.
ACTIVE_SECONDS = 56 * 60
_API = "https://api.github.com/repos/TryDotAtwo/TPUBeamSearch"
_BRANCH = "codex/tpu-remote-20261226"
_LOOKUP = 8  # Existing GET timeout, included in each additional idle decision.


def graph_case(spec):
    return "prefix_tree" in spec or "star_positions" in spec


def continuation(spec):
    """Accept data for the installed CLI only. No program, URL, path or shell options."""
    if not isinstance(spec, dict):
        raise ValueError("Expected a search case")
    ints = {"beam", "depth"}
    flags = {"verify_frontier"}
    if graph_case(spec):
        if spec.get("verify_frontier") is not True:
            raise ValueError("Graph follow-ups require ordered replay")
        if "prefix_tree" in spec:
            ints.update(("parallel_prefix", "root_prefix", "first"))
            flags.update(("implicit", "check_compact_csr"))
        else:
            ints.update(("star_positions", "star_copies"))
    else:
        ints.update(("row", "scramble", "seed", "budget_seconds"))
        flags.update(("measure_full_layer", "estimate_capacity", "tune_gather", "profile"))
    if (spec.keys() - ints - flags - {"prefix_tree"} or
            any(type(spec[k]) is not bool for k in flags & spec.keys()) or
            any(type(spec[k]) is not int or spec[k] < 0 for k in ints & spec.keys()) or
            not 0 < spec.get("beam", 0) < 1 << 31 or not spec.get("depth")):
        raise ValueError("Unexpected continuation parameters")
    if "prefix_tree" in spec:
        pair = spec["prefix_tree"]
        if not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int for x in pair):
            raise ValueError("Expected a branching factor and prefix depth")
        b, d = pair
        if (not 4 <= b <= 256 or b % 2 or not 0 < d < spec["beam"].bit_length()
                or b ** d != spec["beam"] or d + 2 != spec["depth"]):
            raise ValueError("Inconsistent layered graph request")
    elif "star_positions" in spec:
        n = spec["star_positions"]
        if (not 4 <= n <= 256 or not spec.get("star_copies", 1)
                or spec["beam"] != (n - 1) * (n - 2) + 1 or spec["depth"] != 3):
            raise ValueError("Inconsistent transposition request")
    elif (not {"row", "scramble", "seed"} <= spec.keys() or not spec["scramble"] or
          (spec.get("measure_full_layer") and (spec.get("tune_gather") or spec.get("profile"))) or
          ("budget_seconds" in spec and (not spec["budget_seconds"] or not spec.get("measure_full_layer")))):
        raise ValueError("Inconsistent model request")
    return spec


def planned_cases(request):
    items = request.get("followups", [])
    if not isinstance(items, list):
        raise ValueError("Expected an ordered list of follow-ups")
    if items and (request.get("workload") != "portable" or request["case"].get("score_only") or
                  request.get("provisioning") == "observe-spot" or "tpu7x4" in request.get("targets", [])):
        raise ValueError("Only managed portable TPU jobs can reuse the worker")
    return [request["case"], *(continuation(item) for item in items)]


def next_case(launch, sha, index, remaining):
    """Read data only. A sync can select only a commit on the trusted branch."""
    path = f"ops/tpu/queue/{launch}/{index}.json"
    deadline = time.monotonic() + min(_LOOKUP, remaining)

    def read(url, raw=False):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("No time for another queue read")
        headers = {"Accept": "application/vnd.github.raw+json"} if raw else {}
        with urlopen(Request(_API + url, headers=headers), timeout=left) as stream:
            return json.load(stream)

    item = None
    try:
        item = read(f"/contents/{path}?" + urlencode({"ref": _BRANCH}), raw=True)
        if (not isinstance(item, dict) or set(item) - {"launch", "source", "index", "case", "sync"}
                or type(item.get("sync", False)) is not bool
                or item["launch"] != launch or item["source"] != sha
                or type(item["index"]) is not int or item["index"] != index):
            raise ValueError("Continuation belongs to a different job")
        spec = continuation(item["case"])
        revision = None
        if item.get("sync"):
            # Never accept code, an arbitrary ref, or a URL from this file.
            # Bind the job to its own change, not an unrelated later HEAD.
            commits = read("/commits?" + urlencode({"sha": _BRANCH, "path": path, "per_page": 1}))
            revision = commits[0]["sha"]
            if (not re.fullmatch("[0-9a-f]{40}", revision)
                    or read(f"/contents/{path}?ref={revision}", raw=True) != item
                    or read(f"/compare/{sha}...{revision}?per_page=1")["status"] != "ahead"):
                raise ValueError("Queue change is outside the trusted launch history")
        return (spec, revision), "queued"
    except HTTPError as err:
        return None, "empty" if err.code == 404 and item is None else "unavailable"
    except (OSError, URLError):
        return None, "unavailable"
    except (ValueError, TypeError, RecursionError, IndexError, KeyError):
        return None, "rejected"


def portable_case(spec, *, initial, root, runtime, repo, work, python, sha, bucket, launch,
                  started, receipt, step):
    receipt["prepare_seconds"] = time.monotonic() - started
    output = root / "search.json"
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

    command_prefix = [str(runtime / "venv/bin/tpubeam")]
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
    if receipt["case_index"]:
        args.append("--cache-stats")
    if spec.get("measure_full_layer"):
        args.append("--measure-full-layer")
        if "budget_seconds" in spec:
            args.extend(["--forecast-budget-seconds", str(spec["budget_seconds"])])
    if spec.get("verify_frontier"):
        args.append("--verify-frontier")
    if spec.get("tune_gather"):
        args.append("--tune-paged-gather")
    # Keep the compile profile of the first task across the allocation.
    # Exporting an archive and replaying it remain per-task operations.
    if initial.get("export_cache"):
        # Nested Mosaic bytecode can retain installation paths
        # even if JAX strips the outer computation's debug info.
        env.update(JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS="1",
                   JAX_TRACEBACK_IN_LOCATIONS_LIMIT="0")
    if initial.get("cache_replay"):
        env.update(JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
                   JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
                   JAX_COMPILATION_CACHE_MAX_SIZE="-1",
                   JAX_COMPILATION_CACHE_DIR=str(work / "xla"))
    if spec.get("profile"):
        import mmap
        for lib in (runtime / "venv/lib").glob("python*/site-packages/libtpu/libtpu.so"):
            with lib.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as image:
                if image.find(b"xla_xprof_register_llo_debug_info") != -1:
                    env["LIBTPU_INIT_ARGS"] = (env.get("LIBTPU_INIT_ARGS", "") +
                                              " --xla_xprof_register_llo_debug_info=true").strip()
                    receipt["llo_flag"] = True
        args.extend(["--trace-dir", str(root / "trace"), "--trace-depth", str(spec["depth"])])
    try:
        step("installed", args, 2400, env=env, cwd=root)
        receipt["worker_through_search_seconds"] = (receipt["session_offset_seconds"] +
                                                    (time.monotonic() - started))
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
            query = [*command_prefix, *task, "--cache-dir", str(work), "--plan", "--beam", "max",
                     "--max-steps", str(spec["depth"]), "--output", str(capacity)]
            if spec.get("measure_full_layer") and "budget_seconds" in spec:
                query.extend(["--forecast-budget-seconds", str(spec["budget_seconds"])])
            step("capacity", query, 180, env=env, cwd=root)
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


def run(sha, bucket, launch, *, policy=None):
    policy = policy or {}
    born = time.time()
    session = None
    root = Path(tempfile.mkdtemp(prefix="tpubs-"))
    repo = root / "repo"
    work = root / "cube"
    repo.mkdir()
    started = time.monotonic()
    session_start = started
    deadline = session_start + ACTIVE_SECONDS
    receipt = {"sha": sha, "launch": launch, "ok": False, "arms": {}}

    def step(name, cmd, seconds=120, **kw):
        receipt["stage"] = name
        with (root / (name + ".log")).open("wb") as out:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Shared active deadline reached")
            subprocess.run(cmd, check=True, cwd=kw.pop("cwd", repo), timeout=min(seconds, remaining),
                           stdout=out, stderr=subprocess.STDOUT, **kw)

    def checkout(revision):
        # Keep the object database in this private allocation. A code
        # update fetches missing objects and checks out a clean worktree.
        if git:
            if not (repo / ".git").exists():
                step("init", [git, "init", "--quiet"])
                step("origin", [git, "remote", "add", "origin",
                                 "https://github.com/TryDotAtwo/TPUBeamSearch.git"])
                step("filter", [git, "config", "remote.origin.promisor", "true"])
                step("sparse_init", [git, "sparse-checkout", "init", "--cone"])
                step("sparse", [git, "sparse-checkout", "set", "src", "ops/tpu", "examples",
                                "notebooks", "benchmarks"])
            step("fetch", [git, "fetch", "--no-tags", "--filter=blob:none",
                           "--depth=1", "origin", revision], 240)
            step("checkout", [git, "checkout", "--detach", "--force", revision], 240)
            step("clean_build", [git, "clean", "-fdx", "--", "build", "src"], 120)
            return
        step("source", ["curl", "--proto", "=https", "--proto-redir", "=https",
                        "-fsSL", "--retry", "2", "--max-time", "100",
                        f"https://codeload.github.com/TryDotAtwo/TPUBeamSearch/tar.gz/{revision}",
                        "-o", str(root / "source.tgz")], 240)
        step("unpack", ["tar", "-xzf", str(root / "source.tgz"),
                        "--no-same-owner", "--strip-components=1"], 120)

    def contract():
        return tuple((repo / path).read_bytes() if (repo / path).is_file() else None
                     for path in ("ops/tpu/runtime.sh", "pyproject.toml", "setup.py", "setup.cfg"))

    try:
        send(bucket, launch, "started", {"sha": sha, "lease_scope": policy.get("scope"),
                                         "submitted": policy.get("submitted")})
        git = shutil.which("git") if policy else None
        checkout(sha)
        original = contract()
        request = json.loads((repo / "ops/tpu/request.json").read_text())
        cases = planned_cases(request) if request.get("workload") == "portable" else []
        have_torch = not cases
        environment = ["bash", "ops/tpu/runtime.sh", str(root)]
        before_environment = time.monotonic()
        step("environment", environment if have_torch else environment + ["--without-torch"], 420)
        env_seconds = time.monotonic() - before_environment
        command = [str(root / "venv/bin/python"), "-B", "ops/tpu/paired.py"]
        if request.get("workload") == "portable":
            sys.path.insert(0, str(repo / "ops/tpu"))
            from lease import Session
            session = Session(policy, born=born, setup=env_seconds)
            uv = str(root / "tools/bin/uv")
            python = str(root / "venv/bin/python")
            step("wheel", [uv, "pip", "install", "--python", python, "--no-deps", "."],
                 180, env=dict(os.environ, UV_CACHE_DIR=str(root / "uv-cache")))
            runtime = root
            index = 0
            spec = cases[0]
            installed = revision = sha
            while True:
                receipt.update(case_index=index, case=spec,
                               session_offset_seconds=started - session_start)
                if index:
                    root = runtime / f"case-{index}"
                    root.mkdir()
                    if revision and revision != installed:
                        if not git:
                            repo = root / "repo"
                            repo.mkdir()
                        checkout(revision)
                        if contract() != original:
                            raise RuntimeError("Incompatible TPU runtime or wheel contract")
                        step("rewheel", [uv, "pip", "install", "--python", python,
                                         "--reinstall", "--no-deps", "."], 180,
                             env=dict(os.environ, UV_CACHE_DIR=str(runtime / "uv-cache")))
                        installed = revision
                    if spec.get("profile"):
                        for directory in ("tools", "uv-cache"):
                            (root / directory).symlink_to(runtime / directory, target_is_directory=True)
                if not have_torch and not graph_case(spec):
                    # Charge only common dependencies to a future unknown
                    # workload. Torch time belongs to the first model case.
                    step("model_environment", ["bash", "ops/tpu/runtime.sh", str(runtime),
                                               "--torch-only"], 420)
                    have_torch = True
                receipt["case_source"] = installed
                portable_case(spec, initial=cases[0], root=root, runtime=runtime, repo=repo,
                              work=work, python=python, sha=sha, bucket=bucket, launch=launch,
                              started=started, receipt=receipt, step=step)
                if not receipt["ok"] or request.get("provisioning") == "observe-spot" or spec.get("score_only"):
                    return
                session.completed(time.monotonic() - started)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    receipt["queue_end"] = "deadline"
                    return

                def checkpoint():
                    if "elapsed_seconds" not in receipt:
                        receipt["elapsed_seconds"] = time.monotonic() - started
                        send(bucket, launch, f"case-{index}", receipt)

                if index + 1 < len(cases):
                    following, revision = cases[index + 1], None
                else:
                    queued, reason = session.following(
                        lambda left: next_case(launch, sha, index + 1, left), deadline, _LOOKUP,
                        before_wait=checkpoint)
                    if queued is None:
                        receipt["queue_end"] = reason
                        return
                    following, revision = queued
                # A durable prefix survives a later failure or preemption.
                # Only the terminal object releases the controller.
                checkpoint()
                index += 1
                started = time.monotonic()
                spec = following
                receipt = {"sha": sha, "launch": launch, "ok": False, "arms": {}}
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
        if session is not None:
            receipt["lease"] = session.log
        send(bucket, launch, "result", receipt)


if __name__ == "__main__":
    run(*sys.argv[1:], policy=globals().get("LEASE_POLICY"))
