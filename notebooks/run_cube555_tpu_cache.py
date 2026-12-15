"""Package notebook source, or build and verify its persistent TPU XLA cache."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter
import zipfile


CACHE_NAME = "tpubeamsearch-xla-cache.tar.gz"
NOTEBOOK_NAME = "cube555_tpu_beam_q.ipynb"
INPUTS_NAME = "cube555_tpu_beam_q_inputs.zip"
CACHE_KEY = re.compile(r"[A-Za-z0-9_.$-]+-[0-9a-f]{64}")
AOT_FILE = re.compile(r"consumer-block-owned-w[1-9][0-9]*\.pkl")


def package_source_inputs(destination, *, source_tree, loader_inputs):
    """Package the current source with the existing pinned notebook loader.

    This does not copy an old executable cache into a changed source release.
    Rebuild it with the ordinary cache-validation mode for the intended TPU.
    """
    source_tree = source_tree.resolve(strict=True)
    package = source_tree / "src" / "tpu_beam_search"
    benchmarks = source_tree / "benchmarks"
    if not package.is_dir() or not (benchmarks / "beam_cube555_model_search_physical_gate.py").is_file():
        raise ValueError("source_tree must contain the ordinary package and Cube555 notebook loader")
    if loader_inputs.suffix == ".zip":  # Existing callers may supply a previous kit.
        with zipfile.ZipFile(loader_inputs) as previous:
            pinned_loader = previous.read("wide-artgor.tar.gz")
    else:
        pinned_loader = loader_inputs.read_bytes()
    modules = sorted((*package.rglob("*.py"), *benchmarks.glob("*.py"),
                      source_tree / "pyproject.toml"))
    payload = io.BytesIO()
    with gzip.GzipFile(fileobj=payload, mode="wb", filename="", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for path in modules:
                content = path.read_bytes()
                entry = tarfile.TarInfo(path.relative_to(source_tree).as_posix())
                entry.size, entry.mode, entry.mtime = len(content), 0o644, 0
                archive.addfile(entry, io.BytesIO(content))
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + ".",
                                     suffix=".tmp", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        with zipfile.ZipFile(pending, "w") as output:
            output.writestr(zipfile.ZipInfo("source.tar.gz"), payload.getvalue())
            output.writestr(zipfile.ZipInfo("wide-artgor.tar.gz"), pinned_loader)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Packaged {len(modules)} current source files and the pinned loader in {destination}.")


def run_notebook(notebook_path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            started = perf_counter()
            print(f"Cell {index}", flush=True)
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
            print(f"Cell {index} finished in {perf_counter() - started:.3f} s", flush=True)


def execute_phase(script, notebook_path, work, env, *, archive=None, existing_cache=None,
                  owned_aot_directory=None, owned_aot_write=False):
    work.mkdir()
    env = {
        **env,
        "TPUBS_WORK": str(work),
        "TPUBS_FRESH_CACHE": "1" if archive is None and existing_cache is None else "0",
        "TPUBS_REQUIRE_PRECOMPILED": "0" if archive is None else "1",
        "TPUBS_CACHE_TAR": "" if archive is None else str(archive),
        "TPUBS_CACHE_SHA256": "",
        "TPUBS_OWNED_AOT_DIRECTORY": "" if owned_aot_directory is None else str(owned_aot_directory),
        "TPUBS_OWNED_AOT_WRITE": "1" if owned_aot_write else "0",
    }
    if existing_cache is not None:
        env["JAX_COMPILATION_CACHE_DIR"] = str(existing_cache.resolve(strict=True))
    command = [sys.executable, str(script), "--execute-notebook", str(notebook_path)]
    started = perf_counter()
    log_path = work / "notebook.log"
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace") as process, log_path.open("w", encoding="utf-8") as log:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if process.wait() != 0:
            raise ChildProcessError(f"Notebook exited {process.returncode}. See {log_path}.")
    report = json.loads((work / "cube555-search.json").read_text(encoding="utf-8"))
    return report, perf_counter() - started


def owned_aot_artifact(report, *, statuses):
    """Check the actual optional consumer outcome, separately from JIT keys."""
    aot = report["cache"].get("owned_aot", {})
    if not aot.get("enabled") or aot.get("status") not in statuses:
        raise ValueError(f"Owned consumer AOT was not {', '.join(statuses)}: {aot}")
    files = aot.get("files", [])
    if (not files or len(files) != len(set(files))
            or not all(isinstance(name, str) and AOT_FILE.fullmatch(name) for name in files)
            or not re.fullmatch(r"[0-9a-f]{64}", aot.get("profile_key", ""))):
        raise ValueError("The owned consumer AOT result has invalid artifact names or profile.")
    return aot


def write_archive(archive, report):
    cache = report["cache"]
    cache_dir = Path(cache["directory"])
    keys = sorted(set(cache["keys"]))
    if not keys or not all(CACHE_KEY.fullmatch(key) for key in keys):
        raise ValueError("The notebook did not produce valid persistent executable keys.")
    manifest = {"format": 1, "profile": cache["profile"], "keys": keys,
                "geometry": report["geometry"]}
    aot = None
    if cache["profile"].get("owned_aot", False):
        # Exporting the consumer can use an extra JIT backend key. Only the
        # separate AOT-loaded seed process determines this archive's keys.
        aot = owned_aot_artifact(report, statuses=("loaded",))
        manifest["owned_aot"] = {
            "backend_seed_stage": "backend_seed_with_owned_aot",
            "files": [f"owned-aot/{aot['profile_key']}/{name}" for name in aot["files"]]}
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    with tarfile.open(archive, "w:gz", compresslevel=1) as bundle:
        info = tarfile.TarInfo("cache-profile.json")
        info.size = len(payload)
        bundle.addfile(info, io.BytesIO(payload))
        for key in keys:
            filename = f"{key}-cache"
            bundle.add(cache_dir / filename, arcname=filename, recursive=False)
        if aot is not None:
            for name, member in zip(aot["files"], manifest["owned_aot"]["files"], strict=True):
                path = Path(aot["directory"]) / name
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"The owned consumer AOT file is not a regular file: {path}")
                bundle.add(path, arcname=member, recursive=False)


def verify_seed_replay(required_keys, cache):
    """Require cold-run programs to hit without erasing any earlier miss."""
    required = set(required_keys)
    misses = set(cache["miss_keys"])
    seeded_misses = required & misses
    missing_hits = required - set(cache["seed_hits"])
    if seeded_misses or missing_hits:
        raise ValueError(
            "A fresh process did not reuse the required precompiled programs: "
            f"{len(seeded_misses)} seeded misses, {len(missing_hits)} missing hits.")
    unseeded_misses = misses - required
    if unseeded_misses:
        raise ValueError(
            f"A fresh process compiled {len(unseeded_misses)} unseeded used programs.")


def build_and_verify(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="cache-validation-", dir=output))
    script = Path(__file__).resolve()
    notebook_path = args.notebook.resolve()
    first_work = run_dir / ("aot-export" if getattr(args, "owned_aot", False) else "prewarm")
    # When no dataset was supplied the notebook obtains the pinned release.
    # Reuse that verified payload for subsequent fresh processes.
    dataset = args.dataset.resolve() if args.dataset else first_work / "payload"
    env = {
        **os.environ,
        "TPUBS_DATASET": str(dataset),
        # The speed launcher can omit small programs from the VM cache.
        # The notebook seed needs every program used by the reference row.
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
    }
    if getattr(args, "profile", None):
        env["TPUBS_PROFILE"] = args.profile
    if getattr(args, "inputs_zip", None):
        # Use the very same attachment and loader as the Kaggle notebook.
        # Keep unrelated VM archives out of automatic discovery.
        env.update(TPUBS_INPUTS_ZIP=str(args.inputs_zip.resolve(strict=True)),
                   TPUBS_INPUT=str(run_dir / "empty-input"), TPUBS_SOURCE_TAR="",
                   TPUBS_ARTGOR_SOURCE="")
    else:
        env.update(TPUBS_SOURCE_TAR=str(args.source_tar.resolve()),
                   TPUBS_ARTGOR_SOURCE=str(args.artgor_source.resolve()),
                   TPUBS_INPUTS_ZIP="")
    # The verification process must start from an empty writable directory and
    # obtain every hit from the exported seed, even if the VM has older caches.
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    aot_build = None
    aot_directory = None
    seed_stages = []
    if getattr(args, "owned_aot", False):
        env["TPUBS_OWNED_AOT"] = "1"
        aot_build, seconds = execute_phase(
            script, notebook_path, run_dir / "aot-export", env,
            existing_cache=args.existing_cache, owned_aot_write=True)
        aot = owned_aot_artifact(aot_build, statuses=("written", "loaded"))
        aot_directory = Path(aot["directory"])
        seed_stages.append({"mode": "owned_aot_export", "process_seconds": seconds,
                            "search_seconds": aot_build["elapsed_s_including_first_compile"],
                            "owned_aot_status": aot["status"]})
    else:
        env["TPUBS_OWNED_AOT"] = "0"
    prewarm, build = execute_phase(
        script, notebook_path, run_dir / "prewarm", env,
        # Only actual backend lookup events become required seed keys, even
        # when this directory also contains the skipped owned consumer key.
        existing_cache=args.existing_cache,
        owned_aot_directory=aot_directory)
    if aot_build is not None:
        owned_aot_artifact(prewarm, statuses=("loaded",))
        seed_stages.append({"mode": "backend_seed_with_owned_aot", "process_seconds": build,
                            "search_seconds": prewarm["elapsed_s_including_first_compile"]})
        match = ("status", "published_counts", "geometry", "exactly_replayed_paths")
        if any(aot_build[field] != prewarm[field] for field in match):
            raise ValueError(f"AOT-loaded seed differs from the original public search. See {run_dir}.")
    required_keys = set(prewarm["cache"]["keys"])
    candidate = run_dir / CACHE_NAME
    write_archive(candidate, prewarm)
    warm, load = execute_phase(script, notebook_path, run_dir / "warm", env,
                               archive=candidate)
    if aot_build is not None:
        owned_aot_artifact(warm, statuses=("loaded",))
    match_fields = ("status", "published_counts", "geometry", "exactly_replayed_paths")
    if any(prewarm[field] != warm[field] for field in match_fields):
        raise ValueError(f"Prewarmed search result differs from its cold run. See {run_dir}.")
    try:
        verify_seed_replay(required_keys, warm["cache"])
    except ValueError as error:
        raise ValueError(f"{error} See {run_dir}.") from error
    with candidate.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    verified_archive = output / CACHE_NAME
    candidate.replace(verified_archive)
    receipt = {
        "status": "passed", "profile": warm["cache"]["profile"],
        "geometry": warm["geometry"], "archive": str(verified_archive),
        "archive_sha256": checksum, "required_keys": len(required_keys),
        "build_process_seconds": build, "warm_process_seconds": load,
        "build_started_with_existing_cache": args.existing_cache is not None,
        "build_search_seconds": prewarm["elapsed_s_including_first_compile"],
        "warm_search_seconds": warm["elapsed_s_including_first_compile"],
        "outputs": str(run_dir),
        "owned_aot": {"enabled": aot_build is not None,
                      "warm_status": warm["cache"].get("owned_aot", {}).get("status")},
        "seed_stages": seed_stages,
    }
    report_path = output / "cache-verification.json"
    report_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {receipt['required_keys']} persistent cache hits. See {report_path}.")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--execute-notebook":
        run_notebook(Path(sys.argv[2]))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-source", type=Path, nargs="?", metavar="INPUTS_ZIP",
                        const=Path(__file__).with_name(INPUTS_NAME),
                        help="package current source and loader (default: refresh the notebook ZIP)")
    parser.add_argument("--source-tree", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--loader-inputs", type=Path,
                        default=Path(__file__).with_name("wide-artgor.tar.gz"),
                        help="pinned loader archive or a prior notebook inputs ZIP")
    parser.add_argument("--notebook", type=Path, default=Path(__file__).with_name(NOTEBOOK_NAME))
    parser.add_argument("--inputs-zip", type=Path, help="prewarm directly from the Kaggle input ZIP")
    parser.add_argument("--profile", choices=("auto", "k1m", "k100m"),
                        help="use the notebook's named geometry for all cache phases")
    parser.add_argument("--source-tar", type=Path)
    parser.add_argument("--artgor-source", type=Path)
    parser.add_argument("--dataset", type=Path, help="model/ and competition/ root, otherwise download the pinned release")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--existing-cache", type=Path,
                        help="reuse an existing JAX cache during build; verification uses only the exported seed")
    parser.add_argument("--owned-aot", action="store_true",
                        help="also export the trusted owned consumer and verify fresh AOT loading; experimental")
    args = parser.parse_args()
    if args.package_source is not None:
        package_source_inputs(args.package_source, source_tree=args.source_tree,
                              loader_inputs=args.loader_inputs)
        return
    if args.output is None:
        parser.error("cache build/verification requires --output")
    if args.inputs_zip is not None:
        if args.source_tar or args.artgor_source:
            parser.error("choose --inputs-zip or --source-tar with --artgor-source")
    elif not (args.source_tar and args.artgor_source):
        parser.error("supply --inputs-zip or --source-tar with --artgor-source")
    build_and_verify(args)


if __name__ == "__main__":
    main()
