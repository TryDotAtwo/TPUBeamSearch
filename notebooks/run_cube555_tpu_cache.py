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
CACHE_KEY = re.compile(r"[A-Za-z0-9_.$-]+-[0-9a-f]{64}")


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
    with zipfile.ZipFile(loader_inputs) as previous:
        pinned_loader = previous.read("wide-artgor.tar.gz")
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
            output.writestr("source.tar.gz", payload.getvalue())
            output.writestr("wide-artgor.tar.gz", pinned_loader)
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


def execute_phase(script, notebook_path, work, env, *, archive=None, existing_cache=None):
    work.mkdir()
    env = {
        **env,
        "TPUBS_WORK": str(work),
        "TPUBS_FRESH_CACHE": "1" if archive is None and existing_cache is None else "0",
        "TPUBS_REQUIRE_PRECOMPILED": "0" if archive is None else "1",
        "TPUBS_CACHE_TAR": "" if archive is None else str(archive),
        "TPUBS_CACHE_SHA256": "",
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


def write_archive(archive, report):
    cache = report["cache"]
    cache_dir = Path(cache["directory"])
    keys = sorted(set(cache["keys"]))
    if not keys or not all(CACHE_KEY.fullmatch(key) for key in keys):
        raise ValueError("The notebook did not produce valid persistent executable keys.")
    manifest = {"format": 1, "profile": cache["profile"], "keys": keys,
                "geometry": report["geometry"]}
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    with tarfile.open(archive, "w:gz", compresslevel=1) as bundle:
        info = tarfile.TarInfo("cache-profile.json")
        info.size = len(payload)
        bundle.addfile(info, io.BytesIO(payload))
        for key in keys:
            filename = f"{key}-cache"
            bundle.add(cache_dir / filename, arcname=filename, recursive=False)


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
    env = {
        **os.environ,
        "TPUBS_SOURCE_TAR": str(args.source_tar.resolve()),
        "TPUBS_ARTGOR_SOURCE": str(args.artgor_source.resolve()),
        "TPUBS_DATASET": str(args.dataset.resolve()),
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
    }
    # The verification process must start from an empty writable directory and
    # obtain every hit from the exported seed, even if the VM has older caches.
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    prewarm, build = execute_phase(
        script, notebook_path, run_dir / "prewarm", env, existing_cache=args.existing_cache)
    required_keys = set(prewarm["cache"]["keys"])
    candidate = run_dir / CACHE_NAME
    write_archive(candidate, prewarm)
    warm, load = execute_phase(script, notebook_path, run_dir / "warm", env,
                               archive=candidate)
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
    }
    report_path = output / "cache-verification.json"
    report_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {receipt['required_keys']} persistent cache hits. See {report_path}.")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--execute-notebook":
        run_notebook(Path(sys.argv[2]))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-source", type=Path, metavar="INPUTS_ZIP",
                        help="package current source plus the pinned loader; no TPU or executable cache")
    parser.add_argument("--source-tree", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--loader-inputs", type=Path,
                        default=Path(__file__).with_name("cube555_tpu_beam_q_inputs.zip"))
    parser.add_argument("--notebook", type=Path, default=Path(__file__).with_name(NOTEBOOK_NAME))
    parser.add_argument("--source-tar", type=Path)
    parser.add_argument("--artgor-source", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--existing-cache", type=Path,
                        help="reuse an existing JAX cache during build; verification uses only the exported seed")
    args = parser.parse_args()
    if args.package_source is not None:
        package_source_inputs(args.package_source, source_tree=args.source_tree,
                              loader_inputs=args.loader_inputs)
        return
    missing = ["--" + name.replace("_", "-") for name in (
        "source_tar", "artgor_source", "dataset", "output") if getattr(args, name) is None]
    if missing:
        parser.error("cache build/verification requires " + ", ".join(missing))
    build_and_verify(args)


if __name__ == "__main__":
    main()
