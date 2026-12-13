"""Build R14 from the exact R11 source with guarded selector diagnostics."""
from datetime import datetime, timezone
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
R11_REPORT = ROOT / "test_results/tpu_v5e4_s4_rollback_pressure_20261118_r11/denied-0.json"
OUT = ROOT / "test_results/tpu_v5e4_s4_histactive_forced_rollback_20261118_r14"
ARCHIVE = OUT / "r14-source-overlay.tar.gz"
MANIFEST = OUT / "r14-source-overlay.manifest.json"
VALIDATION_FILES = (
    "validation/tpu_v5e4_s4_peer_dma_probe.py",
    "validation/tpu_v5e4_s2_prefetch_pressure.py",
    "validation/tpu_v5e4_fixed_depth.py",
    "validation/tpu_v5e4_s2_denied_probe.py",
    "validation/tpu_v5e4_s4_after_commit_rollback_probe.py",
    "validation/tpu_v5e4_s4_histactive_forced_rollback_capture_r14.py",
)


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def make_diagnostic_source(original: bytes) -> bytes:
    text = original.decode("utf-8")
    needle = """        if rollback_active is not None:
            rollback_index = 5 if work_fn is not None else 4
            active = jax.lax.cond(result[rollback_index],
                                  lambda _: rollback_active,
                                  lambda _: active, None)
"""
    replacement = """        if rollback_active is not None:
            rollback_index = 5 if work_fn is not None else 4
            raw_active = active
            restore_flag = result[rollback_index].astype(jnp.uint32)
            active = jax.lax.cond(result[rollback_index],
                                  lambda _: rollback_active,
                                  lambda _: active, None)
            if shards != 1:
                raise ValueError("R14 selector capture requires one local shard per rank")
            debug = jnp.zeros_like(active)
            debug = debug.at[0, 2].set(rollback_active[0, 0])
            debug = debug.at[0, 3].set(rollback_active[0, 1])
            debug = debug.at[0, 4].set(raw_active[0, 0])
            debug = debug.at[0, 5].set(raw_active[0, 1])
            debug = debug.at[0, 6].set(restore_flag)
            active = active.at[0, 2:7].set(debug[0, 2:7])
"""
    if text.count(needle) != 1:
        raise RuntimeError("R11 rollback block is absent or non-unique")
    return text.replace(needle, replacement).encode("utf-8")


def build() -> dict:
    report = json.loads(R11_REPORT.read_text(encoding="utf-8"))
    expected_sources = report["source_sha256"]
    if len(expected_sources) != 143:
        raise RuntimeError(f"unexpected R11 TPU source count: {len(expected_sources)}")
    if (report.get("bank_capacity") != 2048
            or report.get("beam_width") != 1024
            or not any(item.get("shape") == [4, 1, 8, 2048]
                       for item in report.get("all_array_fingerprints", []))):
        raise RuntimeError("R14 is pinned to the R11 four-rank, one-local-shard geometry")

    payloads: dict[str, bytes] = {}
    for relative, expected in sorted(expected_sources.items()):
        data = (ROOT / relative).read_bytes()
        actual = digest(data)
        if actual != expected:
            raise RuntimeError(f"local source differs from R11: {relative}")
        payloads[relative] = data

    for relative in VALIDATION_FILES:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        payloads[relative] = path.read_bytes()

    original = payloads["src/tpu_beam_search/beam_ring_round.py"]
    diagnostic = make_diagnostic_source(original)
    payloads["r13/beam_ring_round_diag.py"] = diagnostic
    payloads["r13/restore-beam_ring_round.py"] = original
    payloads["source-manifest-r11.sha256"] = "".join(
        f"{value}  {name}\n" for name, value in sorted(expected_sources.items())
    ).encode("ascii")
    payloads["R13-RUN.txt"] = (
        "Run validation.tpu_v5e4_s4_histactive_forced_rollback_capture_r14 on a four-chip v5e-4.\n"
        "The wrapper injects a common S3 refusal only after observing a committed pre-S3 S4 job.\n"
        "Require the log marker prior=True committed=True rows_unchanged=True inject=True.\n"
        "Pinned geometry is four ranks with one local shard per rank. Lanes 0-1 are live selectors;\n"
        "lanes 2-3 are saved selectors, 4-5 are pre-restore selectors, and lane 6 is the restore flag.\n"
        "The overlay refuses other local-shard counts so diagnostics cannot overwrite a live selector.\n"
        "This diagnostic overlay is temporary; restore the pinned beam_ring_round.py before exit.\n"
    ).encode("utf-8")
    payloads["SHA256SUMS"] = "".join(
        f"{digest(data)}  {name}\n" for name, data in sorted(payloads.items())
    ).encode("ascii")

    if ARCHIVE.exists() or MANIFEST.exists():
        raise FileExistsError("refusing to overwrite an existing R13 package artifact")
    OUT.mkdir(parents=True, exist_ok=True)
    with ARCHIVE.open("xb") as raw:
        with GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0) as packed:
            with tarfile.open(fileobj=packed, mode="w") as archive:
                for name, data in sorted(payloads.items()):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mode = 0o644
                    info.mtime = 0
                    archive.addfile(info, BytesIO(data))

    result = {
        "status": "packaged",
        "scope": "R11-pinned one-local-shard forced post-commit S3 refusal with selector capture",
        "source_file_count": len(expected_sources),
        "validation_file_count": len(VALIDATION_FILES),
        "payload_file_count": len(payloads),
        "r11_source_sha256": expected_sources,
        "diagnostic_sha256": digest(diagnostic),
        "capture_sha256": digest(payloads["validation/tpu_v5e4_s4_histactive_forced_rollback_capture_r14.py"]),
        "injection_wrapper_sha256": digest(payloads["validation/tpu_v5e4_s4_after_commit_rollback_probe.py"]),
        "original_ring_sha256": digest(original),
        "overlay_sha256": digest(ARCHIVE.read_bytes()),
        "overlay_bytes": ARCHIVE.stat().st_size,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "archive_path": str(ARCHIVE.relative_to(ROOT)),
    }
    MANIFEST.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
