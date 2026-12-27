"""Opt-in JAX cache installation for trusted releases. The archive contains executable code."""
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.request import urlopen
import zipfile


ENTRY = re.compile(r"[A-Za-z0-9_.$-]+-[0-9a-f]{64}-cache")
NAME = "tpubeamsearch-xla-cache.zip"


def runtime_key(result):
    """Reject known incompatibility before download. JAX still checks each program key."""
    from .beam_delivery_evidence import installed_code
    code = installed_code()
    devices = result["devices"]
    if not code or not devices or any(d["platform"] != "tpu" or not d["coords"] for d in devices):
        return None
    # The origin of the slice is irrelevant to its communication layout.
    origin = [min(values) for values in zip(*(d["coords"] for d in devices), strict=True)]
    layout = [(d["kind"], d["core_on_chip"], [a-b for a, b in zip(d["coords"], origin, strict=True)])
              for d in devices]
    flags = {k: v for k, v in os.environ.items()
             if k.startswith("TPUBS_EXPERIMENTAL_") or k in (
                 "XLA_FLAGS", "LIBTPU_INIT_ARGS", "JAX_ENABLE_X64", "JAX_DEFAULT_MATMUL_PRECISION",
                 "JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "JAX_TRACEBACK_IN_LOCATIONS_LIMIT")}
    signature = (code, result["versions"], list(sys.version_info[:2]), layout, flags,
                 result["requested_beam"], result["max_steps"], result["checkpoint"])
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def pack(directory, archive):
    """Only copy regular compiler entries from the clean release build."""
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as out:
        for path in sorted(Path(directory).glob("*-cache")):
            if not ENTRY.fullmatch(path.name) or path.is_symlink() or not path.is_file():
                raise ValueError("Unexpected JAX cache member")
            out.write(path, path.name)
        if not out.filelist:
            raise ValueError("No JAX programs to package")
        count = len(out.filelist)
        size = sum(f.file_size for f in out.filelist)
    with archive.open("rb") as stream:
        return dict(sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                    bytes=archive.stat().st_size, entries=count, seed_bytes=size)


def install(cache, source, expected, target, *, current):
    """Stage a trusted release without replacing existing entries.

    The caller pins a digest independently of the archive. A failure leaves
    ordinary persistent compilation available, including on an unknown TPU.
    """
    if not current or target != current:
        return {"status": "incompatible"}
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        return {"status": "invalid_digest"}
    cache = Path(cache)
    marker = cache / (".seed-" + expected)
    try:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        if marker.is_file():
            names = marker.read_text().splitlines()
            if names and all(ENTRY.fullmatch(name) and (cache / name).is_file() for name in names):
                return {"status": "present", "entries": len(names)}
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            if source.startswith("https://"):
                archive = Path(tmp) / NAME
                with urlopen(source, timeout=60) as response, archive.open("xb") as out:
                    if not response.geturl().startswith("https://"):
                        raise ValueError("Expected HTTPS")
                    shutil.copyfileobj(response, out)
            else:
                archive = Path(source)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    return {"status": "digest_mismatch"}
                stream.seek(0)
                with zipfile.ZipFile(stream) as seed:
                    names = seed.namelist()
                    if (not names or len(names) != len(set(names)) or
                            not all(ENTRY.fullmatch(name) for name in names)):
                        return {"status": "invalid_archive"}
                    for name in names:
                        path = cache / name
                        if path.exists():
                            continue
                        stage = Path(tmp) / name
                        with seed.open(name) as entry, stage.open("xb") as output:
                            shutil.copyfileobj(entry, output)
                        try:
                            os.link(stage, path)
                        except FileExistsError:
                            pass  # Another process installed its own complete entry.
                        stage.unlink()
            marker.write_text("\n".join(names))
            return {"status": "installed", "entries": len(names)}
    except (OSError, ValueError, zipfile.BadZipFile, EOFError, HTTPException) as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}


if __name__ == "__main__":
    print(json.dumps(pack(Path(sys.argv[1]), Path(sys.argv[2]))))
