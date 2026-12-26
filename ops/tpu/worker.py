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
    query = urlencode({"uploadType": "media", "ifGenerationMatch": "0",
                       "name": f"actions/{run}/{name}.json"})
    endpoint = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{query}"
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    for delay in (0, 2, 5, 10, 20):
        time.sleep(delay)
        try:
            request = Request(
                "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                headers={"Metadata-Flavor": "Google"})
            with urlopen(request, timeout=8) as r:
                token = json.load(r)["access_token"]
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
            subprocess.run(cmd, check=True, cwd=repo, timeout=seconds,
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
        step("inputs", [*command, "prepare", str(work)], 240)
        receipt["prepare_seconds"] = time.monotonic() - started
        request = json.loads((repo / "ops/tpu/request.json").read_text())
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
