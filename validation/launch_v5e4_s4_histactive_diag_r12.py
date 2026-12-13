"""Diagnose selector rollback lanes on the existing four-chip v5e TPU."""
import base64
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
TAG = "s4-peer-dma-histactive-diag-20261118-r12"
NODE = "tpu-s2ready3-20261117-01"
PROJECT = "tpubeamsearch"
ZONE = "us-west4-a"
BUCKET_ROOT = "gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02"
GCS = BUCKET_ROOT + "/" + TAG
GCLOUD = LOCAL / "gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd"
KNOWN_HOSTS = LOCAL / (TAG + "-known-hosts")
KNOWN_HOSTS_REL = ".local/" + TAG + "-known-hosts"
MARKER = LOCAL / (TAG + "-launch.json")
RESULTS = ROOT / "test_results/tpu_v5e4_s4_histactive_diag_20261118_r12"
RESULTS.mkdir(parents=True, exist_ok=True)

original = (ROOT / "src/tpu_beam_search/beam_ring_round.py").read_text(encoding="utf-8")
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
            debug = jnp.zeros_like(active)
            debug = debug.at[0, 2].set(rollback_active[0, 0])
            debug = debug.at[0, 3].set(rollback_active[0, 1])
            debug = debug.at[0, 4].set(raw_active[0, 0])
            debug = debug.at[0, 5].set(raw_active[0, 1])
            debug = debug.at[0, 6].set(restore_flag)
            active = active.at[0, 2:7].set(debug[0, 2:7])
"""
if original.count(needle) != 1:
    raise RuntimeError("rollback selector block is absent or non-unique")
diag_source = original.replace(needle, replacement)
diag_path = RESULTS / "beam_ring_round_diag.py"
diag_path.write_text(diag_source, encoding="utf-8", newline="\n")
diag_sha = sha256(diag_source.encode("utf-8")).hexdigest()
original_path = RESULTS / "restore-beam_ring_round.py"
original_bytes = (ROOT / "src/tpu_beam_search/beam_ring_round.py").read_bytes()
original_path.write_bytes(original_bytes)
capture = ROOT / "validation/tpu_v5e4_s4_histactive_diag_capture_r12.py"
runner_template = (ROOT / "validation/tpu_v5e4_s4_histactive_diag_runner_r12.sh").read_text(encoding="utf-8")
runner = runner_template.replace("__DIAG_SHA__", diag_sha)
runner_path = RESULTS / "runner.sh"
runner_path.write_text(runner, encoding="utf-8", newline="\n")

env = os.environ.copy()
env.update(
    CLOUDSDK_CONFIG=str(LOCAL / "gcloud-config"),
    CLOUDSDK_CORE_HTTP_TIMEOUT="20",
    CLOUDSDK_API_ENDPOINT_OVERRIDES_TPU="https://content-tpu.googleapis.com/",
)
if MARKER.exists():
    raise FileExistsError("launch marker exists; inspect exact state before retrying")
KNOWN_HOSTS.touch(exist_ok=True)

listing = subprocess.run([str(GCLOUD), "storage", "ls", GCS + "/**"], env=env,
    cwd=ROOT, capture_output=True, text=True, timeout=60)
if listing.returncode == 0 and listing.stdout.strip():
    raise FileExistsError("GCS result prefix already contains objects")

uploads = {
    "beam_ring_round_diag.py": diag_path,
    "restore-beam_ring_round.py": original_path,
    "capture_probe.py": capture,
    "runner.sh": runner_path,
}
for name, path in uploads.items():
    subprocess.run([str(GCLOUD), "storage", "cp", str(path), GCS + "/" + name],
        env=env, cwd=ROOT, capture_output=True, text=True, timeout=90, check=True)

runner_sha = sha256(runner.encode("utf-8")).hexdigest()
capture_sha = sha256(capture.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
remote = f'''import hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path
root = Path('/opt/tpu-beam-run')
work = root / 'work/s2-ready-s2-ready3-20261117-02'
tag = {TAG!r}
gcs = {GCS!r}
results = root / 'results' / tag
results.mkdir(parents=True, exist_ok=True)
launch = results / 'launch.json'
if launch.exists():
    raise FileExistsError('remote launch marker exists')
script = results / 'runner.sh'
capture = results / 'capture_probe.py'
for name, target in (("runner.sh", script), ("capture_probe.py", capture)):
    subprocess.run(['gcloud', 'storage', 'cp', gcs + '/' + name, str(target)], check=True, timeout=90)
script.write_bytes(script.read_bytes().replace(b'\\r\\n', b'\\n'))
capture.write_bytes(capture.read_bytes().replace(b'\\r\\n', b'\\n'))
assert hashlib.sha256(script.read_bytes()).hexdigest() == {runner_sha!r}
assert hashlib.sha256(capture.read_bytes()).hexdigest() == {capture_sha!r}
subprocess.run(['bash', '-n', str(script)], check=True, timeout=30)
record = {{'tag': tag, 'node': {NODE!r}, 'runner_sha256': {runner_sha!r},
          'capture_sha256': {capture_sha!r}, 'diagnostic_ring_sha256': {diag_sha!r},
          'original_ring_sha256': '320c842acdf073ae110070c2467706a528d86a16b9f676fb065c076aff409a5f',
          'launched_utc': datetime.now(timezone.utc).isoformat(), 'pid': None}}
with launch.open('x') as f:
    json.dump(record, f, indent=2)
    f.write('\\n')
with (results / 'launcher-remote.log').open('ab') as log:
    process = subprocess.Popen(['bash', str(script)], cwd=work,
        stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
record['pid'] = process.pid
launch.write_text(json.dumps(record, indent=2) + '\\n')
subprocess.run(['gcloud', 'storage', 'cp', str(launch), gcs + '/launch.json'], check=True, timeout=90)
print('r12 selector diagnostic launched; pid=' + str(process.pid))
'''
encoded = base64.b64encode(remote.encode("utf-8")).decode("ascii")
command = f"sudo python3 -c 'import base64;exec(base64.b64decode(\"{encoded}\"))'"
result = subprocess.run(
    [str(GCLOUD), "compute", "tpus", "tpu-vm", "ssh", NODE,
     "--project=" + PROJECT, "--zone=" + ZONE, "--quiet",
     "--ssh-key-file=.local/tpu-s2ready3-20261117-01-ssh",
     "--ssh-flag=-o ConnectTimeout=15",
     "--ssh-flag=" + "-o UserKnownHostsFile=" + KNOWN_HOSTS_REL,
     "--strict-host-key-checking=no", "--command=" + command],
    env=env, cwd=ROOT, capture_output=True, text=True, timeout=180,
)
record = {"status": "launched" if result.returncode == 0 and "r12 selector diagnostic launched" in result.stdout else "failed",
          "tag": TAG, "node": NODE, "runner_sha256": runner_sha,
          "capture_sha256": capture_sha, "diagnostic_ring_sha256": diag_sha,
          "returncode": result.returncode, "stdout": result.stdout[-2000:],
          "stderr": result.stderr[-2000:], "utc": datetime.now(timezone.utc).isoformat()}
with MARKER.open("x", encoding="utf-8") as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")
print(json.dumps(record, indent=2), flush=True)
if record["status"] != "launched":
    raise SystemExit(result.returncode or 1)
