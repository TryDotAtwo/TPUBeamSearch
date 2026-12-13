"""Launch the strict four-chip rollback comparison on the existing TPU only."""
import base64
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
TAG = "s4-peer-dma-rollback-pressure-20261118-r11"
NODE = "tpu-s2ready3-20261117-01"
PROJECT = "tpubeamsearch"
ZONE = "us-west4-a"
BUCKET_ROOT = "gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02"
GCS = BUCKET_ROOT + "/" + TAG
RUNNER = ROOT / "validation/tpu_v5e4_s4_rollback_pressure_runner_r11.sh"
COMPARATOR = ROOT / "validation/compare_v5e4_s4_rollback_pressure_r11.py"
RUNNER_SHA = sha256(RUNNER.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
COMPARATOR_SHA = sha256(COMPARATOR.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
GCLOUD = LOCAL / "gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd"
MARKER = LOCAL / (TAG + "-launch.json")
KNOWN_HOSTS = LOCAL / (TAG + "-known-hosts")
KNOWN_HOSTS_REL = ".local/" + TAG + "-known-hosts"

env = os.environ.copy()
env.update(
    CLOUDSDK_CONFIG=str(LOCAL / "gcloud-config"),
    CLOUDSDK_CORE_HTTP_TIMEOUT="20",
    CLOUDSDK_API_ENDPOINT_OVERRIDES_TPU="https://content-tpu.googleapis.com/",
)

if MARKER.exists():
    raise FileExistsError("launch marker exists; inspect the exact run before retrying")
KNOWN_HOSTS.touch(exist_ok=True)

listing = subprocess.run(
    [str(GCLOUD), "storage", "ls", GCS + "/**"], env=env, cwd=ROOT,
    capture_output=True, text=True, timeout=60,
)
if listing.returncode == 0 and listing.stdout.strip():
    raise FileExistsError("GCS result prefix already contains objects")

for path in (RUNNER, COMPARATOR):
    subprocess.run([str(GCLOUD), "storage", "cp", str(path), GCS + "/" + path.name],
                   env=env, cwd=ROOT, capture_output=True, text=True, timeout=90,
                   check=True)

remote = f'''import hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path
root = Path('/opt/tpu-beam-run')
work = root / 'work/s2-ready-s2-ready3-20261117-02'
tag = {TAG!r}
gcs = {GCS!r}
results = root / 'results' / tag
results.mkdir(parents=True, exist_ok=True)
launch_record = results / 'launch.json'
if launch_record.exists():
    raise FileExistsError('remote launch marker exists')
script = results / 'runner.sh'
compare = results / 'compare_r11.py'
subprocess.run(['gcloud', 'storage', 'cp', gcs + '/{RUNNER.name}', str(script)], check=True, timeout=90)
subprocess.run(['gcloud', 'storage', 'cp', gcs + '/{COMPARATOR.name}', str(compare)], check=True, timeout=90)
assert hashlib.sha256(script.read_bytes().replace(b'\\r\\n', b'\\n')).hexdigest() == {RUNNER_SHA!r}
script.write_bytes(script.read_bytes().replace(b'\\r\\n', b'\\n'))
assert hashlib.sha256(compare.read_bytes().replace(b'\\r\\n', b'\\n')).hexdigest() == {COMPARATOR_SHA!r}
compare.write_bytes(compare.read_bytes().replace(b'\\r\\n', b'\\n'))
subprocess.run(['bash', '-n', str(script)], check=True, timeout=30)
record = {{'tag': tag, 'node': {NODE!r}, 'runner_sha256': {RUNNER_SHA!r},
          'comparator_sha256': {COMPARATOR_SHA!r},
          'launched_utc': datetime.now(timezone.utc).isoformat(), 'pid': None}}
with launch_record.open('x') as f:
    json.dump(record, f, indent=2)
    f.write('\\n')
log = results / 'launcher-remote.log'
with log.open('ab') as stream:
    process = subprocess.Popen(['env', 'RUN_TAG=' + tag, 'bash', str(script)],
        cwd=work, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, start_new_session=True)
record['pid'] = process.pid
launch_record.write_text(json.dumps(record, indent=2) + '\\n')
subprocess.run(['gcloud', 'storage', 'cp', str(launch_record), gcs + '/launch.json'], check=True, timeout=90)
print('r11 strict rollback comparison launched; pid=' + str(process.pid))
'''
encoded = base64.b64encode(remote.encode("utf-8")).decode("ascii")
command = f"sudo python3 -c 'import base64;exec(base64.b64decode(\"{encoded}\"))'"
result = subprocess.run(
    [str(GCLOUD), "compute", "tpus", "tpu-vm", "ssh", NODE,
     "--project=" + PROJECT, "--zone=" + ZONE, "--quiet",
     "--ssh-key-file=.local/tpu-s2ready3-20261117-01-ssh",
     "--ssh-flag=-o ConnectTimeout=15",
     "--ssh-flag=-o UserKnownHostsFile=" + KNOWN_HOSTS_REL,
     "--strict-host-key-checking=no", "--command=" + command],
    env=env, cwd=ROOT, capture_output=True, text=True, timeout=180,
)
record = {
    "status": "launched" if result.returncode == 0 and "r11 strict rollback comparison launched" in result.stdout else "failed",
    "tag": TAG,
    "node": NODE,
    "runner_sha256": RUNNER_SHA,
    "comparator_sha256": COMPARATOR_SHA,
    "returncode": result.returncode,
    "stdout": result.stdout[-2000:],
    "stderr": result.stderr[-2000:],
    "utc": datetime.now(timezone.utc).isoformat(),
}
with MARKER.open("x", encoding="utf-8") as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")
print(json.dumps(record, indent=2), flush=True)
if record["status"] != "launched":
    raise SystemExit(result.returncode or 1)
