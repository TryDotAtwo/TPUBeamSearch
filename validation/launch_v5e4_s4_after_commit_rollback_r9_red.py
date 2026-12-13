"""Run the rollback regression probe on the already-owned v5e-4 Flex TPU."""
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
TAG = 's4-peer-dma-after-commit-rollback-20261118-r9-red'
NODE = 'tpu-s2ready3-20261117-01'
PROJECT = 'tpubeamsearch'
ZONE = 'us-west4-a'
BUCKET_PREFIX = (
    'gs://tpubeam-four-464602775770-7d74bf55/'
    'flex-s2-ready3-20261117-02/' + TAG
)
RUNNER = ROOT / 'validation/tpu_v5e4_s4_after_commit_rollback_runner_r9_red.sh'
RUNNER_SHA = '7682e5b84dd40851d80944f05effbed6815a127f4bac118c65af6aa31ff3109b'

env = os.environ.copy()
env.update(
    CLOUDSDK_CONFIG=str(ROOT / '.local/gcloud-config'),
    CLOUDSDK_CORE_HTTP_TIMEOUT='20',
    CLOUDSDK_API_ENDPOINT_OVERRIDES_TPU='https://content-tpu.googleapis.com/',
)
gcloud = str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
known_hosts = '.local/s4-after-commit-r9-known-hosts'
known_hosts_path = ROOT / known_hosts
known_hosts_path.touch(exist_ok=True)
marker = ROOT / '.local/s4-after-commit-r9-red-launch.json'
if marker.exists():
    raise FileExistsError('launch marker exists; inspect TPU and GCS status before retrying')

remote = f'''import hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path
root = Path('/opt/tpu-beam-run')
tag = {TAG!r}
gcs = {BUCKET_PREFIX!r}
script = root / 'work/s2-ready-s2-ready3-20261117-02/validation/tpu_v5e4_s4_after_commit_rollback_runner_r9_red.sh'
results = root / 'results' / tag
results.mkdir(parents=True, exist_ok=True)
launch_record = results / 'launch.json'
if launch_record.exists():
    raise FileExistsError('remote launch marker exists')
subprocess.run(['gcloud', 'storage', 'cp', gcs + '/runner.sh', str(script)], check=True, timeout=90)
data = script.read_bytes().replace(b'\\r\\n', b'\\n')
script.write_bytes(data)
digest = hashlib.sha256(data).hexdigest()
assert digest == {RUNNER_SHA!r}, (digest, {RUNNER_SHA!r})
subprocess.run(['bash', '-n', str(script)], check=True, timeout=30)
record = {{'tag': tag, 'node': {NODE!r}, 'runner_sha256': digest,
          'launched_utc': datetime.now(timezone.utc).isoformat(), 'pid': None}}
with launch_record.open('x') as f:
    json.dump(record, f, indent=2)
    f.write('\\n')
launcher_log = results / 'launcher-remote.log'
with launcher_log.open('ab') as log:
    process = subprocess.Popen(['env', 'RUN_TAG=' + tag, 'bash', str(script)],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
record['pid'] = process.pid
launch_record.write_text(json.dumps(record, indent=2) + '\\n')
subprocess.run(['gcloud', 'storage', 'cp', str(launch_record), gcs + '/launch.json'],
               check=True, timeout=90)
print('r9-red runner launched; pid=' + str(process.pid))
'''
encoded = base64.b64encode(remote.encode('utf-8')).decode('ascii')
command = f"sudo python3 -c 'import base64;exec(base64.b64decode(\"{encoded}\"))'"
cmd = [
    gcloud, 'compute', 'tpus', 'tpu-vm', 'ssh', NODE,
    '--project=' + PROJECT, '--zone=' + ZONE, '--quiet',
    '--ssh-key-file=.local/tpu-s2ready3-20261117-01-ssh',
    '--ssh-flag=-o ConnectTimeout=15',
    '--ssh-flag=-o UserKnownHostsFile=' + known_hosts,
    '--strict-host-key-checking=no', '--command=' + command,
]
result = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True,
                        text=True, timeout=180)
record = {
    'status': 'launched' if result.returncode == 0 and 'r9-red runner launched' in result.stdout else 'failed',
    'tag': TAG,
    'node': NODE,
    'returncode': result.returncode,
    'stdout': result.stdout[-2000:],
    'stderr': result.stderr[-2000:],
    'utc': datetime.now(timezone.utc).isoformat(),
}
marker.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
print(json.dumps(record, indent=2))
if record['status'] != 'launched':
    raise SystemExit(result.returncode or 1)
