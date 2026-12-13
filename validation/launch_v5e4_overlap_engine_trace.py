"""Start the frozen probe once, on the same owned TPU after the main suite."""
import base64
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import time

import requests

root = Path(__file__).resolve().parents[1]
run = json.loads((root / '.local/codex-flex-261116-74ac03d1-run.json').read_text())
stage = json.loads((root / 'test_results/v5e4-overlap-engine-trace-stage-74ac03d1.json').read_text())
package = json.loads((root / 'test_results/v5e4-overlap-engine-trace-package-74ac03d1.json').read_text())
results = root / 'test_results/v5e4-flex-74ac03d1'
assert (results / 'stage').read_text().strip() == 'complete'
assert (results / 'solved-readback-stage').read_text().strip() == 'complete'
assert (results / 'solved-readback.exit').read_text().strip() == '0'
assert (results / 'histogram-reuse-stage').read_text().strip() == 'complete'
assert (results / 'histogram-reuse-compare.exit').read_text().strip() == '0'
assert (results / 'integrated-overlap-stage').read_text().strip() == 'complete'
assert (results / 'integrated-overlap-compare.exit').read_text().strip() == '0'
for name in ('hist-pressure-large.exit', 'histogram-depth-benchmark.exit',
             'hist-trained.exit', 'hist-trained-verify.exit'):
    assert (results / name).read_text().strip() == '0', name
deadline = datetime.fromisoformat(run['localDeadlineUtc'].replace('Z', '+00:00'))
assert datetime.now(timezone.utc) + timedelta(minutes=30) < deadline
assert stage['sha256'] == package['archive_sha256'] and run['node'] == package['node']
marker = root / '.local/codex-flex-261116-74ac03d1-overlap-engine-trace-launch.json'
if marker.exists():
    raise FileExistsError('already attempted; inspect remote results before any retry')
env = os.environ.copy()
env.update(CLOUDSDK_CONFIG=str(root / '.local/gcloud-config'), CLOUDSDK_CORE_HTTP_TIMEOUT='20',
           CLOUDSDK_API_ENDPOINT_OVERRIDES_TPU='https://content-tpu.googleapis.com/')
gcloud = str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
token = subprocess.run([gcloud, 'auth', 'print-access-token'], env=env, capture_output=True,
                       text=True, check=True, timeout=60).stdout.strip()
headers = {'Authorization': 'Bearer ' + token}
url = f"https://content-tpu.googleapis.com/v2/projects/{run['project']}/locations/{run['zone']}/nodes/{run['node']}"
for attempt in range(10):
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        node = response.json()
        break
    except requests.RequestException:
        time.sleep(2)
else:
    raise RuntimeError('could not verify owned TPU node')
assert node['state'] == 'READY' and node.get('labels', {}).get('codexjob') == run['label']
runner_hash = package['files']['validation/tpu_v5e4_overlap_engine_trace_runner.sh']
remote = f'''import hashlib, json, subprocess, tarfile, urllib.request\nfrom pathlib import Path\nfrom urllib.parse import quote\nroot = Path('/opt/tpu-beam-run')\nresults = root / 'results'\nassert (results / 'stage').read_text().strip() == 'complete'\nmetadata = 'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token'\nrequest = urllib.request.Request(metadata, headers={{'Metadata-Flavor': 'Google'}})\nwith urllib.request.urlopen(request, timeout=15) as response:\n    token = json.load(response)['access_token']\nurl = 'https://storage.googleapis.com/download/storage/v1/b/{stage['bucket']}/o/' + quote({stage['object']!r}, safe='') + '?alt=media&generation={stage['generation']}'\nwith urllib.request.urlopen(urllib.request.Request(url, headers={{'Authorization': 'Bearer ' + token}}), timeout=60) as response:\n    data = response.read()\nassert hashlib.sha256(data).hexdigest() == {stage['sha256']!r}\narchive = root / 'overlap-engine-trace-input.tar.gz'\nwith archive.open('xb') as f: f.write(data)\nwith tarfile.open(archive, 'r:gz') as tar:\n    runner = tar.extractfile('validation/tpu_v5e4_overlap_engine_trace_runner.sh').read()\nassert hashlib.sha256(runner).hexdigest() == {runner_hash!r}\nscript = root / 'overlap-engine-trace-remote-runner.sh'\nwith script.open('xb') as f: f.write(runner)\nwith (results / 'overlap-engine-trace-launch.log').open('ab') as log:\n    subprocess.Popen(['bash', str(script)], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)\nprint('overlap engine trace launched')\n'''
encoded = base64.b64encode(remote.encode()).decode('ascii')
command = f"sudo python3 -c 'import base64;exec(base64.b64decode(\"{encoded}\"))'"
record = {'status': 'attempted', 'node': run['node'], 'source_sha256': package['archive_sha256'],
          'utc': datetime.now(timezone.utc).isoformat()}
with marker.open('x', encoding='utf-8') as stream:
    json.dump(record, stream, indent=2)
    stream.write('\n')
cmd = [gcloud, 'compute', 'tpus', 'tpu-vm', 'ssh', run['node'], '--project=' + run['project'],
       '--zone=' + run['zone'], '--quiet', '--ssh-key-file=.local/architecture_b7e6c421_ssh',
       '--ssh-flag=-o ConnectTimeout=15', '--ssh-flag=-o UserKnownHostsFile=.local/tpu-async-known-hosts',
       '--strict-host-key-checking=no', '--command=' + command]
try:
    result = subprocess.run(cmd, env=env, cwd=root, capture_output=True, text=True, timeout=180)
    record.update(returncode=result.returncode, stdout=result.stdout[-1000:], stderr=result.stderr[-1000:])
    record['status'] = 'launched' if result.returncode == 0 and 'overlap engine trace launched' in result.stdout else 'uncertain'
except subprocess.TimeoutExpired:
    record['status'] = 'uncertain'
marker.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
print(json.dumps(record, indent=2))
