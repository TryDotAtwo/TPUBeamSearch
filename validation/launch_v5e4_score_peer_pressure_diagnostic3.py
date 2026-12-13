"""Launch source-pinned comparison of the failed pressure fixture."""
import base64
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import zlib

import requests

root = Path(__file__).resolve().parents[1]
run = json.loads((root / '.local/codex-flex-261116-74ac03d1-run.json').read_text())
results = root / 'test_results/v5e4-flex-74ac03d1'
assert (results / 'score-peer-safe-stage').read_text().strip() == 'score-peer-safe-pressure'
assert (results / 'score-peer-safe-pressure.exit').read_text().strip() not in ('', '0')
deadline = datetime.fromisoformat(run['localDeadlineUtc'].replace('Z', '+00:00'))
assert datetime.now(timezone.utc) + timedelta(minutes=1) < deadline
marker = root / '.local/codex-flex-261116-74ac03d1-score-peer-diagnostic3-launch.json'
if marker.exists():
    raise FileExistsError('already attempted; inspect remote results before any retry')
files = ('validation/tpu_v5e4_score_peer_pressure_diagnostic3.py',
         'validation/tpu_v5e4_score_peer_pressure_diagnostic3_runner.sh')
payload = {name: base64.b64encode((root / name).read_bytes()).decode('ascii') for name in files}
digests = {name: sha256((root / name).read_bytes()).hexdigest() for name in files}
env = os.environ.copy()
env.update(CLOUDSDK_CONFIG=str(root / '.local/gcloud-config'), CLOUDSDK_CORE_HTTP_TIMEOUT='20',
           CLOUDSDK_API_ENDPOINT_OVERRIDES_TPU='https://content-tpu.googleapis.com/')
gcloud = str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
token = subprocess.run([gcloud, 'auth', 'print-access-token'], env=env, capture_output=True,
                       text=True, check=True, timeout=60).stdout.strip()
url = f"https://content-tpu.googleapis.com/v2/projects/{run['project']}/locations/{run['zone']}/nodes/{run['node']}"
response = requests.get(url, headers={'Authorization': 'Bearer ' + token}, timeout=20)
response.raise_for_status()
node = response.json()
assert node['state'] == 'READY' and node.get('labels', {}).get('codexjob') == run['label']
remote = f'''import base64, hashlib, subprocess\nfrom pathlib import Path\nroot = Path('/opt/tpu-beam-run')\nresults = root / 'results'\nwork = root / 'score-peer-safe-work'\nassert (results / 'score-peer-safe-pressure.exit').read_text().strip() not in ('', '0')\nfiles = {payload!r}\ndigests = {digests!r}\nfor name, content in files.items():\n    data = base64.b64decode(content)\n    assert hashlib.sha256(data).hexdigest() == digests[name]\n    with (work / name).open('xb') as f: f.write(data)\nwith (results / 'score-peer-diagnostic3-launch.log').open('ab') as log:\n    subprocess.Popen(['bash', str(work / {files[1]!r})], cwd=work, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)\nprint('diagnostic launched')\n'''
encoded = base64.b64encode(zlib.compress(remote.encode(), 9)).decode('ascii')
command = f"sudo python3 -c 'import base64,zlib;exec(zlib.decompress(base64.b64decode(\"{encoded}\")))'"
record = {'status': 'attempted', 'node': run['node'], 'files_sha256': digests,
          'utc': datetime.now(timezone.utc).isoformat()}
with marker.open('x', encoding='utf-8') as stream:
    json.dump(record, stream, indent=2)
    stream.write('\n')
cmd = [gcloud, 'compute', 'tpus', 'tpu-vm', 'ssh', run['node'], '--project=' + run['project'],
       '--zone=' + run['zone'], '--quiet', '--ssh-key-file=.local/architecture_b7e6c421_ssh',
       '--ssh-flag=-o ConnectTimeout=15', '--ssh-flag=-o UserKnownHostsFile=.local/tpu-async-known-hosts',
       '--strict-host-key-checking=no', '--command=' + command]
try:
    result = subprocess.run(cmd, env=env, cwd=root, capture_output=True, text=True, timeout=120)
    record.update(returncode=result.returncode, stdout=result.stdout[-1000:], stderr=result.stderr[-1000:])
    record['status'] = 'launched' if result.returncode == 0 and 'diagnostic launched' in result.stdout else 'uncertain'
except subprocess.TimeoutExpired:
    record['status'] = 'uncertain'
marker.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
print(json.dumps(record, indent=2))
