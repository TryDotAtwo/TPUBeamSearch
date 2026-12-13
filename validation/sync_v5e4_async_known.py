"""Fetch this run's known objects directly when JSON object listing is unavailable."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
RUN = json.loads((ROOT / '.local/codex-flex-261116-d3845e29-run.json').read_text())
DEST = ROOT / 'test_results/v5e4-flex-d3845e29'
DEST.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
auth = subprocess.run([str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                       'auth', 'print-access-token'], env=env, capture_output=True, text=True, timeout=60)
if auth.returncode:
    raise RuntimeError('Google Cloud credential unavailable')
headers = {'Authorization': 'Bearer ' + auth.stdout.strip(), 'Host': 'storage.googleapis.com'}
names = ['bootstrap.log', 'base-source-check.log', 'overlay-source-check.log', 'stage',
         'bootstrap-exit-code', 'supervisor-exit-code', 'pipeline-stage',
         'pipeline-source-check.log', 'pipeline-bootstrap.log', 'pipeline-bootstrap.error',
         'pipeline-benchmark-stage', 'pipeline-benchmark-source-check.log',
         'pipeline-benchmark-bootstrap.log', 'pipeline-profile-stage', 'pipeline-profile.tar.gz',
         'pipeline-profile-analysis.json', 'pipeline-profile-small-stage',
         'pipeline-profile-small.tar.gz', 'pipeline-profile-small-analysis.json',
         'independent-stage', 'independent-source-check.log',
         'independent-r1-stage', 'independent-r1-source-check.log',
         'independent-model-stage', 'independent-model-source-check.log',
         'independent-profile-small.tar.gz', 'prefetch-stage', 'prefetch-source-check.log',
         'prefetch-benchmark-stage', 'prefetch-benchmark-source-check.log',
         'prefetch-profile-stage', 'prefetch-profile-source-check.log',
         'histogram-scatter-probe-stage', 'histogram-scatter-probe-source-check.log',
         'histogram-depth-benchmark-stage', 'histogram-depth-benchmark-source-check.log',
         'prefetch-model-profile-serial.tar.gz', 'prefetch-model-profile-prefetch.tar.gz']
for label in ('async-medium', 'async-large', 'trained-async', 'pipeline-transport',
              'pipeline-pressure', 'pipeline-large', 'pipeline-trained', 'pipeline-benchmark',
              'pipeline-profile', 'pipeline-profile-small', 'independent-faults',
              'independent-large', 'independent-benchmark', 'independent-r1-faults',
              'independent-r1-large', 'independent-r1-benchmark', 'independent-trained',
              'independent-profile-small', 'independent-profile-analysis', 'prefetch-trained',
              'prefetch-benchmark', 'prefetch-model-profile', 'prefetch-model-profile-analysis'):
    names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))
names.extend('histogram-scatter-probe' + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))
names.extend('histogram-depth-benchmark' + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))


def fetch(name):
    # Completed profile archives are immutable in these runners. Reuse a
    # previously checksum-verified local copy instead of downloading tens of
    # megabytes during every status poll.
    completed_archives = {
        'pipeline-profile.tar.gz': ('pipeline-profile-stage', 'complete'),
        'pipeline-profile-small.tar.gz': ('pipeline-profile-small-stage', 'complete'),
        'independent-profile-small.tar.gz': ('independent-profile-small.exit', '0'),
        'prefetch-model-profile-serial.tar.gz': ('prefetch-profile-stage', 'complete'),
        'prefetch-model-profile-prefetch.tar.gz': ('prefetch-profile-stage', 'complete'),
    }
    if name in completed_archives:
        old = previous.get(name, {})
        local = DEST / name
        completion_name, completion_value = completed_archives[name]
        stage = DEST / completion_name
        if (old.get('status') == 'downloaded' and local.is_file() and stage.is_file()
                and stage.read_text().strip() == completion_value
                and sha256(local.read_bytes()).hexdigest() == old.get('sha256')):
            return name, {**old, 'last_attempt': 'verified_local_archive'}
    path = RUN['prefix'] + 'results/' + name
    url = f'https://content-tpu.googleapis.com/{RUN["bucket"]}/' + quote(path, safe='/')
    for _ in range(4):
        try:
            # Profile bundles are tens of MB and need a longer read timeout
            # than the small status objects on this connection.
            read_timeout = 60 if name.endswith('.tar.gz') else 8
            response = requests.get(url, headers=headers, timeout=(8, read_timeout))
            if response.status_code == 404:
                return name, {'status': 'not_uploaded'}
            response.raise_for_status()
            data = response.content
            hashes = dict(part.strip().split('=', 1) for part in
                          response.headers.get('x-goog-hash', '').split(',') if '=' in part)
            expected = hashes.get('md5')
            generation = response.headers.get('x-goog-generation')
            if not expected or not generation or b64encode(md5(data).digest()).decode() != expected:
                raise ValueError('response checksum or generation missing: ' + name)
            temp = DEST / (name + '.tmp')
            temp.write_bytes(data)
            temp.replace(DEST / name)
            return name, {'status': 'downloaded', 'generation': generation,
                          'sha256': sha256(data).hexdigest(), 'bytes': len(data)}
        except (requests.RequestException, ValueError):
            time.sleep(1)
    return name, {'status': 'unavailable'}


manifest = DEST / 'direct-download-manifest.json'
try:
    previous = json.loads(manifest.read_text(encoding='utf-8'))
except (FileNotFoundError, ValueError):
    previous = {}
with ThreadPoolExecutor(max_workers=8) as executor:
    receipt = dict(executor.map(fetch, names))
for name, item in receipt.items():
    old = previous.get(name, {})
    local = DEST / name
    if (item['status'] == 'unavailable' and old.get('status') == 'downloaded'
            and local.is_file() and sha256(local.read_bytes()).hexdigest() == old.get('sha256')):
        receipt[name] = {**old, 'last_attempt': 'unavailable'}
manifest.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
stage = DEST / 'stage'
print('stage', stage.read_text().strip() if stage.exists() else 'unknown')
print('downloaded', sum(x['status'] == 'downloaded' for x in receipt.values()),
      'unavailable', [name for name, item in receipt.items() if item['status'] == 'unavailable'])
for name in names:
    if name.endswith('.exit') or name in ('bootstrap-exit-code', 'supervisor-exit-code'):
        path = DEST / name
        if path.exists():
            print(name, path.read_text().strip())
