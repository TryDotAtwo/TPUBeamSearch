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
RUN = json.loads((ROOT / '.local/codex-flex-261116-5e11f1e1-run.json').read_text())
DEST = ROOT / 'test_results/v5e4-flex-5e11f1e1'
DEST.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
auth = subprocess.run([str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                       'auth', 'print-access-token'], env=env, capture_output=True, text=True, timeout=60)
if auth.returncode:
    raise RuntimeError('Google Cloud credential unavailable')
headers = {'Authorization': 'Bearer ' + auth.stdout.strip()}
names = ['bootstrap.log', 'base-source-check.log', 'overlay-source-check.log', 'stage',
         'bootstrap-exit-code', 'supervisor-exit-code']
for label in ('transport-512', 'transport-4096', 'ring-pressure', 'ring-large', 'trained-search'):
    names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))


def fetch(name):
    path = RUN['prefix'] + 'results/' + name
    url = f'https://storage-download.googleapis.com/{RUN["bucket"]}/' + quote(path, safe='/')
    for _ in range(4):
        try:
            response = requests.get(url, headers=headers, timeout=8)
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


with ThreadPoolExecutor(max_workers=8) as executor:
    receipt = dict(executor.map(fetch, names))
(DEST / 'direct-download-manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
stage = DEST / 'stage'
print('stage', stage.read_text().strip() if stage.exists() else 'unknown')
print('downloaded', sum(x['status'] == 'downloaded' for x in receipt.values()),
      'unavailable', [name for name, item in receipt.items() if item['status'] == 'unavailable'])
for name in names:
    if name.endswith('.exit') or name in ('bootstrap-exit-code', 'supervisor-exit-code'):
        path = DEST / name
        if path.exists():
            print(name, path.read_text().strip())
