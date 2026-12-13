"""Fetch and verify the bounded run's current results from the owned prefix."""
from base64 import b64encode
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
RUN = json.loads((ROOT / '.local/codex-arch-261116-b7e6c421-run.json').read_text())
DEST = ROOT / 'test_results/v5e4-architecture-b7e6c421'
DEST.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
env['CLOUDSDK_CORE_HTTP_TIMEOUT'] = '15'
auth = subprocess.run([str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                       'auth', 'print-access-token'], env=env, text=True,
                      capture_output=True, timeout=60)
if auth.returncode:
    raise RuntimeError('Google Cloud credential unavailable')
headers = {'Authorization': 'Bearer ' + auth.stdout.strip()}
api = f"https://www.googleapis.com/storage/v1/b/{RUN['bucket']}/o"
prefix = RUN['prefix'] + 'results/'


def get(url, **kwargs):
    for attempt in range(8):
        try:
            response = requests.get(url, headers=headers, timeout=15, **kwargs)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError('transient status')
            return response
        except requests.RequestException as error:
            print('sync retry', attempt + 1, type(error).__name__, flush=True)
            time.sleep(1)
    raise RuntimeError('result storage unavailable')


response = get(api, params={'prefix': prefix})
response.raise_for_status()
objects = response.json().get('items', [])
receipt = {}
for obj in objects:
    name = obj['name']
    leaf = name.removeprefix(prefix)
    if not leaf or '/' in leaf or '\\' in leaf:
        raise ValueError('unexpected object name')
    target = DEST / leaf
    expected = obj.get('md5Hash')
    if target.exists() and b64encode(md5(target.read_bytes()).digest()).decode() == expected:
        data = target.read_bytes()
    else:
        response = get(api + '/' + quote(name, safe=''),
                       params={'alt': 'media', 'ifGenerationMatch': obj['generation']})
        response.raise_for_status()
        data = response.content
        if b64encode(md5(data).digest()).decode() != expected or len(data) != int(obj['size']):
            raise ValueError('remote output checksum mismatch: ' + leaf)
        temp = target.with_name(target.name + '.tmp')
        temp.write_bytes(data)
        temp.replace(target)
    receipt[leaf] = {'sha256': sha256(data).hexdigest(), 'bytes': len(data),
                     'generation': obj['generation']}
manifest = DEST / 'download-manifest.json'
manifest.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
stage = DEST / 'stage'
print('objects', len(objects), 'stage', stage.read_text().strip() if stage.exists() else 'not-yet-uploaded')
for name in ('search-candidate.exit', 'search-reference.exit', 'bootstrap-exit-code', 'supervisor-exit-code'):
    path = DEST / name
    if path.exists():
        print(name, path.read_text().strip())
