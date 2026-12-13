"""Fetch and verify the bounded run's current results from the owned prefix."""
from base64 import b64encode
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import quote, unquote

import requests

ROOT = Path(__file__).resolve().parents[1]
RUN = json.loads((ROOT / '.local/codex-live-261116-cb52a91e-run.json').read_text())
DEST = ROOT / 'test_results/v5e4-live-cb52a91e'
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
            host = ('www.googleapis.com', 'storage-download.googleapis.com')[attempt % 2]
            target = url.replace('www.googleapis.com', host, 1)
            options = dict(kwargs)
            if host == 'storage-download.googleapis.com' and options.get('params', {}).get('alt') == 'media':
                name = unquote(url.split('/o/', 1)[1])
                target = f'https://storage-download.googleapis.com/{RUN["bucket"]}/' + quote(name, safe='/')
                options['params'] = {'generation': options['params']['ifGenerationMatch']}
            response = requests.get(target, headers=headers, timeout=10, **options)
            if host == 'storage-download.googleapis.com' and response.status_code == 400:
                raise requests.HTTPError('alternate endpoint rejected request')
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
for name in ('fixed-reference.exit', 'fixed-live.exit', 'cli-reference.exit', 'cli-live.exit', 'bootstrap-exit-code', 'supervisor-exit-code'):
    path = DEST / name
    if path.exists():
        print(name, path.read_text().strip())
