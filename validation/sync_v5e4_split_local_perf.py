"""Download and checksum only the split-local results from the owned VM."""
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


root = Path(__file__).resolve().parents[1]
run = json.loads((root / '.local/codex-flex-261117-c17ea904-run.json').read_text())
dest = root / 'test_results/v5e4-flex-c17ea904'
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(root / '.local/gcloud-config')
auth = subprocess.run([str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                       'auth', 'print-access-token'], env=env, capture_output=True,
                      text=True, check=True, timeout=60)
headers = {'Authorization': 'Bearer ' + auth.stdout.strip(), 'Host': 'storage.googleapis.com'}
names = ['split-local-perf-stage', 'split-local-perf-source-check.log',
         'split-local-perf-launch.log', 'split-local-performance-comparison.json']
for label in ('split-local-benchmark-0', 'split-local-benchmark-1',
              'split-local-search-0', 'split-local-search-1',
              'split-local-perf-compare', 'split-local-trace'):
    names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))


def fetch(name):
    path = run['prefix'] + 'results/' + name
    url = f'https://content-tpu.googleapis.com/{run["bucket"]}/' + quote(path, safe='/')
    for _ in range(4):
        try:
            response = requests.get(url, headers=headers, timeout=(8, 8))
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
            temp = dest / (name + '.sync-tmp')
            temp.write_bytes(data)
            temp.replace(dest / name)
            return name, {'status': 'downloaded', 'generation': generation,
                          'sha256': sha256(data).hexdigest(), 'bytes': len(data)}
        except (requests.RequestException, ValueError):
            time.sleep(1)
    return name, {'status': 'unavailable'}


manifest = dest / 'split-local-perf-download-manifest.json'
try:
    previous = json.loads(manifest.read_text(encoding='utf-8'))
except (FileNotFoundError, ValueError):
    previous = {}
with ThreadPoolExecutor(max_workers=8) as executor:
    receipt = dict(executor.map(fetch, names))
for name, item in receipt.items():
    old = previous.get(name, {})
    local = dest / name
    if (item['status'] == 'unavailable' and old.get('status') == 'downloaded'
            and local.is_file() and sha256(local.read_bytes()).hexdigest() == old.get('sha256')):
        receipt[name] = {**old, 'last_attempt': 'unavailable'}
manifest.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
stage = dest / 'split-local-perf-stage'
print('stage', stage.read_text().strip() if stage.exists() else 'unknown')
print('downloaded', sum(x['status'] == 'downloaded' for x in receipt.values()),
      'unavailable', [name for name, item in receipt.items() if item['status'] == 'unavailable'])
for name in names:
    if name.endswith('.exit') and (dest / name).exists():
        print(name, (dest / name).read_text().strip())
