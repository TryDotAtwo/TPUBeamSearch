"""Download and checksum the immutable completed-run verification inputs."""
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
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
auth = subprocess.run([str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
    'auth', 'print-access-token'], env=env, capture_output=True, text=True, timeout=60, check=True)
headers = {'Authorization': 'Bearer ' + auth.stdout.strip()}
names = ('base-source-check.log', 'overlay-source-check.log', 'stage', 'bootstrap-exit-code',
         'supervisor-exit-code', 'transport-512.exit', 'transport-4096.exit',
         'ring-pressure.exit', 'ring-large.exit', 'trained-search.exit',
         'transport-512.json', 'transport-4096.json', 'ring-pressure.json', 'ring-large.json',
         'trained-search.json', 'trained-search-wall-seconds', 'depth-stop.log', 'depth-stop.exit',
         'depth-stop-source.sha256', 'solved-1024.json', 'solved-1024.exit',
         'solved-overflow.json', 'solved-overflow.exit', 'defaults-source.sha256',
         'solved-api-default.json', 'solved-api-default.exit',
         'trained-default.json', 'trained-default.exit', 'trained-default-wall-seconds',
         'defaults-beam-search-api.py', 'defaults-cli.py',
         'first-overflow.json', 'first-overflow.exit', 'fixed-benchmark.json', 'fixed-benchmark.exit')


def fetch(name):
    path = RUN['prefix'] + 'results/' + name
    url = f'https://storage-download.googleapis.com/{RUN["bucket"]}/' + quote(path, safe='/')
    for _ in range(20):
        try:
            response = requests.get(url, headers=headers, timeout=8)
            response.raise_for_status()
            data = response.content
            hashes = dict(part.strip().split('=', 1) for part in
                          response.headers.get('x-goog-hash', '').split(',') if '=' in part)
            generation = response.headers.get('x-goog-generation')
            if not generation or b64encode(md5(data).digest()).decode() != hashes.get('md5'):
                raise ValueError('checksum or generation missing: ' + name)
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
failed = [name for name, item in receipt.items() if item['status'] != 'downloaded']
print('downloaded', len(receipt) - len(failed), 'unavailable', failed, flush=True)
if failed:
    raise SystemExit(1)
