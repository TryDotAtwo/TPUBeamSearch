"""Retry specific immutable, completed-run GCS objects and record checksums."""
from base64 import b64encode
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import quote

import requests

root = Path(__file__).resolve().parents[1]
run = json.loads((root / '.local/codex-flex-261116-74ac03d1-run.json').read_text())
dest = root / 'test_results/v5e4-flex-74ac03d1'
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(root / '.local/gcloud-config')
token = subprocess.run([str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
    'auth', 'print-access-token'], env=env, capture_output=True, text=True, check=True, timeout=60).stdout.strip()
headers = {'Authorization': 'Bearer ' + token, 'Host': 'storage.googleapis.com'}
manifest_path = dest / 'direct-download-manifest.json'
manifest = json.loads(manifest_path.read_text())
for name in sys.argv[1:]:
    assert Path(name).name == name
    path = run['prefix'] + 'results/' + name
    url = f'https://content-tpu.googleapis.com/{run["bucket"]}/' + quote(path, safe='/')
    for attempt in range(30):
        try:
            response = requests.get(url, headers=headers, timeout=(8, 12))
            response.raise_for_status()
            data = response.content
            hashes = dict(part.strip().split('=', 1) for part in
                          response.headers.get('x-goog-hash', '').split(',') if '=' in part)
            generation = response.headers.get('x-goog-generation')
            assert generation and hashes.get('md5') == b64encode(md5(data).digest()).decode()
            temp = dest / (name + '.tmp')
            temp.write_bytes(data)
            temp.replace(dest / name)
            manifest[name] = {'status': 'downloaded', 'generation': generation,
                              'sha256': sha256(data).hexdigest(), 'bytes': len(data)}
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            print(name, 'downloaded', generation, flush=True)
            break
        except (requests.RequestException, AssertionError):
            time.sleep(1)
    else:
        raise RuntimeError('could not fetch ' + name)
