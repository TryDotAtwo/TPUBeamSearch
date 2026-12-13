"""Resume a generation-pinned profile download in verified bounded ranges."""
import base64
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
dest = root / 'test_results/v5e4-flex-f29b7e01'
report = json.loads((dest / 'score-peer-early-trace.json').read_text())
expected_sha = report['runs']['scatter']['profile']['sha256']
expected_size = report['runs']['scatter']['profile']['bytes']
assert expected_size == 211466576
name = 'score-peer-safe-profile-score-peer-early-trace.tar.gz'
bucket = 'tpubeam-four-464602775770-7d74bf55'
obj = 'flex-f29b7e01/results/' + name
generation = '1794875303791179'
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(root / '.local/gcloud-config')
auth = subprocess.run([str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                       'auth', 'print-access-token'], env=env, capture_output=True,
                      text=True, check=True, timeout=60)
headers = {'Authorization': 'Bearer ' + auth.stdout.strip(), 'Host': 'storage.googleapis.com'}
url = f'https://content-tpu.googleapis.com/download/storage/v1/b/{bucket}/o/' + quote(obj, safe='')
meta_url = f'https://content-tpu.googleapis.com/storage/v1/b/{bucket}/o/' + quote(obj, safe='')
for retry in range(10):
    try:
        response = requests.get(meta_url, headers=headers, timeout=20)
        response.raise_for_status()
        metadata = response.json()
        break
    except requests.RequestException:
        time.sleep(2)
else:
    raise RuntimeError('trace metadata unavailable')
assert metadata['generation'] == generation and int(metadata['size']) == expected_size
parts = root / '.local/early-score-trace-f29b7e01-parts'
parts.mkdir(parents=True, exist_ok=True)
part_size = 4 * 1024 * 1024
count = (expected_size + part_size - 1) // part_size


def download(index):
    start = index * part_size
    end = min(expected_size, start + part_size) - 1
    path = parts / f'{index:04}.part'
    if path.exists() and path.stat().st_size == end - start + 1:
        return index
    for retry in range(12):
        try:
            r = requests.get(url, params={'alt': 'media', 'generation': generation},
                             headers={**headers, 'Range': f'bytes={start}-{end}'}, timeout=(15, 60))
            if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{expected_size}':
                raise ValueError('unexpected range response')
            data = r.content
            if len(data) != end - start + 1:
                raise ValueError('short range response')
            temp = path.with_suffix('.tmp')
            temp.write_bytes(data)
            temp.replace(path)
            return index
        except (requests.RequestException, ValueError):
            time.sleep(min(10, retry + 1))
    raise RuntimeError(f'trace range {index} unavailable')


with ThreadPoolExecutor(max_workers=6) as executor:
    for completed, _ in enumerate(executor.map(download, range(count)), start=1):
        if completed % 8 == 0 or completed == count:
            print('trace ranges verified by length', completed, '/', count, flush=True)
out = dest / name
temp = dest / (name + '.tmp')
hash_sha, hash_md5 = sha256(), md5()
with temp.open('wb') as stream:
    for index in range(count):
        data = (parts / f'{index:04}.part').read_bytes()
        hash_sha.update(data)
        hash_md5.update(data)
        stream.write(data)
assert hash_sha.hexdigest() == expected_sha
assert base64.b64encode(hash_md5.digest()).decode() == metadata['md5Hash']
temp.replace(out)
manifest_path = dest / 'direct-download-manifest.json'
manifest = json.loads(manifest_path.read_text())
manifest[name] = {'status': 'downloaded', 'generation': generation,
                  'sha256': expected_sha, 'bytes': expected_size}
manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print('trace archive verified', expected_sha, flush=True)
