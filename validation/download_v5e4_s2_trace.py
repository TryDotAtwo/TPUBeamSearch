"""Download the immutable XProf archive in verified, bounded byte ranges."""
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
run = json.loads((root / '.local/codex-flex-261117-f29b7e01-run.json').read_text())
results = root / 'test_results/v5e4-flex-f29b7e01'
report = json.loads((results / 's2-prefetch-trace.json').read_text())
profile = report['runs']['scatter']['profile']
assert report['status'] == 'passed' and profile['bytes'] > 0
name = 's2-prefetch-profile-s2-prefetch-trace.tar.gz'
destination = results / name
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(root / '.local/gcloud-config')
token = subprocess.run([str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                        'auth', 'print-access-token'], env=env, capture_output=True,
                       text=True, check=True, timeout=60).stdout.strip()
headers = {'Authorization': 'Bearer ' + token, 'Host': 'storage.googleapis.com'}
object_name = run['prefix'] + 'results/' + name
meta_url = f'https://content-tpu.googleapis.com/storage/v1/b/{run["bucket"]}/o/' + quote(object_name, safe='')
metadata = requests.get(meta_url, headers=headers, timeout=(10, 30))
metadata.raise_for_status()
meta = metadata.json()
assert int(meta['size']) == profile['bytes']
generation = meta['generation']
url = f'https://content-tpu.googleapis.com/{run["bucket"]}/' + quote(object_name, safe='/')


def download(bounds):
    first, last = bounds
    for attempt in range(6):
        try:
            response = requests.get(url, headers={**headers, 'Range': f'bytes={first}-{last}'},
                                    params={'generation': generation}, timeout=(12, 60))
            response.raise_for_status()
            assert response.status_code == 206
            assert response.headers.get('x-goog-generation') == generation
            assert response.headers.get('Content-Range') == f'bytes {first}-{last}/{profile["bytes"]}'
            assert len(response.content) == last - first + 1
            return response.content
        except (requests.RequestException, AssertionError):
            if attempt == 5:
                raise
            time.sleep(2)
    raise RuntimeError('range download failed')


def check(path):
    sha, md = sha256(), md5()
    with path.open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            sha.update(chunk)
            md.update(chunk)
    assert path.stat().st_size == profile['bytes']
    assert sha.hexdigest() == profile['sha256']
    assert b64encode(md.digest()).decode('ascii') == meta['md5Hash']
    return sha.hexdigest()


if not destination.exists():
    size = 8 * 1024 * 1024
    ranges = [(start, min(start + size, profile['bytes']) - 1)
              for start in range(0, profile['bytes'], size)]
    temporary = results / (name + f'.part-{os.getpid()}')
    with temporary.open('xb') as output, ThreadPoolExecutor(max_workers=4) as executor:
        for index, chunk in enumerate(executor.map(download, ranges), start=1):
            output.write(chunk)
            print(f'verified chunks received: {index}/{len(ranges)}', flush=True)
    check(temporary)
    temporary.replace(destination)
digest = check(destination)
manifest_path = results / 'direct-download-manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
manifest[name] = {'status': 'downloaded', 'generation': generation,
                  'sha256': digest, 'bytes': profile['bytes'], 'method': 'verified_ranges'}
manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': 'verified', 'bytes': profile['bytes'], 'sha256': digest,
                  'generation': generation}, indent=2), flush=True)
