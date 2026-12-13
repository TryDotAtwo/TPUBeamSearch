"""Fetch one completed profile with GCS and source-report checksum checks."""
from base64 import b64encode
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

import requests


root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-c17ea904'
run = json.loads((root / '.local/codex-flex-261117-c17ea904-run.json').read_text())
report = json.loads((results / 'split-local-trace.json').read_text())
assert report['status'] == 'passed' and report['split_local_overlap']
expected = report['runs']['scatter']['profile']
name = 's2-prefetch-profile-split-local-trace.tar.gz'
target = results / name
if target.exists():
    assert target.stat().st_size == expected['bytes']
    assert sha256(target.read_bytes()).hexdigest() == expected['sha256']
    print('existing profile verified', target.stat().st_size)
    raise SystemExit(0)
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(root / '.local/gcloud-config')
auth = subprocess.run([str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
    'auth', 'print-access-token'], env=env, text=True, capture_output=True, check=True, timeout=60)
headers = {'Authorization': 'Bearer ' + auth.stdout.strip(), 'Host': 'storage.googleapis.com'}
path = run['prefix'] + 'results/' + name
url = f'https://content-tpu.googleapis.com/{run["bucket"]}/' + quote(path, safe='/')
temporary = target.with_name(target.name + '.download-tmp')
size = temporary.stat().st_size if temporary.exists() else 0
assert size <= expected['bytes']
generation, expected_md5 = None, None
with temporary.open('ab') as stream:
    while size < expected['bytes']:
        end = min(size + 4 * 1024 * 1024, expected['bytes']) - 1
        for attempt in range(12):
            try:
                response = requests.get(url, headers={**headers, 'Range': f'bytes={size}-{end}'},
                                        timeout=(12, 35))
                response.raise_for_status()
                assert response.status_code == 206, 'storage ignored the bounded range request'
                assert response.headers.get('Content-Range') == f'bytes {size}-{end}/{expected["bytes"]}'
                current_generation = response.headers.get('x-goog-generation')
                assert current_generation and (generation is None or current_generation == generation)
                data = response.content
                assert len(data) == end - size + 1
                generation = current_generation
                hashes = dict(part.strip().split('=', 1) for part in
                    response.headers.get('x-goog-hash', '').split(',') if '=' in part)
                expected_md5 = hashes.get('md5', expected_md5)
                stream.write(data)
                stream.flush()
                size += len(data)
                if size % (32 * 1024 * 1024) == 0 or size == expected['bytes']:
                    print('downloaded bytes', size, flush=True)
                break
            except (requests.RequestException, AssertionError) as error:
                print('range retry', size, attempt + 1, type(error).__name__, flush=True)
                time.sleep(2)
        else:
            raise RuntimeError('could not download the next profile range')
digest, checksum = sha256(), md5()
with temporary.open('rb') as stream:
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
        checksum.update(chunk)
if expected_md5:
    assert b64encode(checksum.digest()).decode() == expected_md5
assert size == expected['bytes'] and digest.hexdigest() == expected['sha256']
temporary.replace(target)
receipt = {'status': 'downloaded', 'generation': generation, 'bytes': size,
           'sha256': digest.hexdigest(), 'md5': expected_md5}
(results / 'split-local-trace-download.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
