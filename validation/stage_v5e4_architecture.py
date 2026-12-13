"""Verify the existing base and stage a small immutable TPU comparison overlay."""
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
LABEL = 'b7e6c421'
package = json.loads((ROOT / f'test_results/v5e4-architecture-package-{LABEL}.json').read_text())
prior = json.loads((ROOT / 'test_results/v5e4-fp16-stage-03b9e6a7.json').read_text())
bucket, prefix = package['base_bucket'], f'architecture-{LABEL}/'
receipt = ROOT / f'test_results/v5e4-architecture-stage-{LABEL}.json'
if receipt.exists():
    raise FileExistsError(receipt)
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
env['CLOUDSDK_CORE_HTTP_TIMEOUT'] = '15'
gcloud = str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
auth = subprocess.run([gcloud, 'auth', 'print-access-token'], env=env, text=True,
                      capture_output=True, timeout=60)
if auth.returncode:
    raise RuntimeError('Google Cloud credential unavailable')
headers = {'Authorization': 'Bearer ' + auth.stdout.strip()}
session = requests.Session()


def retry(method, url, **kwargs):
    for attempt in range(30):
        try:
            response = session.request(method, url, timeout=15, **kwargs)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError('transient status')
            return response
        except requests.RequestException as error:
            print('network retry', attempt + 1, type(error).__name__, flush=True)
            time.sleep(2)
    raise RuntimeError('Google Cloud network retries exhausted')


def metadata(name):
    return retry('GET', f'https://www.googleapis.com/storage/v1/b/{bucket}/o/' + quote(name, safe=''),
                 headers=headers)


response = metadata(package['base_object'])
response.raise_for_status()
meta = response.json()
expected = prior['files']['tpubeam-fp16-precise.tar.gz']
if (meta.get('generation') != package['base_generation'] or meta.get('md5Hash') != expected['md5']
        or int(meta.get('size', -1)) != expected['bytes']):
    raise ValueError('base cloud object changed')
files = {'tpubeam-architecture-overlay.tar.gz': ROOT / f'.local/tpubeam-architecture-{LABEL}.tar.gz',
         'tpu_v5e4_architecture_runner.sh': ROOT / 'validation/tpu_v5e4_architecture_runner.sh'}
uploaded = {}
for leaf, path in files.items():
    data = path.read_bytes()
    checksum = b64encode(md5(data).digest()).decode('ascii')
    response = metadata(prefix + leaf)
    if response.status_code == 404:
        response = retry('POST', f'https://www.googleapis.com/upload/storage/v1/b/{bucket}/o',
            params={'uploadType': 'media', 'name': prefix + leaf, 'ifGenerationMatch': '0'},
            headers={**headers, 'Content-Type': 'application/octet-stream'}, data=data)
        # A timed-out successful create makes a later retry return 412.
        if response.status_code not in (200, 201, 412):
            response.raise_for_status()
        response = metadata(prefix + leaf)
    response.raise_for_status()
    result = response.json()
    if result.get('md5Hash') != checksum or int(result.get('size', -1)) != len(data):
        raise ValueError('remote size or checksum mismatch: ' + leaf)
    uploaded[leaf] = {'sha256': sha256(data).hexdigest(), 'md5': checksum,
                      'bytes': len(data), 'generation': result['generation']}
    print('verified', leaf, len(data), flush=True)
assert uploaded['tpubeam-architecture-overlay.tar.gz']['sha256'] == package['archive_sha256']
assert uploaded['tpu_v5e4_architecture_runner.sh']['sha256'] == package['runner_sha256']
document = {'status': 'staged', 'bucket': bucket, 'prefix': prefix, 'files': uploaded,
    'base_object': package['base_object'], 'base_generation': package['base_generation'],
    'base_sha256': package['base_sha256']}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print('staged and verified', prefix, flush=True)
