"""Stage the frozen probe without changing the running suite's source tree."""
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
run = json.loads((root / '.local/codex-flex-261116-74ac03d1-run.json').read_text())
package = json.loads((root / 'test_results/v5e4-overlap-engine-trace-package-74ac03d1.json').read_text())
path = root / '.local/tpubeam-overlap-engine-trace-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-overlap-engine-trace-stage-74ac03d1.json'
if receipt.exists():
    raise FileExistsError(receipt)
data = path.read_bytes()
assert sha256(data).hexdigest() == package['archive_sha256']
assert run['node'] == package['node']
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(root / '.local/gcloud-config')
token = subprocess.run([str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                        'auth', 'print-access-token'], env=env, capture_output=True,
                       text=True, check=True, timeout=60).stdout.strip()
headers = {'Authorization': 'Bearer ' + token, 'Host': 'storage.googleapis.com'}
bucket, name = run['bucket'], run['prefix'] + 'tpubeam-overlap-engine-trace-input.tar.gz'
metadata_url = f'https://content-tpu.googleapis.com/storage/v1/b/{bucket}/o/' + quote(name, safe='')


def request(method, url, **kwargs):
    for attempt in range(10):
        try:
            response = requests.request(method, url, timeout=20, **kwargs)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError('transient status')
            return response
        except requests.RequestException as error:
            print('stage retry', attempt + 1, type(error).__name__, flush=True)
            time.sleep(2)
    raise RuntimeError('storage unavailable')


response = request('GET', metadata_url, headers=headers)
if response.status_code == 404:
    response = request('POST', f'https://content-tpu.googleapis.com/upload/storage/v1/b/{bucket}/o',
        params={'uploadType': 'media', 'name': name, 'ifGenerationMatch': '0'},
        headers={**headers, 'Content-Type': 'application/octet-stream'}, data=data)
    if response.status_code not in (200, 201, 412):
        response.raise_for_status()
    response = request('GET', metadata_url, headers=headers)
response.raise_for_status()
meta = response.json()
assert meta['md5Hash'] == b64encode(md5(data).digest()).decode('ascii')
assert int(meta['size']) == len(data)
document = {'status': 'staged', 'bucket': bucket, 'object': name,
            'generation': meta['generation'], 'sha256': package['archive_sha256'],
            'bytes': len(data), 'md5': meta['md5Hash']}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
