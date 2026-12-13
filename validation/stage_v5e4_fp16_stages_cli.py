"""Stage immutable new inputs and recheck the existing base bundle in GCS."""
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
LABEL = '61af9d2c'
package = json.loads((ROOT / f'test_results/v5e4-stages-package-{LABEL}.json').read_text())
prior = json.loads((ROOT / 'test_results/v5e4-fp16-stage-03b9e6a7.json').read_text())
bucket, prefix = package['base_bucket'], f'stages-{LABEL}/'
receipt = ROOT / f'test_results/v5e4-stages-stage-{LABEL}.json'
if receipt.exists():
    raise FileExistsError(receipt)
os.environ['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
gcloud = str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
token = subprocess.check_output([gcloud, 'auth', 'print-access-token'], text=True, timeout=90).strip()
headers = {'Authorization': 'Bearer ' + token}
session = requests.Session()


def retry(method, url, **options):
    for attempt in range(120):
        try:
            response = session.request(method, url, timeout=60, **options)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError('transient HTTP ' + str(response.status_code))
            return response
        except requests.RequestException as error:
            print('network retry', attempt + 1, type(error).__name__, flush=True)
            if attempt == 119:
                raise RuntimeError('network retries exhausted') from None
            time.sleep(2)


def metadata(name):
    url = f'https://storage.googleapis.com/storage/v1/b/{bucket}/o/' + quote(name, safe='')
    return retry('GET', url, headers=headers)


base_meta = metadata(package['base_object'])
base_meta.raise_for_status()
base_meta = base_meta.json()
expected = prior['files']['tpubeam-fp16-precise.tar.gz']
if (base_meta.get('generation') != package['base_generation']
        or base_meta.get('md5Hash') != expected['md5']
        or int(base_meta.get('size', -1)) != expected['bytes']):
    raise ValueError('base cloud object changed')
files = {'tpubeam-stage-overlay.tar.gz': ROOT / f'.local/tpubeam-stages-{LABEL}.tar.gz',
         'tpu_v5e4_fp16_stages_cli_runner.sh': ROOT / 'validation/tpu_v5e4_fp16_stages_cli_runner.sh'}
uploaded = {}
for leaf, path in files.items():
    data = path.read_bytes()
    checksum = b64encode(md5(data).digest()).decode('ascii')
    response = metadata(prefix + leaf)
    if response.status_code == 404:
        response = retry('POST', f'https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o',
            params={'uploadType': 'resumable', 'name': prefix + leaf, 'ifGenerationMatch': '0'},
            headers={**headers, 'Content-Type': 'application/octet-stream',
                     'X-Upload-Content-Type': 'application/octet-stream',
                     'X-Upload-Content-Length': str(len(data))})
        response.raise_for_status()
        session_url = response.headers['Location']
        offset, stalled = 0, 0
        while offset < len(data):
            previous = offset
            stop = min(offset + 512 * 1024, len(data))
            try:
                part = session.put(session_url, data=data[offset:stop], timeout=60,
                    headers={'Content-Length': str(stop - offset),
                             'Content-Range': f'bytes {offset}-{stop - 1}/{len(data)}'})
                if part.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError('transient HTTP ' + str(part.status_code))
            except requests.RequestException as error:
                print('resume', leaf, offset, type(error).__name__, flush=True)
                part = retry('PUT', session_url, data=b'',
                    headers={'Content-Length': '0', 'Content-Range': f'bytes */{len(data)}'})
            if part.status_code == 308:
                uploaded_range = part.headers.get('Range')
                next_offset = int(uploaded_range.rsplit('-', 1)[-1]) + 1 if uploaded_range else 0
                if next_offset < offset or next_offset > len(data):
                    raise ValueError('invalid resumable upload offset')
                offset = next_offset
            elif part.status_code in (200, 201):
                offset = len(data)
            else:
                part.raise_for_status()
                raise ValueError('unexpected upload response')
            stalled = stalled + 1 if offset == previous else 0
            if stalled >= 12:
                raise RuntimeError('upload stalled')
            print('uploaded', leaf, offset, 'of', len(data), flush=True)
        response = metadata(prefix + leaf)
    response.raise_for_status()
    result = response.json()
    if result.get('md5Hash') != checksum or int(result.get('size', -1)) != len(data):
        raise ValueError('remote size or checksum mismatch: ' + leaf)
    uploaded[leaf] = {'sha256': sha256(data).hexdigest(), 'md5': checksum,
                      'bytes': len(data), 'generation': result['generation']}
    print('verified', leaf, len(data), flush=True)
assert uploaded['tpubeam-stage-overlay.tar.gz']['sha256'] == package['archive_sha256']
assert uploaded['tpu_v5e4_fp16_stages_cli_runner.sh']['sha256'] == package['runner_sha256']
document = {'status': 'staged', 'bucket': bucket, 'prefix': prefix, 'files': uploaded,
            'base_object': package['base_object'], 'base_generation': package['base_generation'],
            'base_sha256': package['base_sha256']}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print('staged and verified', prefix, flush=True)
