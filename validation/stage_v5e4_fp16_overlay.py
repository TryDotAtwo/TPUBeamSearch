"""Stage the corrected-source overlay and runner under the existing run prefix."""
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
LABEL = '03b9e6a7'
BUCKET = 'tpubeam-four-464602775770-7d74bf55'
PREFIX = 'fp16-' + LABEL + '/'
receipt = ROOT / f'test_results/v5e4-fp16-overlay-stage-{LABEL}.json'
if receipt.exists():
    raise FileExistsError(receipt)
os.environ['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
gcloud = str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
token = subprocess.check_output([gcloud, 'auth', 'print-access-token'], text=True, timeout=90).strip()
headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/octet-stream'}
files = {'tpubeam-fp16-overlay.tar.gz': ROOT / f'.local/tpubeam-fp16-overlay-{LABEL}.tar.gz',
         'tpu_v5e4_fp16_v2_runner.sh': ROOT / 'validation/tpu_v5e4_fp16_v2_runner.sh'}
output = {}
for leaf, path in files.items():
    name = PREFIX + leaf
    data = path.read_bytes()
    checksum = b64encode(md5(data).digest()).decode('ascii')
    metadata_url = f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/' + quote(name, safe='')

    def retry(method, url, **options):
        for attempt in range(12):
            try:
                response = requests.request(method, url, timeout=60, **options)
                if response.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError('transient HTTP ' + str(response.status_code))
                return response
            except requests.RequestException as error:
                print('retry', leaf, attempt + 1, type(error).__name__, flush=True)
                if attempt == 11:
                    raise
                time.sleep(2)

    response = retry('GET', metadata_url, headers=headers)
    if response.status_code == 404:
        response = retry('POST', f'https://storage.googleapis.com/upload/storage/v1/b/{BUCKET}/o',
            params={'uploadType': 'resumable', 'name': name, 'ifGenerationMatch': '0'},
            headers={**headers, 'X-Upload-Content-Type': 'application/octet-stream',
                     'X-Upload-Content-Length': str(len(data))})
        response.raise_for_status()
        session_url = response.headers['Location']
        offset = 0
        stalled = 0
        chunk_size = 4 * 1024 * 1024
        while offset < len(data):
            previous = offset
            stop = min(offset + chunk_size, len(data))
            try:
                part = requests.put(session_url, data=data[offset:stop], timeout=60,
                    headers={'Content-Length': str(stop - offset),
                             'Content-Range': f'bytes {offset}-{stop - 1}/{len(data)}'})
                if part.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError('transient HTTP ' + str(part.status_code))
            except requests.RequestException as error:
                print('resume', leaf, offset, type(error).__name__, flush=True)
                part = retry('PUT', session_url, data=b'',
                    headers={'Content-Length': '0', 'Content-Range': f'bytes */{len(data)}'})
            if part.status_code == 308:
                uploaded = part.headers.get('Range')
                next_offset = int(uploaded.rsplit('-', 1)[-1]) + 1 if uploaded else 0
                if next_offset < offset or next_offset > len(data):
                    raise ValueError('unexpected resumable upload offset')
                offset = next_offset
            elif part.status_code in (200, 201):
                offset = len(data)
            else:
                part.raise_for_status()
                raise ValueError('unexpected resumable upload response')
            stalled = stalled + 1 if offset == previous else 0
            if stalled >= 12:
                raise RuntimeError('resumable upload made no progress after 12 attempts')
            print('uploaded', leaf, offset, 'of', len(data), flush=True)
        response = retry('GET', metadata_url, headers=headers)
    response.raise_for_status()
    meta = response.json()
    if meta.get('md5Hash') != checksum or int(meta.get('size', '-1')) != len(data):
        raise ValueError('remote checksum or size mismatch: ' + name)
    output[leaf] = {'sha256': sha256(data).hexdigest(), 'md5': checksum,
                    'bytes': len(data), 'generation': meta.get('generation')}
    print('verified upload', name, len(data), flush=True)
with receipt.open('x', encoding='utf-8') as stream:
    json.dump({'bucket': BUCKET, 'prefix': PREFIX, 'files': output}, stream, indent=2)
    stream.write('\n')
