"""Upload an immutable source-bound four-depth TPU fixture to its bucket."""
from base64 import b64encode
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import subprocess
import time

import requests


ROOT = Path(__file__).resolve().parents[1]
BUCKET = 'tpubeam-four-464602775770-7d74bf55'
RECEIPT = ROOT / 'test_results/v5e4-four-depths-stage-7d74bf55.json'
if RECEIPT.exists():
    raise FileExistsError(RECEIPT)
os.environ['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
gcloud = str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
token = subprocess.check_output([gcloud, 'auth', 'print-access-token'], text=True, timeout=90).strip()
headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/octet-stream'}
files = {'tpubeam-four-depths.tar.gz': ROOT / '.local/tpubeam-four-depths-7d74bf55.tar.gz',
         'tpu_v5e4_four_depths_runner.sh': ROOT / 'validation/tpu_v5e4_four_depths_runner.sh'}
result = {}
for name, path in files.items():
    data = path.read_bytes()
    checksum = b64encode(md5(data).digest()).decode('ascii')
    url = f'https://storage.googleapis.com/upload/storage/v1/b/{BUCKET}/o'
    for attempt in range(12):
        try:
            response = requests.post(url, params={'uploadType': 'media', 'name': name,
                                                  'ifGenerationMatch': '0'},
                                     headers=headers, data=data, timeout=30)
            if response.status_code == 412:
                response = requests.get(f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{name}',
                                        headers=headers, timeout=30)
            response.raise_for_status()
            metadata = response.json()
            if metadata.get('md5Hash') != checksum or int(metadata.get('size', '-1')) != len(data):
                raise ValueError('remote checksum/size mismatch: ' + name)
            result[name] = {'sha256': sha256(data).hexdigest(), 'md5': checksum,
                            'bytes': len(data), 'generation': metadata.get('generation')}
            print('verified upload', name, len(data), flush=True)
            break
        except requests.RequestException as error:
            print('retry', name, attempt + 1, type(error).__name__, flush=True)
            if attempt == 11:
                raise
            time.sleep(2)
with RECEIPT.open('x', encoding='utf-8') as output:
    json.dump({'bucket': BUCKET, 'files': result}, output, indent=2)
    output.write('\n')
