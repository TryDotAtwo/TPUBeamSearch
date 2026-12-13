"""Copy checksum-verified objects from this experiment's result prefix."""
from base64 import b64encode
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
BUCKET = 'tpubeam-four-464602775770-7d74bf55'
PREFIX = 'fp16-03b9e6a7/results/'
target = ROOT / 'test_results/v5e4-fp16-03b9e6a7'
target.mkdir(parents=True, exist_ok=True)
os.environ['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
gcloud = str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
token = subprocess.check_output([gcloud, 'auth', 'print-access-token'], text=True, timeout=90).strip()
headers = {'Authorization': 'Bearer ' + token}
session = requests.Session()
session.mount('https://', HTTPAdapter(max_retries=Retry(total=8, connect=8, read=8,
                                                        backoff_factor=0.4)))
response = session.get(f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o',
                       params={'prefix': PREFIX}, headers=headers, timeout=30)
response.raise_for_status()
if response.json().get('nextPageToken'):
    raise ValueError('unexpected paginated result listing')
manifest = {}
for item in response.json().get('items', []):
    name = item['name']
    if not name.startswith(PREFIX) or '/' in name[len(PREFIX):]:
        raise ValueError('unexpected object path')
    local_name = name[len(PREFIX):]
    if not local_name or local_name in ('.', '..'):
        raise ValueError('invalid object name')
    url = f'https://storage.googleapis.com/download/storage/v1/b/{BUCKET}/o/{quote(name, safe="")}'
    fetched = session.get(url, params={'alt': 'media', 'generation': item['generation']},
                          headers=headers, timeout=30)
    if fetched.status_code == 404:
        print('changed while syncing:', local_name, flush=True)
        continue
    fetched.raise_for_status()
    data = fetched.content
    if len(data) != int(item['size']) or b64encode(md5(data).digest()).decode() != item.get('md5Hash'):
        raise ValueError('result checksum or size mismatch: ' + local_name)
    temporary = target / (local_name + '.sync-tmp')
    temporary.write_bytes(data)
    temporary.replace(target / local_name)
    manifest[local_name] = {'sha256': sha256(data).hexdigest(), 'bytes': len(data),
                            'generation': item['generation']}
    print('verified', local_name, len(data), flush=True)
temporary = target / 'download-manifest.json.tmp'
temporary.write_text(json.dumps({'bucket': BUCKET, 'prefix': PREFIX, 'objects': manifest}, indent=2)
                     + '\n', encoding='utf-8')
temporary.replace(target / 'download-manifest.json')
