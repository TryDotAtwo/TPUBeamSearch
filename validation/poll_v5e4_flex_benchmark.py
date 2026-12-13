"""Read the latest uploaded fixed benchmark status without listing a bucket."""
import json
import os
from pathlib import Path
import subprocess

import requests

root = Path(__file__).resolve().parents[1]
run = json.loads((root / '.local/codex-flex-261116-5e11f1e1-run.json').read_text())
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(root / '.local/gcloud-config')
token = subprocess.run([str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                        'auth', 'print-access-token'], env=env, capture_output=True,
                       text=True, check=True, timeout=60).stdout.strip()
url = 'https://storage-download.googleapis.com/' + run['bucket'] + '/' + run['prefix'] + 'results/fixed-benchmark.json'
response = requests.get(url, headers={'Authorization': 'Bearer ' + token}, timeout=15)
response.raise_for_status()
report = response.json()
print(json.dumps({'status': report['status'], 'runs': report['runs']}, indent=2))
