"""Read the two owned TPU resources without changing them."""
import json
import os
from pathlib import Path
import subprocess
import time

import requests

root = Path(__file__).resolve().parents[1]
run = json.loads((root / '.local/codex-flex-261117-a6d2f04c-run.json').read_text())
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(root / '.local/gcloud-config')
token = subprocess.run([str(root / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                        'auth', 'print-access-token'], env=env, capture_output=True,
                       text=True, check=True, timeout=60).stdout.strip()
base = f"https://content-tpu.googleapis.com/v2/projects/{run['project']}/locations/{run['zone']}/"


def get(url):
    for attempt in range(10):
        try:
            return requests.get(url, headers={'Authorization': 'Bearer ' + token}, timeout=15)
        except requests.RequestException as error:
            print('status retry', attempt + 1, type(error).__name__, flush=True)
            time.sleep(2)
    raise RuntimeError('TPU read-only status request unavailable')


for kind, name in (('queuedResources', run['queue']), ('nodes', run['node'])):
    response = get(base + kind + '/' + name)
    if response.status_code == 200:
        data = response.json()
        print(kind, response.status_code, 'state', data.get('state'),
              'queued_resource_state', data.get('state', {}).get('state')
              if isinstance(data.get('state'), dict) else None)
    else:
        print(kind, response.status_code)
