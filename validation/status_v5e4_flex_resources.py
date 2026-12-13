"""Read the two owned TPU resources without changing them."""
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
base = f"https://content-tpu.googleapis.com/v2/projects/{run['project']}/locations/{run['zone']}/"
for kind, name in (('queuedResources', run['queue']), ('nodes', run['node'])):
    response = requests.get(base + kind + '/' + name,
                            headers={'Authorization': 'Bearer ' + token}, timeout=15)
    if response.status_code == 200:
        data = response.json()
        print(kind, response.status_code, 'state', data.get('state'),
              'queued_resource_state', data.get('state', {}).get('state')
              if isinstance(data.get('state'), dict) else None)
    else:
        print(kind, response.status_code)
