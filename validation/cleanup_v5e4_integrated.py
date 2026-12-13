"""Delete only this run's labelled TPU and verify both resources are absent."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / '.local/codex-integrated-261116-c4d90e71-run.json'
run = json.loads(RUN_PATH.read_text())
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
env['CLOUDSDK_CORE_HTTP_TIMEOUT'] = '15'
auth = subprocess.run([str(ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'),
                       'auth', 'print-access-token'], env=env, text=True,
                      capture_output=True, timeout=60)
if auth.returncode:
    raise RuntimeError('Google Cloud credential unavailable; expiry guards remain armed')
headers = {'Authorization': 'Bearer ' + auth.stdout.strip()}
base = f"https://content-tpu.googleapis.com/v2/projects/{run['project']}/locations/{run['zone']}/"
queue = base + 'queuedResources/' + run['queue']
node = base + 'nodes/' + run['node']


def request(method, url, **kwargs):
    for attempt in range(10):
        try:
            response = requests.request(method, url, headers=headers, timeout=15, **kwargs)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError('transient status')
            return response
        except requests.RequestException as error:
            print('cleanup network retry', attempt + 1, type(error).__name__, flush=True)
            time.sleep(2)
    raise RuntimeError('cleanup network unavailable; expiry guards remain armed')


for _ in range(40):
    qr = request('GET', queue)
    nr = request('GET', node)
    if qr.status_code == nr.status_code == 404:
        observed = datetime.now(timezone.utc)
        break
    if qr.status_code == 200:
        specs = qr.json().get('tpu', {}).get('nodeSpec', [])
        if (len(specs) != 1 or specs[0].get('nodeId') != run['node']
                or specs[0].get('node', {}).get('labels', {}).get('codexjob') != run['label']):
            raise ValueError('queue ownership mismatch; not deleting')
        deleted = request('DELETE', queue, params={'force': 'true'})
        if deleted.status_code not in (200, 202, 404, 409):
            deleted.raise_for_status()
    elif qr.status_code != 404:
        qr.raise_for_status()
    if nr.status_code == 200 and qr.status_code == 404:
        if nr.json().get('labels', {}).get('codexjob') != run['label']:
            raise ValueError('node ownership mismatch; not deleting')
        deleted = request('DELETE', node)
        if deleted.status_code not in (200, 202, 404, 409):
            deleted.raise_for_status()
    elif nr.status_code not in (200, 404):
        nr.raise_for_status()
    print('waiting for owned TPU deletion', flush=True)
    time.sleep(5)
else:
    raise RuntimeError('TPU absence not confirmed; expiry guards remain armed')

# The create response timestamp bounds the paid interval conservatively even
# while a Spot request was waiting. This is a catalog estimate, not an invoice.
created = datetime.fromisoformat(run['preparedUtc'].replace('Z', '+00:00'))
hours = max(0, (observed - created).total_seconds()) / 3600
new_cost = hours * 3.166288
receipt = {'status': 'resources_confirmed_absent', 'project': run['project'],
    'zone': run['zone'], 'node': run['node'], 'queue': run['queue'],
    'cost_bound_start_utc': created.isoformat(), 'both_not_found_utc': observed.isoformat(),
    'spot_catalog_usd_per_hour': 3.166288, 'current_run_upper_estimate_usd': new_cost,
    'prior_series_tpu_spot_estimate_usd': run['priorSeriesTpuSpotEstimateUsd'],
    'series_tpu_only_estimate_usd': run['priorSeriesTpuSpotEstimateUsd'] + new_cost,
    'approved_series_usd': run['approvedTotalSeriesUsd'],
    'scope': 'Catalog estimate from preparation to confirmed resource absence; excludes storage, '
             'network, Cloud Tasks, taxes and credits; not an invoice'}
dest = ROOT / 'test_results/v5e4-integrated-c4d90e71'
dest.mkdir(parents=True, exist_ok=True)
(dest / 'cloud-cleanup.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
Path(str(RUN_PATH) + '.complete').write_text('verified TPU and queue absent\n', encoding='utf-8')
print(json.dumps(receipt, indent=2), flush=True)

# Remove just this run's scheduled guard once deletion has been established.
task = (f"https://content-cloudtasks.googleapis.com/v2/projects/{run['project']}/"
        f"locations/{run['guardRegion']}/queues/{run['guardQueue']}/tasks/cleanup-{run['label']}")
response = request('DELETE', task)
if response.status_code not in (200, 204, 404):
    response.raise_for_status()
confirmed = request('GET', task)
if confirmed.status_code != 404:
    raise RuntimeError('TPU is absent, but guard task removal was not confirmed')
print('cloud guard task removed', flush=True)
