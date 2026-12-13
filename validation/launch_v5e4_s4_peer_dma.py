"""Create this one verified Flex-start v5e-4 resource exactly once."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import requests


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / '.local'
RUN_PATH = LOCAL / 'codex-flex-261117-a6d2f04c-run.json'
RUN = json.loads(RUN_PATH.read_text(encoding='utf-8'))
PACKAGE = json.loads((ROOT / 'test_results/v5e4-flex-package-a6d2f04c.json').read_text())
STAGE = json.loads((ROOT / 'test_results/v5e4-flex-stage-a6d2f04c.json').read_text())
NODE = RUN['node']
MARKER = LOCAL / (NODE + '-create.json')
STARTUP = LOCAL / (NODE + '-startup.sh')
GCLOUD = LOCAL / 'gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'
BASE = f"https://content-tpu.googleapis.com/v2/projects/{RUN['project']}/locations/{RUN['zone']}/"

if MARKER.exists():
    raise FileExistsError('create already attempted; inspect the exact queue/node before retrying')
if (RUN['accelerator'] != 'v5litepod-4' or RUN['maxRunDuration'] != '3h'
        or RUN['approvedTotalSeriesUsd'] != 130
        or RUN['tpuOnlyPlanningEstimateUsd'] >= 130
        or STAGE['prefix'] != RUN['prefix']
        or PACKAGE['archive_sha256'] != RUN['overlaySha256']
        or PACKAGE['runner_sha256'] != RUN['runnerSha256']):
    raise ValueError('prepared source, resource, or budget receipt mismatch')
if datetime.fromisoformat(RUN['validUntilUtc'].replace('Z', '+00:00')) <= datetime.now(timezone.utc):
    raise ValueError('Flex-start validity window expired; prepare a new guarded run')
if not STARTUP.is_file():
    raise ValueError('missing startup supervisor script')
startup_text = STARTUP.read_text(encoding='utf-8')
for expected in (RUN['bucket'], RUN['prefix'], PACKAGE['base_sha256'],
                 PACKAGE['archive_sha256'], PACKAGE['runner_sha256']):
    if expected not in startup_text:
        raise ValueError('startup supervisor input manifest mismatch')
if (ROOT / f'test_results/v5e4-flex-{RUN["label"]}/cloud-cleanup.json').exists():
    raise ValueError('cleanup receipt already exists')
if not (LOCAL / (NODE + '-watchdog.log')).is_file() or 'armed project=' not in (
        LOCAL / (NODE + '-watchdog.log')).read_text(encoding='utf-8-sig', errors='replace'):
    raise ValueError('local expiry watchdog is not confirmed')

env = os.environ.copy()
env.update(CLOUDSDK_CONFIG=str(LOCAL / 'gcloud-config'),
           CLOUDSDK_CORE_HTTP_TIMEOUT='20',
           CLOUDSDK_API_ENDPOINT_OVERRIDES_TPU='https://content-tpu.googleapis.com/')
auth = subprocess.run([str(GCLOUD), 'auth', 'print-access-token'], env=env,
                      capture_output=True, text=True, timeout=60)
if auth.returncode:
    raise RuntimeError('Google Cloud credential unavailable')
headers = {'Authorization': 'Bearer ' + auth.stdout.strip()}


def get_owned_state(url):
    for attempt in range(10):
        try:
            return requests.get(url, headers=headers, timeout=15)
        except requests.RequestException as error:
            print('pre-create state retry', attempt + 1, type(error).__name__, flush=True)
            time.sleep(2)
    raise RuntimeError('could not confirm owned TPU resources absent')


for kind, name in (('queuedResources', RUN['queue']), ('nodes', NODE)):
    response = get_owned_state(BASE + kind + '/' + name)
    if response.status_code != 404:
        raise RuntimeError(f'{kind}/{name} is not absent; refused to create a duplicate')

command = [
    str(GCLOUD), 'alpha', 'compute', 'tpus', 'queued-resources', 'create', RUN['queue'],
    '--accelerator-type=' + RUN['accelerator'],
    '--runtime-version=v2-alpha-tpuv5-lite',
    '--node-id=' + NODE,
    '--labels=codexjob=' + RUN['label'],
    '--metadata-from-file=startup-script=' + str(STARTUP),
    '--scopes=https://www.googleapis.com/auth/cloud-platform',
    '--valid-until-time=' + RUN['validUntilUtc'],
    '--provisioning-model=flex-start',
    '--max-run-duration=' + RUN['maxRunDuration'],
    '--zone=' + RUN['zone'], '--project=' + RUN['project'],
    '--async', '--quiet', '--format=json',
]
record = {'status': 'attempted', 'project': RUN['project'], 'zone': RUN['zone'],
          'node': NODE, 'queue': RUN['queue'], 'package_sha256': PACKAGE['archive_sha256'],
          'started_utc': datetime.now(timezone.utc).isoformat()}
with MARKER.open('x', encoding='utf-8') as stream:
    json.dump(record, stream, indent=2)
    stream.write('\n')
try:
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                            text=True, timeout=150)
    record.update(returncode=result.returncode, stdout=result.stdout[-1200:],
                  stderr=result.stderr[-1200:])
    record['status'] = 'queued_request_created' if result.returncode == 0 else 'uncertain'
except subprocess.TimeoutExpired as error:
    record.update(status='uncertain',
                  stdout=(error.stdout or '')[-1200:] if error.stdout else '',
                  stderr=(error.stderr or '')[-1200:] if error.stderr else '')
MARKER.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
print(json.dumps(record, indent=2), flush=True)
if record['status'] != 'queued_request_created':
    sys.exit(1)
