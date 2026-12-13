"""Arm a Cloud Tasks delete and the existing local watchdog before provisioning."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / '.local'
NODE = 'codex-integrated-261116-c4d90e71'
RUN = LOCAL / (NODE + '-run.json')
run = json.loads(RUN.read_text())
env = os.environ.copy()
env['CLOUDSDK_CONFIG'] = str(LOCAL / 'gcloud-config')
env['CLOUDSDK_CORE_HTTP_TIMEOUT'] = '15'
env['CLOUDSDK_API_ENDPOINT_OVERRIDES_TPU'] = 'https://content-tpu.googleapis.com/'
gcloud = str(LOCAL / 'gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd')
auth = subprocess.run([gcloud, 'auth', 'print-access-token'], capture_output=True,
                      text=True, env=env, timeout=60)
if auth.returncode:
    raise RuntimeError('Google Cloud credential unavailable')
headers = {'Authorization': 'Bearer ' + auth.stdout.strip()}
parent = (f"projects/{run['project']}/locations/{run['guardRegion']}/"
          f"queues/{run['guardQueue']}")
task_name = parent + '/tasks/cleanup-' + run['label']
target = (f"https://tpu.googleapis.com/v2/projects/{run['project']}/locations/{run['zone']}/"
          f"queuedResources/{run['queue']}?force=true")
url = 'https://content-cloudtasks.googleapis.com/v2/'


def request(method, path, **options):
    for attempt in range(20):
        try:
            response = requests.request(method, url + path, headers=headers, timeout=15, **options)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError('transient status')
            return response
        except requests.RequestException as error:
            print('guard network retry', attempt + 1, type(error).__name__, flush=True)
            time.sleep(2)
    raise RuntimeError('Cloud Tasks unavailable')


queue_response = request('GET', parent)
queue_response.raise_for_status()
queue = queue_response.json()
if queue.get('state') != 'RUNNING' or queue.get('httpTarget'):
    raise ValueError('guard queue must be running without an HTTP target override')
deadline = datetime.fromisoformat(run['cloudDeadlineUtc'].replace('Z', '+00:00'))
if (deadline - datetime.now(timezone.utc)).total_seconds() < 9 * 60:
    raise ValueError('guard deadline is too close; prepare a new run')
task = {'name': task_name, 'scheduleTime': run['cloudDeadlineUtc'], 'httpRequest': {
    'httpMethod': 'DELETE', 'url': target, 'oauthToken': {
        'serviceAccountEmail': '464602775770-compute@developer.gserviceaccount.com',
        'scope': 'https://www.googleapis.com/auth/cloud-platform'}}}
response = request('POST', parent + '/tasks', json={'task': task, 'responseView': 'FULL'})
if response.status_code not in (200, 409):
    response.raise_for_status()
verified = request('GET', task_name, params={'responseView': 'FULL'})
verified.raise_for_status()
actual = verified.json()
actual_deadline = datetime.fromisoformat(actual['scheduleTime'].replace('Z', '+00:00'))
http = actual.get('httpRequest', {})
if (actual_deadline != deadline or http.get('httpMethod') != 'DELETE' or http.get('url') != target
        or http.get('oauthToken', {}).get('serviceAccountEmail') != task['httpRequest']['oauthToken']['serviceAccountEmail']):
    raise ValueError('Cloud Tasks guard differs from expected target or deadline')
print('cloud guard verified', task_name, flush=True)
watchdog = LOCAL / 'tpu_spot_expiry_watchdog_v2.ps1'
watchdog_output = (LOCAL / (NODE + '-watchdog-process.log')).open('ab')
process = subprocess.Popen(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(watchdog),
                            '-ConfigPath', str(RUN)], env=env, cwd=str(ROOT),
                           stdin=subprocess.DEVNULL, stdout=watchdog_output,
                           stderr=watchdog_output, creationflags=subprocess.CREATE_NO_WINDOW)
log = LOCAL / (NODE + '-watchdog.log')
for _ in range(30):
    if process.poll() is not None:
        raise RuntimeError('local watchdog exited during startup')
    if log.exists() and 'armed project=' in log.read_text(encoding='utf-8-sig', errors='replace'):
        break
    time.sleep(1)
else:
    raise RuntimeError('local watchdog did not report armed')
(LOCAL / (NODE + '-watchdog.pid')).write_text(str(process.pid) + '\n', encoding='ascii')
print('local watchdog verified', process.pid, flush=True)
