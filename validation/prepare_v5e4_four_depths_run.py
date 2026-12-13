"""Prepare a bounded v5e-4 run with independent expiry guards."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / '.local'
LABEL = '7d74bf55'
NODE = 'codex-four-261115-' + LABEL
QUEUE = 'q-' + NODE
BUCKET = 'tpubeam-four-464602775770-' + LABEL
stage = json.loads((ROOT / f'test_results/v5e4-four-depths-stage-{LABEL}.json').read_text())
package = json.loads((ROOT / f'test_results/v5e4-four-depths-package-{LABEL}.json').read_text())
prior = json.loads((ROOT / 'test_results/v5e4-many-a1b3129f/cloud-cleanup.json').read_text())
archive = LOCAL / f'tpubeam-four-depths-{LABEL}.tar.gz'
runner = ROOT / 'validation/tpu_v5e4_four_depths_runner.sh'
archive_hash, runner_hash = (sha256(path.read_bytes()).hexdigest() for path in (archive, runner))
assert stage['bucket'] == BUCKET and package['archive_sha256'] == archive_hash
assert package['runner_sha256'] == runner_hash
assert stage['files']['tpubeam-four-depths.tar.gz']['sha256'] == archive_hash
assert stage['files']['tpu_v5e4_four_depths_runner.sh']['sha256'] == runner_hash
assert prior['status'] == 'resources_confirmed_absent' and prior['approved_series_usd'] == 30
now = datetime.now(timezone.utc)
stamp = lambda value: value.isoformat(timespec='seconds').replace('+00:00', 'Z')
local_deadline = now + timedelta(minutes=30)
remote_deadline = now + timedelta(minutes=31)
cloud_deadline = now + timedelta(minutes=32)
prior_cost = prior['series_tpu_spot_usd_upper_estimate']
hourly, guard_minutes = 5.664, 35
estimate = prior_cost + hourly * guard_minutes / 60
if estimate >= 28:
    raise ValueError('insufficient margin under the approved $30 series budget')
run = {'project': 'tpubeamsearch', 'zone': 'us-south1-a', 'node': NODE, 'queue': QUEUE,
       'label': LABEL, 'accelerator': 'v5litepod-4', 'bucket': BUCKET,
       'guardQueue': 'codex-suite-ecd8fac3', 'guardRegion': 'us-west4',
       'preparedUtc': stamp(now), 'validUntilUtc': stamp(now + timedelta(minutes=8)),
       'localDeadlineEpoch': int(local_deadline.timestamp()), 'localDeadlineUtc': stamp(local_deadline),
       'remoteDeadlineUtc': stamp(remote_deadline), 'cloudDeadlineUtc': stamp(cloud_deadline),
       'approvedTotalSeriesUsd': 30, 'priorSeriesTpuSpotEstimateUsd': prior_cost,
       'conservativeHourlyOnDemandReferenceUsd': hourly, 'guardPlusDeletionMinutes': guard_minutes,
       'tpuOnlyPlanningEstimateUsd': estimate,
       'rateScope': 'prior Spot catalog estimate through resource absence; this run bounded '
                    'at on-demand from request through 35 minutes; not a bill and excludes '
                    'ancillary charges and credit application',
       'archiveSha256': archive_hash, 'runnerSha256': runner_hash}
expiry = (LOCAL / 'tpu_spot_queue_expiry_template.sh').read_text(encoding='utf-8')
for old, new in {'__DEADLINE_EPOCH__': str(int(remote_deadline.timestamp())),
                 '__PROJECT__': run['project'], '__ZONE__': run['zone'],
                 '__QUEUE__': QUEUE, '__NODE__': NODE}.items():
    expiry = expiry.replace(old, new)
supervisor = (LOCAL / 'tpu_v5e4_depth_supervisor_template.py').read_text(encoding='utf-8')
for old, new in {'__BUCKET__': BUCKET, '__ARCHIVE_SHA256__': archive_hash,
                 '__RUNNER_SHA256__': runner_hash,
                 'tpubeam-depth.tar.gz': 'tpubeam-four-depths.tar.gz',
                 'tpu_v5e4_depth_runner.sh': 'tpu_v5e4_four_depths_runner.sh',
                 "environment['HOME'] = str(ROOT)\n": ''}.items():
    supervisor = supervisor.replace(old, new)
assert not any(tag in expiry or tag in supervisor for tag in (
    '__DEADLINE_EPOCH__', '__PROJECT__', '__ZONE__', '__QUEUE__', '__NODE__',
    '__BUCKET__', '__ARCHIVE_SHA256__', '__RUNNER_SHA256__'))
compile(supervisor, '<tpu-supervisor>', 'exec')
startup = expiry + "\ncat > /usr/local/sbin/codex-tpu-supervisor.py <<'PY_SUPERVISOR'\n" + supervisor
startup += "\nPY_SUPERVISOR\nchmod 700 /usr/local/sbin/codex-tpu-supervisor.py\n"
startup += "nohup python3 /usr/local/sbin/codex-tpu-supervisor.py </dev/null >/var/log/codex-tpu-supervisor.log 2>&1 &\n"
startup_path = LOCAL / (NODE + '-startup.sh')
run_path = LOCAL / (NODE + '-run.json')
if startup_path.exists() or run_path.exists():
    raise FileExistsError('use a fresh run name')
startup_path.write_bytes(startup.encode('utf-8'))
with run_path.open('x', encoding='utf-8') as stream:
    json.dump(run, stream, indent=2)
    stream.write('\n')
print(json.dumps(run, indent=2))
