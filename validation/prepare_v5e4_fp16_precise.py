"""Prepare one Spot v5e-4 run with three time-based expiry guards."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / '.local'
LABEL = '03b9e6a7'
NODE = 'codex-fp16-261115-' + LABEL
QUEUE = 'q-' + NODE
PREFIX = 'fp16-' + LABEL + '/'
archive = LOCAL / f'tpubeam-fp16-precise-{LABEL}.tar.gz'
overlay = LOCAL / f'tpubeam-fp16-overlay-{LABEL}.tar.gz'
runner = ROOT / 'validation/tpu_v5e4_fp16_v2_runner.sh'
package = json.loads((ROOT / f'test_results/v5e4-fp16-package-{LABEL}.json').read_text())
stage = json.loads((ROOT / f'test_results/v5e4-fp16-stage-{LABEL}.json').read_text())
overlay_package = json.loads((ROOT / f'test_results/v5e4-fp16-overlay-package-{LABEL}.json').read_text())
overlay_stage = json.loads((ROOT / f'test_results/v5e4-fp16-overlay-stage-{LABEL}.json').read_text())
prior = json.loads((ROOT / 'test_results/v5e4-four-7d74bf55/cloud-cleanup.json').read_text())
archive_hash, overlay_hash, runner_hash = (sha256(path.read_bytes()).hexdigest()
                                             for path in (archive, overlay, runner))
assert package['archive_sha256'] == archive_hash
assert overlay_package['archive_sha256'] == overlay_hash and overlay_package['runner_sha256'] == runner_hash
assert stage['prefix'] == overlay_stage['prefix'] == PREFIX and stage['bucket'] == overlay_stage['bucket']
assert stage['files']['tpubeam-fp16-precise.tar.gz']['sha256'] == archive_hash
assert overlay_stage['files']['tpubeam-fp16-overlay.tar.gz']['sha256'] == overlay_hash
assert overlay_stage['files']['tpu_v5e4_fp16_v2_runner.sh']['sha256'] == runner_hash
for name, expected in overlay_package['files'].items():
    assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
assert prior['status'] == 'resources_confirmed_absent' and prior['approved_series_usd'] == 30
now = datetime.now(timezone.utc)
stamp = lambda value: value.isoformat(timespec='seconds').replace('+00:00', 'Z')
local_deadline, remote_deadline, cloud_deadline = (
    now + timedelta(minutes=n) for n in (33, 34, 35))
upper = prior['series_tpu_spot_usd_upper_estimate'] + 5.664 * 40 / 60
if upper >= 28:
    raise ValueError('insufficient margin under the authorized $30 series budget')
run = {'project': 'tpubeamsearch', 'zone': 'us-south1-a', 'node': NODE, 'queue': QUEUE,
       'label': LABEL, 'accelerator': 'v5litepod-4', 'bucket': stage['bucket'],
       'prefix': PREFIX, 'guardQueue': 'codex-suite-ecd8fac3', 'guardRegion': 'us-west4',
       'preparedUtc': stamp(now), 'validUntilUtc': stamp(now + timedelta(minutes=8)),
       'localDeadlineUtc': stamp(local_deadline), 'remoteDeadlineUtc': stamp(remote_deadline),
       'cloudDeadlineUtc': stamp(cloud_deadline), 'approvedTotalSeriesUsd': 30,
       'priorSeriesTpuSpotEstimateUsd': prior['series_tpu_spot_usd_upper_estimate'],
       'conservativeHourlyOnDemandReferenceUsd': 5.664, 'guardPlusDeletionMinutes': 40,
       'tpuOnlyPlanningEstimateUsd': upper,
       'rateScope': 'prior Spot TPU-only estimate through observed absence; this request bounded '
                    'at on-demand through 40 minutes, excluding ancillary charges; not a bill',
       'archiveSha256': archive_hash, 'overlaySha256': overlay_hash, 'runnerSha256': runner_hash}
expiry = (LOCAL / 'tpu_spot_queue_expiry_template.sh').read_text(encoding='utf-8')
for old, new in {'__DEADLINE_EPOCH__': str(int(remote_deadline.timestamp())),
                 '__PROJECT__': run['project'], '__ZONE__': run['zone'],
                 '__QUEUE__': QUEUE, '__NODE__': NODE}.items():
    expiry = expiry.replace(old, new)
supervisor = (LOCAL / 'tpu_v5e4_depth_supervisor_template.py').read_text(encoding='utf-8')
for old, new in {'__BUCKET__': stage['bucket'], '__ARCHIVE_SHA256__': archive_hash,
                 '__RUNNER_SHA256__': runner_hash,
                 'tpubeam-depth.tar.gz': 'tpubeam-fp16-precise.tar.gz',
                 'tpu_v5e4_depth_runner.sh': 'tpu_v5e4_fp16_v2_runner.sh',
                 'quote(name, safe="")': f'quote("{PREFIX}" + name, safe="")',
                 'quote("results/" + path.name, safe="")':
                     f'quote("{PREFIX}results/" + path.name, safe="")',
                 "environment['HOME'] = str(ROOT)\n": ''}.items():
    assert old in supervisor, old
    supervisor = supervisor.replace(old, new)
assert supervisor.count('INPUTS = {') == 1
supervisor = supervisor.replace('INPUTS = {',
    f"INPUTS = {{'tpubeam-fp16-overlay.tar.gz': '{overlay_hash}',\n          ")
assert not any(tag in expiry or tag in supervisor for tag in
    ('__DEADLINE_EPOCH__', '__PROJECT__', '__ZONE__', '__QUEUE__', '__NODE__',
     '__BUCKET__', '__ARCHIVE_SHA256__', '__RUNNER_SHA256__'))
compile(supervisor, '<tpu-supervisor>', 'exec')
startup = expiry + "\ncat > /usr/local/sbin/codex-tpu-supervisor.py <<'PY_SUPERVISOR'\n" + supervisor
startup += "\nPY_SUPERVISOR\nchmod 700 /usr/local/sbin/codex-tpu-supervisor.py\n"
startup += "nohup python3 /usr/local/sbin/codex-tpu-supervisor.py </dev/null >/var/log/codex-tpu-supervisor.log 2>&1 &\n"
startup_path = LOCAL / (NODE + '-startup.sh')
run_path = LOCAL / (NODE + '-run.json')
if startup_path.exists() or run_path.exists():
    raise FileExistsError('use a fresh run label')
startup_path.write_bytes(startup.encode())
with run_path.open('x', encoding='utf-8') as stream:
    json.dump(run, stream, indent=2)
    stream.write('\n')
print(json.dumps(run, indent=2))
