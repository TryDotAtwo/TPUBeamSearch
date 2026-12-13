"""Prepare one source-pinned Spot comparison with independent expiry guards."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / '.local'
LABEL = 'b7e6c421'
NODE = 'codex-arch-261116-' + LABEL
QUEUE = 'q-' + NODE
PREFIX = 'architecture-' + LABEL + '/'
package = json.loads((ROOT / f'test_results/v5e4-architecture-package-{LABEL}.json').read_text())
stage = json.loads((ROOT / f'test_results/v5e4-architecture-stage-{LABEL}.json').read_text())
prior = json.loads((ROOT / 'test_results/v5e4-fp16-03b9e6a7/cloud-cleanup.json').read_text())
overlay = LOCAL / f'tpubeam-architecture-{LABEL}.tar.gz'
runner = ROOT / 'validation/tpu_v5e4_architecture_runner.sh'
overlay_hash, runner_hash = (sha256(path.read_bytes()).hexdigest() for path in (overlay, runner))
assert package['archive_sha256'] == overlay_hash == stage['files']['tpubeam-architecture-overlay.tar.gz']['sha256']
assert package['runner_sha256'] == runner_hash == stage['files'][runner.name]['sha256']
assert stage['prefix'] == PREFIX and stage['bucket'] == package['base_bucket']
assert stage['base_object'] == package['base_object'] and stage['base_sha256'] == package['base_sha256']
for name, expected in package['files'].items():
    assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
assert prior['status'] == 'resources_confirmed_absent' and prior['approved_series_usd'] == 30
now = datetime.now(timezone.utc)
stamp = lambda value: value.isoformat(timespec='seconds').replace('+00:00', 'Z')
local_deadline, remote_deadline, cloud_deadline = (now + timedelta(minutes=n) for n in (20, 21, 22))
upper = prior['series_tpu_spot_usd_upper_estimate'] + 5.664 * 27 / 60
if upper >= 28:
    raise ValueError('insufficient margin under the authorized $30 series budget')
run = {'project': 'tpubeamsearch', 'zone': 'us-south1-a', 'node': NODE, 'queue': QUEUE,
       'label': LABEL, 'accelerator': 'v5litepod-4', 'bucket': stage['bucket'],
       'prefix': PREFIX, 'guardQueue': 'codex-suite-ecd8fac3', 'guardRegion': 'us-west4',
       'preparedUtc': stamp(now), 'validUntilUtc': stamp(now + timedelta(minutes=5)),
       'localDeadlineUtc': stamp(local_deadline), 'remoteDeadlineUtc': stamp(remote_deadline),
       'cloudDeadlineUtc': stamp(cloud_deadline), 'approvedTotalSeriesUsd': 30,
       'priorSeriesTpuSpotEstimateUsd': prior['series_tpu_spot_usd_upper_estimate'],
       'conservativeHourlyOnDemandReferenceUsd': 5.664, 'guardPlusDeletionMinutes': 27,
       'tpuOnlyPlanningEstimateUsd': upper,
       'rateScope': 'prior Spot TPU-only estimate through resource absence; this request bounded '
                    'at on-demand for 27 minutes, excluding ancillary charges; not a bill',
       'baseSha256': package['base_sha256'], 'overlaySha256': overlay_hash, 'runnerSha256': runner_hash}
expiry = (LOCAL / 'tpu_spot_queue_expiry_template.sh').read_text(encoding='utf-8')
for old, new in {'__DEADLINE_EPOCH__': str(int(remote_deadline.timestamp())),
                 '__PROJECT__': run['project'], '__ZONE__': run['zone'],
                 '__QUEUE__': QUEUE, '__NODE__': NODE}.items():
    assert old in expiry
    expiry = expiry.replace(old, new)
supervisor = (LOCAL / 'tpu_v5e4_depth_supervisor_template.py').read_text(encoding='utf-8')
inputs = "INPUTS = {'tpubeam-depth.tar.gz': '__ARCHIVE_SHA256__',\n          'tpu_v5e4_depth_runner.sh': '__RUNNER_SHA256__'}"
objects = {'tpubeam-base.tar.gz': (package['base_object'], package['base_sha256']),
           'tpubeam-architecture-overlay.tar.gz': (PREFIX + 'tpubeam-architecture-overlay.tar.gz', overlay_hash),
           runner.name: (PREFIX + runner.name, runner_hash)}
replacement = ('INPUTS = ' + repr({name: value[1] for name, value in objects.items()}) + '\n'
               + 'OBJECTS = ' + repr({name: value[0] for name, value in objects.items()}))
for old, new in {inputs: replacement, '__BUCKET__': stage['bucket'],
                 'tpu_v5e4_depth_runner.sh': runner.name,
                 'quote(name, safe="")': 'quote(OBJECTS[name], safe="")',
                 'quote("results/" + path.name, safe="")': f'quote("{PREFIX}results/" + path.name, safe="")',
                 "environment['HOME'] = str(ROOT)\n": ''}.items():
    assert old in supervisor, old
    supervisor = supervisor.replace(old, new)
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
