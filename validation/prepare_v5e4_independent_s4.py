"""Prepare one bounded Flex-start TPU with three independent expiry mechanisms."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / '.local'
LABEL = 'b4126c90'
NODE = 'codex-flex-261117-' + LABEL
QUEUE = 'q-' + NODE
PREFIX = 'flex-' + LABEL + '/'
package = json.loads((ROOT / f'test_results/v5e4-flex-package-{LABEL}.json').read_text())
stage = json.loads((ROOT / f'test_results/v5e4-flex-stage-{LABEL}.json').read_text())
overlay = LOCAL / f'tpubeam-flex-{LABEL}.tar.gz'
runner = ROOT / 'validation/tpu_v5e4_independent_s4_runner.sh'
overlay_hash, runner_hash = (sha256(path.read_bytes()).hexdigest() for path in (overlay, runner))
assert package['archive_sha256'] == overlay_hash == stage['files']['tpubeam-flex-overlay.tar.gz']['sha256']
assert package['runner_sha256'] == runner_hash == stage['files'][runner.name]['sha256']
assert stage['prefix'] == PREFIX and stage['bucket'] == package['base_bucket']
for name, expected in package['files'].items():
    assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
now = datetime.now(timezone.utc)
stamp = lambda value: value.isoformat(timespec='seconds').replace('+00:00', 'Z')
local_deadline, remote_deadline, cloud_deadline = (now + timedelta(minutes=n) for n in (180, 182, 185))
# Bound the new three-hour request at the more expensive published on-demand
# rate, rather than treating promotional credits as a spending authorization.
upper = package['prior_tpu_only_estimate_usd'] + 4.8 * 3.25
if upper >= 126:
    raise ValueError('insufficient margin under the authorized $130 series budget')
run = {'project': 'tpubeamsearch', 'zone': 'us-west4-a', 'node': NODE, 'queue': QUEUE,
       'label': LABEL, 'accelerator': 'v5litepod-4', 'bucket': stage['bucket'],
       'prefix': PREFIX, 'guardQueue': 'codex-suite-ecd8fac3', 'guardRegion': 'us-west4',
       'preparedUtc': stamp(now), 'validUntilUtc': stamp(now + timedelta(minutes=20)),
       'localDeadlineUtc': stamp(local_deadline), 'remoteDeadlineUtc': stamp(remote_deadline),
       'cloudDeadlineUtc': stamp(cloud_deadline), 'maxRunDuration': '3h',
       'approvedTotalSeriesUsd': 130, 'priorSeriesTpuEstimateUsd': package['prior_tpu_only_estimate_usd'],
       'publishedFlexTpuUsdPerHour': 2.4, 'conservativeTpuHourlyReferenceUsd': 4.8,
       'tpuOnlyPlanningEstimateUsd': upper,
       'rateScope': 'prior TPU-only estimate plus 3h15m at US west4 on-demand reference; '
                    'excludes ancillary charges; not an invoice',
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
           'tpubeam-flex-overlay.tar.gz': (PREFIX + 'tpubeam-flex-overlay.tar.gz', overlay_hash),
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
