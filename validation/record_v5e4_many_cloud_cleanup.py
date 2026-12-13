"""Record fresh cloud absence and an upper-bound catalog cost estimate."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
GCLOUD = ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'
os.environ['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
PROJECT, ZONE = 'tpubeamsearch', 'us-south1-a'
NODE, QUEUE = 'codex-many-261115-a1b3129f', 'q-codex-many-261115-a1b3129f'
PATHS = [('node', ('tpu-vm', 'describe', NODE)),
         ('queued_resource', ('queued-resources', 'describe', QUEUE))]
observations = []
for kind, command in PATHS:
    process = subprocess.run([str(GCLOUD), 'compute', 'tpus', *command,
                              '--project=' + PROJECT, '--zone=' + ZONE, '--format=value(name)'],
                             capture_output=True, text=True, encoding='utf-8', errors='replace',
                             timeout=90)
    checked_at = datetime.now(timezone.utc)
    message = process.stdout + process.stderr
    assert process.returncode != 0 and 'NOT_FOUND' in message, (kind, process.returncode, message)
    assert (NODE if kind == 'node' else QUEUE) in message
    observations.append({'resource': kind, 'status': 'NOT_FOUND', 'checked_utc': checked_at.isoformat()})

config = json.loads((ROOT / '.local/codex-many-261115-a1b3129f-run.json').read_text(encoding='utf-8'))
queue_created = datetime.fromisoformat('2026-11-15T04:33:23.325838+00:00')
bound_time = datetime.fromisoformat(observations[-1]['checked_utc'])
hours_upper_bound = (bound_time - queue_created).total_seconds() / 3600
spot_rate = 3.166288
prior_spot_estimate = config['priorSeriesTpuSpotEstimateUsd']
output = {'status': 'resources_confirmed_absent', 'project': PROJECT, 'zone': ZONE,
          'queue': QUEUE, 'node': NODE, 'observations': observations,
          'queue_creation_utc': queue_created.isoformat(),
          'catalog_spot_usd_per_four_chip_hour': spot_rate,
          'current_run_hours_from_queue_creation_to_absence_check': hours_upper_bound,
          'current_run_tpu_spot_usd_upper_estimate': hours_upper_bound * spot_rate,
          'prior_series_tpu_spot_usd_estimate': prior_spot_estimate,
          'series_tpu_spot_usd_upper_estimate': prior_spot_estimate + hours_upper_bound * spot_rate,
          'scope': 'Catalog estimate through confirmed resource absence, not a billing invoice; '
                   'excludes taxes, storage, networking and Cloud Tasks and does not establish '
                   'whether account credits were applied.',
          'approved_series_usd': config['approvedTotalSeriesUsd'],
          'catalog_receipt': 'test_results/tpu-catalog-refresh-20261115-current.json'}
target = ROOT / 'test_results/v5e4-many-a1b3129f/cloud-cleanup.json'
with target.open('x', encoding='utf-8') as stream:
    json.dump(output, stream, indent=2)
    stream.write('\n')
print(json.dumps(output, indent=2))
