"""Record fresh v5e-4 absence and conservative catalog-based TPU costs."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
GCLOUD = ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'
os.environ['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
PROJECT, ZONE = 'tpubeamsearch', 'us-south1-a'
NODE, QUEUE = 'codex-four-261115-7d74bf55', 'q-codex-four-261115-7d74bf55'
observations = []
for kind, name, command in (
    ('node', NODE, ('tpu-vm', 'describe', NODE)),
    ('queued_resource', QUEUE, ('queued-resources', 'describe', QUEUE)),
):
    process = subprocess.run(
        [str(GCLOUD), 'compute', 'tpus', *command, '--project=' + PROJECT,
         '--zone=' + ZONE, '--format=value(name)'],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=90,
    )
    checked_at = datetime.now(timezone.utc)
    message = process.stdout + process.stderr
    assert process.returncode != 0 and 'NOT_FOUND' in message and name in message, (
        kind, process.returncode, message,
    )
    observations.append({'resource': kind, 'status': 'NOT_FOUND',
                         'checked_utc': checked_at.isoformat()})

config = json.loads((ROOT / '.local/codex-four-261115-7d74bf55-run.json').read_text(encoding='utf-8'))
queue_created = datetime.fromisoformat('2026-11-15T05:37:54.359864+00:00')
bound_time = datetime.fromisoformat(observations[-1]['checked_utc'])
hours = (bound_time - queue_created).total_seconds() / 3600
spot_rate = 3.166288
prior_estimate = config['priorSeriesTpuSpotEstimateUsd']
output = {
    'status': 'resources_confirmed_absent', 'project': PROJECT, 'zone': ZONE,
    'queue': QUEUE, 'node': NODE, 'observations': observations,
    'queue_creation_utc': queue_created.isoformat(),
    'catalog_spot_usd_per_four_chip_hour': spot_rate,
    'current_run_hours_from_queue_creation_to_absence_check': hours,
    'current_run_tpu_spot_usd_upper_estimate': hours * spot_rate,
    'prior_series_tpu_spot_usd_estimate': prior_estimate,
    'series_tpu_spot_usd_upper_estimate': prior_estimate + hours * spot_rate,
    'scope': 'Catalog estimate through confirmed resource absence, not a billing invoice; '
             'excludes taxes, storage, networking and Cloud Tasks and does not establish '
             'whether account credits were applied.',
    'approved_series_usd': config['approvedTotalSeriesUsd'],
    'catalog_receipt': 'test_results/tpu-catalog-refresh-20261115-current.json',
}
target = ROOT / 'test_results/v5e4-four-7d74bf55/cloud-cleanup.json'
with target.open('x', encoding='utf-8') as stream:
    json.dump(output, stream, indent=2)
    stream.write('\n')
print(json.dumps(output, indent=2))
