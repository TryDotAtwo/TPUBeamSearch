"""Record confirmed resource absence and a TPU-only upper cost estimate."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GCLOUD = ROOT / '.local/gcloud-cli-584/google-cloud-sdk/bin/gcloud.cmd'
os.environ['CLOUDSDK_CONFIG'] = str(ROOT / '.local/gcloud-config')
os.environ['CLOUDSDK_CORE_HTTP_TIMEOUT'] = '20'
PROJECT, ZONE = 'tpubeamsearch', 'us-south1-a'
NODE, QUEUE = 'codex-fp16-261115-03b9e6a7', 'q-codex-fp16-261115-03b9e6a7'
observations = []
for kind, name, command in (
    ('node', NODE, ('tpu-vm', 'describe', NODE)),
    ('queued_resource', QUEUE, ('queued-resources', 'describe', QUEUE)),
):
    process = subprocess.run(
        [str(GCLOUD), 'compute', 'tpus', *command, '--project=' + PROJECT,
         '--zone=' + ZONE, '--format=value(name)'],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=90)
    message = process.stdout + process.stderr
    if process.returncode == 0 or 'NOT_FOUND' not in message or name not in message:
        raise RuntimeError(f'{kind} absence not established: {message[:500]}')
    observations.append({'resource': kind, 'status': 'NOT_FOUND',
                         'checked_utc': datetime.now(timezone.utc).isoformat()})
config = json.loads((ROOT / '.local/codex-fp16-261115-03b9e6a7-run.json').read_text())
created = datetime.fromisoformat('2026-11-15T06:25:10.609412+00:00')
end = datetime.fromisoformat(observations[-1]['checked_utc'])
hours = (end - created).total_seconds() / 3600
rate = 3.166288
prior = config['priorSeriesTpuSpotEstimateUsd']
receipt = {'status': 'resources_confirmed_absent', 'project': PROJECT, 'zone': ZONE,
           'queue': QUEUE, 'node': NODE, 'observations': observations,
           'queue_creation_utc': created.isoformat(), 'catalog_spot_usd_per_four_chip_hour': rate,
           'current_run_hours_from_queue_creation_to_absence_check': hours,
           'current_run_tpu_spot_usd_upper_estimate': hours * rate,
           'prior_series_tpu_spot_usd_estimate': prior,
           'series_tpu_spot_usd_upper_estimate': prior + hours * rate,
           'approved_series_usd': config['approvedTotalSeriesUsd'],
           'scope': 'Catalog estimate from queue creation through verified resource absence; '
                    'not a billing invoice and excludes taxes, storage, network, Tasks and credit application',
           'catalog_receipt': 'test_results/tpu-catalog-refresh-20261115-current.json'}
target = ROOT / 'test_results/v5e4-fp16-03b9e6a7/cloud-cleanup.json'
with target.open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
