"""Run two wider trained Megaminx searches on the already provisioned v5e-4."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

RUN_ID = 'ecd8fac3'
STAGED = Path('/tmp/tpu-beam-trained-large-' + RUN_ID)
PRIOR = Path('/opt/tpu-beam-trained-' + RUN_ID)
ROOT = Path('/opt/tpu-beam-trained-large-' + RUN_ID)
RESULTS = Path('/opt/tpu-beam-run/results')
REPORT = RESULTS / 'large-trained-dispatch.json'
PYTHON = '/opt/tpu-beam-run/tpu-beam-venv/bin/python'
MODEL_SHA = '07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4'
report = {'status': 'preparing', 'events': [], 'source_sha256': {}}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save():
    temp = REPORT.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(REPORT)


def run_case(name, scramble, max_depth, timeout):
    row = {'case': name, 'status': 'running', 'scramble_indices': scramble,
           'beam': 16384, 'max_depth': max_depth}
    report['events'].append(row)
    save()
    output = RESULTS / f'large-trained-{name}.json'
    log = RESULTS / f'large-trained-{name}.log'
    env = os.environ.copy()
    env.update(JAX_PLATFORMS='tpu', PYTHONUNBUFFERED='1',
               PYTHONPATH=os.pathsep.join((str(ROOT / 'src'), str(ROOT))))
    command = [PYTHON, '-u', str(ROOT / 'validation/tpu_v5e4_megaminx.py'),
               '--input', str(PRIOR / 'model'), '--bundle-sha256', MODEL_SHA,
               '--output', str(output), '--stress', '--beam', '16384',
               '--parent-capacity', '4096', '--bank-capacity', '8192',
               '--resident-shards', '2', '--inference-batch', '128',
               '--max-depth', str(max_depth), '--scramble-indices',
               ','.join(map(str, scramble))]
    started = time.monotonic()
    with log.open('wb') as handle:
        try:
            proc = subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                                  stderr=subprocess.STDOUT, timeout=timeout)
            row.update(status='finished', exit_code=proc.returncode)
        except subprocess.TimeoutExpired:
            row.update(status='timeout', exit_code=None)
    row['seconds'] = time.monotonic() - started
    if output.exists():
        evidence = json.loads(output.read_text(encoding='utf-8'))
        for key in ('status', 'search_status', 'depth', 'replay_verified', 'layer_counts'):
            row['evidence_' + key] = evidence.get(key)
    save()


try:
    manifest = json.loads((STAGED / 'manifest.json').read_text(encoding='utf-8'))
    for relative, expected in manifest.items():
        actual = digest(STAGED / relative)
        if actual != expected:
            raise ValueError('staged source hash mismatch: ' + relative)
        report['source_sha256'][relative] = actual
    if digest(PRIOR / 'inputs/model.tar.gz') != MODEL_SHA:
        raise ValueError('trained model hash mismatch')
    precision = json.loads((RESULTS / 'trained-megaminx-precision.json').read_text(encoding='utf-8'))
    for relative, expected in precision['source_sha256'].items():
        if relative.startswith('src/') and digest(PRIOR / relative) != expected:
            raise ValueError('previously tested source changed: ' + relative)
    ROOT.mkdir(parents=True, exist_ok=False)
    shutil.copytree(PRIOR / 'src', ROOT / 'src')
    (ROOT / 'validation').mkdir()
    shutil.copyfile(STAGED / 'validation/tpu_v5e4_megaminx.py',
                    ROOT / 'validation/tpu_v5e4_megaminx.py')
    report['status'] = 'running'
    save()
    run_case('scramble12', [0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12], 18, 1500)
    run_case('scramble20', [0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12,
                            1, 15, 7, 21, 9, 13, 23, 5], 26, 1800)
    report['status'] = 'finished'
except BaseException:
    report.update(status='failed', traceback=traceback.format_exc())
finally:
    save()
