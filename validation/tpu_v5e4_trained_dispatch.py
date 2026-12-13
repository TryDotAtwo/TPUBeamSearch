"""Run source-pinned K2 rechecks and trained Megaminx on an existing v5e VM."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import traceback

ID = 'ecd8fac3'
STAGED = Path('/tmp/tpu-beam-trained-' + ID)
ARCHIVE = Path('/tmp/tpubeam-megaminx-precision-v2.tar.gz')
EXPECTED_ARCHIVE = 'aa345c3304e850f2f9e75f92ac09746177ca0291d4b53110c01b4702d9f0cc9c'
MODEL_SHA = '07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4'
K2ROOT = Path('/opt/tpu-beam-k2fix-' + ID)
ROOT = Path('/opt/tpu-beam-trained-' + ID)
RESULTS = Path('/opt/tpu-beam-run/results')
PYTHON = '/opt/tpu-beam-run/tpu-beam-venv/bin/python'
REPORT = RESULTS / 'trained-dispatch.json'
report = {'status': 'preparing', 'events': [], 'source_sha256': {}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save():
    temp = REPORT.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(REPORT)


def extract(archive, target):
    target.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            if not (member.isfile() or member.isdir()):
                raise ValueError('archive contains a non-file entry: ' + member.name)
            path = (target / member.name).resolve()
            if not path.is_relative_to(target.resolve()):
                raise ValueError('archive path escapes target: ' + member.name)
        tar.extractall(target)


def run_case(name, root, script, args, *, timeout=1200, probe=False):
    row = {'case': name, 'status': 'running'}
    report['events'].append(row)
    save()
    env = os.environ.copy()
    env.update(JAX_PLATFORMS='tpu', PYTHONUNBUFFERED='1',
               PYTHONPATH=os.pathsep.join((str(root / 'src'), str(root))))
    output = ROOT / ('probe-' + name) if probe else RESULTS / f'trained-{name}.json'
    start = time.monotonic()
    with (RESULTS / f'trained-{name}.log').open('wb') as handle:
        try:
            process = subprocess.run([PYTHON, '-u', str(root / 'validation' / script),
                                      '--output', str(output), *args], cwd=root, env=env,
                                     stdout=handle, stderr=subprocess.STDOUT, timeout=timeout)
            row.update(status='finished', exit_code=process.returncode)
        except subprocess.TimeoutExpired:
            row.update(status='timeout', exit_code=None)
    row['seconds'] = time.monotonic() - start
    if probe and output.exists():
        for path in output.iterdir():
            if path.is_file():
                shutil.copyfile(path, RESULTS / f'trained-{name}-{path.name}')
        output = output / 'probe.json'
    if output.exists():
        evidence = json.loads(output.read_text(encoding='utf-8'))
        row['evidence_status'] = evidence.get('status')
        if probe:
            row['exact'] = evidence.get('exact')
        elif name == 'megaminx-search':
            row['search_status'] = evidence.get('search_status')
            row['depth'] = evidence.get('depth')
            row['replay_verified'] = evidence.get('replay_verified')
    save()


try:
    prior = json.loads((RESULTS / 'k2fix-dispatch.json').read_text(encoding='utf-8'))
    if prior.get('status') != 'finished':
        raise RuntimeError('prior TPU suite has not finished')
    manifest = json.loads((STAGED / 'manifest.json').read_text(encoding='utf-8'))
    for relative, expected in manifest.items():
        actual = digest(STAGED / relative)
        if actual != expected:
            raise RuntimeError('staged file hash mismatch: ' + relative)
        report['source_sha256'][relative] = actual
    if digest(ARCHIVE) != EXPECTED_ARCHIVE:
        raise RuntimeError('trained precision input archive hash mismatch')
    extract(ARCHIVE, ROOT)
    with (RESULTS / 'trained-archive-check.log').open('wb') as log:
        subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    shutil.copytree(K2ROOT / 'src/tpu_beam_search', ROOT / 'src/tpu_beam_search', dirs_exist_ok=True)
    for relative in manifest:
        if relative == 'validation/tpu_v5e4_trained_dispatch.py':
            continue
        destination = ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(STAGED / relative, destination)
    model = ROOT / 'inputs/model.tar.gz'
    if digest(model) != MODEL_SHA:
        raise RuntimeError('model archive hash mismatch')
    extract(model, ROOT / 'model')
    report['status'] = 'running'
    save()
    for mode in ('projection', 'compose', 'k2_only', 'k1_k2'):
        run_case('k2-' + mode, K2ROOT, 'tpu_v5e4_k2_probe.py', ['--mode', mode],
                 probe=True, timeout=900)
    run_case('megaminx-search', ROOT, 'tpu_v5e4_megaminx.py',
             ['--input', str(ROOT / 'model'), '--bundle-sha256', MODEL_SHA, '--stress',
              '--beam', '4096', '--parent-capacity', '1024', '--bank-capacity', '4096',
              '--resident-shards', '2', '--inference-batch', '128', '--max-depth', '12'], timeout=2100)
    run_case('megaminx-precision', ROOT, 'tpu_v5e4_megaminx_wide_precision.py',
             ['--bundle', str(model), '--bundle-manifest', str(ROOT / 'inputs/model.tar.manifest.json'),
              '--parents-dir', str(ROOT / 'inputs/parents')], timeout=1200)
    report['status'] = 'finished'
except BaseException:
    report.update(status='failed', traceback=traceback.format_exc())
finally:
    save()
