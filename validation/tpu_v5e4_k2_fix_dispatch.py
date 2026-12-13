"""Run source-pinned K2 and two-depth multishard checks on the existing VM."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

ID = 'ecd8fac3'
STAGED = Path('/tmp/tpu-beam-k2fix-' + ID)
WORK = Path('/opt/tpu-beam-run/work')
EXTRA = Path('/opt/tpu-beam-k2fix-' + ID)
RESULTS = Path('/opt/tpu-beam-run/results')
PYTHON = '/opt/tpu-beam-run/tpu-beam-venv/bin/python'
REPORT = RESULTS / 'k2fix-dispatch.json'
report = {'status': 'preparing', 'events': [], 'source_sha256': {}}


def save():
    temp = REPORT.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(REPORT)


def run_case(name, script, args, *, timeout=1800, probe=False):
    row = {'case': name, 'status': 'running'}
    report['events'].append(row)
    save()
    env = os.environ.copy()
    env.update(JAX_PLATFORMS='tpu', PYTHONUNBUFFERED='1',
               PYTHONPATH=os.pathsep.join((str(EXTRA / 'src'), str(EXTRA))))
    log = RESULTS / f'k2fix-{name}.log'
    output = EXTRA / ('probe-' + name) if probe else RESULTS / f'k2fix-{name}.json'
    start = time.monotonic()
    with log.open('wb') as handle:
        try:
            process = subprocess.run([PYTHON, '-u', str(EXTRA / 'validation' / script),
                                      '--output', str(output), *args], cwd=EXTRA,
                                     stdout=handle, stderr=subprocess.STDOUT, env=env, timeout=timeout)
            row.update(status='finished', exit_code=process.returncode)
        except subprocess.TimeoutExpired:
            row.update(status='timeout', exit_code=None)
    row['seconds'] = time.monotonic() - start
    if probe and output.exists():
        for path in output.iterdir():
            if path.is_file():
                shutil.copyfile(path, RESULTS / f'k2fix-{name}-{path.name}')
        output = output / 'probe.json'
    if output.exists():
        evidence = json.loads(output.read_text(encoding='utf-8'))
        row['evidence_status'] = evidence.get('status')
        if probe:
            row['exact'] = evidence.get('exact')
    save()


try:
    manifest = json.loads((STAGED / 'manifest.json').read_text(encoding='utf-8'))
    for relative, expected in manifest.items():
        actual = hashlib.sha256((STAGED / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('staged file hash mismatch: ' + relative)
        report['source_sha256'][relative] = actual
    if EXTRA.exists():
        raise FileExistsError(EXTRA)
    shutil.copytree(WORK, EXTRA)
    for relative in manifest:
        if relative == 'validation/tpu_v5e4_k2_fix_dispatch.py':
            continue
        target = EXTRA / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(STAGED / relative, target)
    report['status'] = 'running'
    save()
    for mode in ('projection', 'compose', 'k2_only', 'k1_k2'):
        run_case(mode, 'tpu_v5e4_k2_probe.py', ['--mode', mode], probe=True, timeout=900)
    run_case('wide-k2', 'tpu_v5e4_k2_wide_probe.py', [], timeout=900)
    for mode in ('k2_only', 'k1_k2'):
        run_case('touch-' + mode, 'tpu_v5e4_touch_search.py',
                 ['--mode', mode, '--parents-per-rank', '1024', '--bank-capacity', '4096',
                  '--k2-radius', '1', '--k2-scan', 'unrolled'])
    run_case('multishard-two-depths', 'tpu_v5e4_wide_search.py',
             ['--parents-per-rank', '4096', '--beam', '16384', '--bank-capacity', '8192',
              '--resident-shards', '2'], timeout=2400)
    report['status'] = 'finished'
except BaseException:
    report.update(status='failed', traceback=traceback.format_exc())
finally:
    save()
