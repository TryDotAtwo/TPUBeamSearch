"""Run source-pinned follow-up checks between cases on the existing TPU VM."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ID = 'ecd8fac3'
STAGED = Path('/tmp/tpu-beam-extra-' + ID)
WORK = Path('/opt/tpu-beam-run/work')
EXTRA = Path('/opt/tpu-beam-extra-' + ID)
RESULTS = Path('/opt/tpu-beam-run/results')
PYTHON = '/opt/tpu-beam-run/tpu-beam-venv/bin/python'
SUITE_MODULE = b'validation.tpu_v5e4_suite'
report_path = RESULTS / 'extra-dispatch.json'
report = {'status': 'preparing', 'events': [], 'source_sha256': {}}
suite_pid = None


def save():
    temporary = report_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temporary.replace(report_path)


def status(pid):
    try:
        lines = (Path('/proc') / str(pid) / 'status').read_text().splitlines()
        fields = dict(line.split(':', 1) for line in lines if ':' in line)
        return fields['State'].strip()[0], int(fields['PPid'].strip())
    except (FileNotFoundError, ProcessLookupError, KeyError):
        return None


def live_children(parent):
    found = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        state = status(int(proc.name))
        if state and state[1] == parent and state[0] != 'Z':
            found.append(int(proc.name))
    return found


def terminate(signum, frame):
    del frame
    raise RuntimeError(f'dispatch interrupted by signal {signum}')


def run_case(name, root, script, timeout):
    output = RESULTS / f'extra-{name}.json'
    log = RESULTS / f'extra-{name}.log'
    row = {'case': name, 'status': 'running'}
    report['events'].append(row)
    save()
    env = os.environ.copy()
    env.update(JAX_PLATFORMS='tpu', PYTHONUNBUFFERED='1', PYTHONPATH=str(root / 'src'))
    start = time.monotonic()
    with log.open('wb') as handle:
        try:
            proc = subprocess.run([PYTHON, '-u', str(root / 'validation' / script),
                                   '--output', str(output)], cwd=root, env=env,
                                  stdout=handle, stderr=subprocess.STDOUT, timeout=timeout)
            row.update(status='finished', exit_code=proc.returncode)
        except subprocess.TimeoutExpired:
            row.update(status='timeout', exit_code=None)
    row['seconds'] = time.monotonic() - start
    if output.exists():
        result = json.loads(output.read_text(encoding='utf-8'))
        row['evidence_status'] = result.get('status')
    save()


try:
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    manifest = json.loads((STAGED / 'manifest.json').read_text())
    for relative, expected in manifest.items():
        path = STAGED / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('staged file hash mismatch: ' + relative)
        report['source_sha256'][relative] = actual
    if EXTRA.exists():
        raise FileExistsError(EXTRA)
    shutil.copytree(WORK, EXTRA / 'baseline')
    shutil.copytree(WORK, EXTRA / 'patched')
    for relative in manifest:
        if relative == 'validation/tpu_v5e4_extra_dispatch.py':
            continue
        target = EXTRA / 'patched' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(STAGED / relative, target)
    shutil.copyfile(STAGED / 'validation/tpu_v5e4_folded_input_probe.py',
                    EXTRA / 'baseline/validation/tpu_v5e4_folded_input_probe.py')
    candidates = []
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit():
            try:
                args = (proc / 'cmdline').read_bytes().split(b'\0')
                if SUITE_MODULE in args:
                    candidates.append(int(proc.name))
            except (FileNotFoundError, ProcessLookupError):
                pass
    if len(candidates) > 1:
        raise RuntimeError('multiple suite processes; cannot safely pause')
    if candidates:
        suite_pid = candidates[0]
        os.kill(suite_pid, signal.SIGSTOP)
        report.update(status='waiting_for_current_case', paused_suite_pid=suite_pid)
        save()
        deadline = time.monotonic() + 1500
        while live_children(suite_pid):
            if time.monotonic() >= deadline:
                raise TimeoutError('current suite case did not finish after 25 minutes')
            time.sleep(3)
    report['status'] = 'running'
    save()
    run_case('folded-original', EXTRA / 'baseline', 'tpu_v5e4_folded_input_probe.py', 1200)
    run_case('folded-patched', EXTRA / 'patched', 'tpu_v5e4_folded_input_probe.py', 1200)
    run_case('multishard-pressure', EXTRA / 'patched', 'tpu_v5e4_multishard_pressure.py', 2400)
    run_case('wide-state-patched', EXTRA / 'patched', 'tpu_v5e4_wide_state_search.py', 2400)
    report['status'] = 'finished'
except BaseException:
    report.update(status='failed', traceback=traceback.format_exc())
finally:
    if suite_pid is not None:
        try:
            os.kill(suite_pid, signal.SIGCONT)
            report['suite_resumed'] = True
        except ProcessLookupError:
            report['suite_resumed'] = False
    save()
