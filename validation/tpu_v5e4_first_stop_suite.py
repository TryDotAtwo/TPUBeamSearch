"""Run large first-stop and solved-capacity gates on one TPU host."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    'asymmetric': ('tpu_v5e4_first_stop.py', '--scenario', 'asymmetric', '--parents-per-rank', '4096',
                   '--auto-geometry'),
    'flood': ('tpu_v5e4_first_stop.py', '--scenario', 'flood', '--parents-per-rank', '4096'),
    'collect_overflow': ('tpu_v5e4_solved_capacity.py', '--parents-per-rank', '256',
                         '--solved-capacity', '128', '--expect-overflow'),
    'collect_384': ('tpu_v5e4_solved_capacity.py', '--parents-per-rank', '256',
                    '--solved-capacity', '384'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', choices=tuple(CASES), nargs='+', default=list(CASES))
    parser.add_argument('--case-timeout', type=int, default=300)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.case_timeout < 1 or len(set(args.only)) != len(args.only):
        raise ValueError('case timeout and case selection must be valid')
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / 'first-stop-suite.json'
    if summary_path.exists():
        raise FileExistsError('use a fresh result directory')
    tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve(),
        ROOT / 'validation/tpu_v5e4_first_stop.py', ROOT / 'validation/tpu_v5e4_solved_capacity.py']
    summary = {'status': 'prepared', 'cases': [], 'selection': args.only,
        'case_timeout_seconds': args.case_timeout,
        'scope': 'plan only until each physical case passes',
        'source_sha256': {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                          for path in tracked}}

    def save():
        temp = summary_path.with_suffix('.tmp')
        temp.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        temp.replace(summary_path)

    save()
    if args.prepare_only:
        return
    summary['status'] = 'running'
    save()
    for name in args.only:
        entry = {'name': name, 'status': 'running'}
        summary['cases'].append(entry)
        save()
        script, *options = CASES[name]
        result_path = args.output / (name + '.json')
        logfile = args.output / (name + '.log')
        started = time.monotonic()
        with logfile.open('w', encoding='utf-8') as output:
            try:
                result = subprocess.run([sys.executable, '-u', str(ROOT / 'validation' / script),
                    '--output', str(result_path), *options], cwd=ROOT, stdout=output,
                    stderr=subprocess.STDOUT, timeout=args.case_timeout, check=False)
                entry['returncode'] = result.returncode
                entry['status'] = 'passed' if result.returncode == 0 else 'failed'
            except subprocess.TimeoutExpired:
                entry.update(status='timeout', returncode=None)
        entry['seconds'] = time.monotonic() - started
        if result_path.is_file():
            try:
                payload = json.loads(result_path.read_text(encoding='utf-8'))
                entry['reported_status'] = payload.get('status')
                if payload.get('status') != 'passed':
                    entry['status'] = 'failed'
            except (OSError, ValueError):
                entry['status'] = 'failed'
        else:
            entry['status'] = 'failed' if entry['status'] != 'timeout' else 'timeout'
        save()
    summary.update(status='finished', all_passed=all(x['status'] == 'passed' for x in summary['cases']),
                   scope='independent case results on one four-v5e host')
    save()
    if not summary['all_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
