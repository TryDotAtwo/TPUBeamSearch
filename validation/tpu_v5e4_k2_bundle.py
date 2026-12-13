"""Sequential, timeout-bounded K2 compiler probes with partial receipts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

MODES = ('projection', 'projection_tiled', 'compose', 'merge', 'k2_only', 'k1_k2',
         'k2_loop_tiled_r3', 'k1_k2_loop_tiled_r3')


def run_bundle(output, *, modes=MODES, timeout_seconds=120, runner=subprocess.run):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {'all_exact': False, 'cases': [],
              'scope': 'isolated compiler and byte checks; not a full search or performance test'}

    def save():
        temporary = output / 'isolation_bundle.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(output / 'isolation_bundle.json')

    save()
    for mode in modes:
        if mode not in MODES:
            raise ValueError('unknown K2 probe')
        folder = output / mode
        folder.mkdir(exist_ok=True)
        row = {'mode': mode, 'status': 'running', 'exact': False}
        report['cases'].append(row)
        save()
        try:
            with (folder / 'process.log').open('w', encoding='utf-8') as log:
                result = runner([sys.executable, '-m', 'validation.tpu_v5e4_k2_probe',
                                 '--mode', mode, '--output', str(folder)],
                                stdout=log, stderr=subprocess.STDOUT, check=False,
                                timeout=timeout_seconds)
            row.update(returncode=result.returncode, status='returned')
        except subprocess.TimeoutExpired:
            row['status'] = 'timeout'
        try:
            nested = json.loads((folder / 'probe.json').read_text(encoding='utf-8'))
            row['report'] = nested
            row['exact'] = (row.get('returncode') == 0 and nested.get('mode') == mode
                            and nested.get('exact') is True)
        except (OSError, ValueError, AttributeError) as error:
            row['report_error'] = str(error)
        save()
    report['all_exact'] = bool(report['cases']) and all(row['exact'] for row in report['cases'])
    save()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout-seconds', type=int, default=120)
    args = parser.parse_args()
    raise SystemExit(0 if run_bundle(args.output, timeout_seconds=args.timeout_seconds)['all_exact'] else 1)
