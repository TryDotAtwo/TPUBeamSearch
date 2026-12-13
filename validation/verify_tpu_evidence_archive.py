"""Verify reported source hashes against a downloaded physical-run archive."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path, help='extracted evidence directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extra', action='append', type=Path, default=[],
                        help='additional source snapshot file or directory')
    args = parser.parse_args()
    files = [p for p in args.archive.rglob('*') if p.is_file()]
    for extra in args.extra:
        if extra.is_file():
            files.append(extra)
        elif extra.is_dir():
            files.extend(p for p in extra.rglob('*') if p.is_file())
        else:
            raise ValueError('source snapshot does not exist: ' + str(extra))
    by_hash = {}
    for path in files:
        try:
            label = str(path.relative_to(args.archive))
        except ValueError:
            label = str(path)
        by_hash.setdefault(sha256(path.read_bytes()).hexdigest(), []).append(label)
    results = {}
    for path in sorted((args.archive / 'results').glob('*.json')):
        try:
            report = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, UnicodeError):
            continue
        bindings = report.get('source_sha256', {})
        if not isinstance(bindings, dict) or not bindings:
            continue
        missing = {name: digest for name, digest in bindings.items() if digest not in by_hash}
        alternate = {}
        for name, digest in bindings.items():
            expected = args.archive / 'work' / name
            if expected.is_file() and sha256(expected.read_bytes()).hexdigest() == digest:
                continue
            if digest in by_hash:
                alternate[name] = by_hash[digest]
        results[path.name] = {'status': report.get('status'), 'bindings': len(bindings),
                              'missing': missing, 'matched_alternate_snapshot': alternate}
    failed = {name: value['missing'] for name, value in results.items() if value['missing']}
    summary = {'status': 'failed' if failed else 'passed', 'reports': results}
    args.output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': summary['status'], 'reports': len(results), 'missing': failed}))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
