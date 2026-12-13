"""Verify source pins in the retained v5e-4 wide-search evidence."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
base = ROOT / 'test_results/v5e4-wide-20261114'
evidence = base / 'evidence'
with tarfile.open(base / 'input-bundle.tar.gz', 'r:gz') as archive:
    manifest = archive.extractfile('SHA256SUMS').read().decode('utf-8')
    entries = [line.split('  ', 1) for line in manifest.splitlines()]
    checked = {}
    for digest, name in entries:
        actual = sha256(archive.extractfile(name).read()).hexdigest()
        if actual != digest:
            raise ValueError('input bundle hash mismatch: ' + name)
        checked[name] = actual

reports = {}
for name, validator in [('wide-search', 'tpu_v5e4_wide_search.py'),
                        ('wide-8192', 'tpu_v5e4_wide_8192.py'),
                        ('wide-32768', 'tpu_v5e4_wide_32768.py')]:
    report = json.loads((evidence / 'results' / (name + '.json')).read_text(encoding='utf-8'))
    mismatches = []
    for path, expected in report['source_sha256'].items():
        if path.startswith('src/') or path == 'validation/tpu_v5e4_wide_search.py':
            actual = checked.get(path)
        elif path == 'validation/' + validator:
            actual = sha256((evidence / 'work/validation' / validator).read_bytes()).hexdigest()
        else:
            actual = None
        if actual != expected:
            mismatches.append(path)
    if mismatches:
        raise ValueError(name + ' source mismatches: ' + ', '.join(mismatches))
    reports[name] = {'status': report['status'], 'sources_checked': len(report['source_sha256'])}

result = {'input_entries_verified': len(checked), 'reports': reports,
          'bundle_sha256': sha256((base / 'input-bundle.tar.gz').read_bytes()).hexdigest(),
          'evidence_sha256': sha256((base / 'tpu-wide-evidence.tar.gz').read_bytes()).hexdigest()}
(base / 'source-manifest-check.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2))
