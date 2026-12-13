"""Verify source and four-v5e asymmetric tiled peer-transfer results."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
base = json.loads((root / 'test_results/v5e4-flex-package-74ac03d1.json').read_text())
integrated = json.loads((root / 'test_results/v5e4-integrated-overlap-package-74ac03d1.json').read_text())
package = json.loads((root / 'test_results/v5e4-split-peer-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
for name in ('split-peer-stage', 'split-peer.exit', 'split-peer-source-check.log', 'split-peer.json'):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
assert (results / 'split-peer-stage').read_text().strip() == 'complete'
assert (results / 'split-peer.exit').read_text().strip() == '0'
archive_path = root / '.local/tpubeam-split-peer-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / 'split-peer-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name
report = json.loads((results / 'split-peer.json').read_text())
assert report['status'] == 'passed' and (report['ranks'], report['epochs'], report['capacity']) == (4, 3, 4096)
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
sources = base['files'] | integrated['files'] | package['files']
for name, digest in report['source_sha256'].items():
    assert sources[name] == digest, name
cases = report['cases']
assert [case['name'] for case in cases] == ['all_empty', 'all_full', 'asymmetric_boundaries'] + [
    f'random_{i:02d}' for i in range(12)]
assert all(case['wire_matches_numpy'] and case['matches_existing_tiled'] and case['work_matches_numpy']
           and len(case['snapshot_sha256']) == 64 for case in cases)
assert all(value == 0 for row in cases[0]['counts'] for value in row)
assert all(value == 4096 for row in cases[1]['counts'] for value in row)
assert {0, 1, 127, 128, 129, 4095, 4096}.issubset(
    {value for row in cases[2]['counts'] for value in row})
for label in ('existing_tiled', 'split_peer'):
    run = report['runs'][label]
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 7
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
receipt = {'status': 'verified', 'physical_chips': 4, 'peer_epochs': 3,
           'capacity_records': 4096, 'cases': len(cases),
           'numpy_and_existing_tiled_match': True,
           'scope': 'isolated preflighted peer exchange with private futures',
           'limits': 'caller must validate matched counts and own buffers; not integrated S3, '
                     'slot reuse, pressure handling, or complete beam execution',
           'timing_limit': 'seven timings of one full fixed-size synthetic case',
           'median_seconds': {label: report['runs'][label]['median_seconds']
                              for label in ('existing_tiled', 'split_peer')},
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'split-peer-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
