"""Verify the frozen four-v5e solved-record readback experiment."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
package = json.loads((root / 'test_results/v5e4-solved-readback-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
names = ('solved-readback-stage', 'solved-readback-probe.json', 'solved-readback-trained.json',
         'solved-readback-source-check.log', 'solved-readback.exit', 'hist-trained.json',
         'histogram-suite-verified.json')
for name in names[:-1]:
    entry = manifest[name]
    assert entry['status'] == 'downloaded' and entry['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == entry['sha256'], name
assert (results / 'solved-readback-stage').read_text().strip() == 'complete'
assert (results / 'solved-readback.exit').read_text().strip() == '0'
archive_path = root / '.local/tpubeam-solved-readback-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / 'solved-readback-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name
report = json.loads((results / 'solved-readback-probe.json').read_text())
assert report['status'] == 'passed' and report['result_identical_to_reference'] is True
devices = report['runtime']['devices']
assert len(devices) == 4 and {device['id'] for device in devices} == {0, 1, 2, 3}
assert all(device['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for device in devices)
assert len(report['controls']) == 20
assert all(counts == [0, 0, 0, 0] for counts in report['controls'][:-1])
assert report['controls'][-1] == [0, 1, 0, 1]
assert report['solved_readbacks'] == [{'arrays': 1, 'latest_attempted_counts': [0, 1, 0, 1]}]
for name, digest in report['source_sha256'].items():
    matches = [sha for path, sha in package['files'].items() if Path(path).name == name]
    assert matches == [digest], name
assert (results / 'solved-readback-trained.json').read_bytes() == (results / 'hist-trained.json').read_bytes()
assert report['search_sha256'] == report['reference_sha256'] == manifest['hist-trained.json']['sha256']
prior = json.loads((results / 'histogram-suite-verified.json').read_text())
assert prior['status'] == 'verified'
receipt = {'status': 'verified', 'scope': report['scope'], 'physical_chips': 4,
           'depths': len(report['controls']), 'empty_depths': 19, 'solved_array_readbacks': 1,
           'search_sha256': report['search_sha256'], 'package_sha256': package['archive_sha256'],
           'limit': 'audits explicit jax.device_get calls; not a complete hardware-bus trace',
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'solved-readback-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
