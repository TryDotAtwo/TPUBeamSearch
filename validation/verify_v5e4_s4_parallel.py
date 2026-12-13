"""Verify the standalone four-v5e independent-pair S4 probe."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile


root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-c17ea904'
manifest = json.loads((results / 's4-parallel-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-s4-parallel-package-c17ea904.json').read_text())
archive = root / '.local/tpubeam-s4-parallel-c17ea904.tar.gz'
digest = lambda data: sha256(data).hexdigest()


def read(name):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    data = (results / name).read_bytes()
    assert digest(data) == item['sha256'], name
    return data


assert digest(archive.read_bytes()) == package['archive_sha256']
with tarfile.open(archive, 'r:gz') as tar:
    for name, expected in package['files'].items():
        assert digest(tar.extractfile(name).read()) == expected, name
assert set(read('s4-parallel-source-check.log').decode().splitlines()) == {
    name + ': OK' for name in package['files']}
assert read('s4-parallel-stage').decode().strip() == 'complete'
assert read('s4-parallel.exit').decode().strip() == '0'
report = json.loads(read('s4-parallel.json'))
assert report['status'] == 'passed' and report['runtime']['backend'] == 'tpu'
assert {device['id'] for device in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(device['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for device in report['runtime']['devices'])
for name, value in report['source_sha256'].items():
    assert package['files'][name] == value, name
cases = report['cases']
assert [case['case'] for case in cases] == ['ready', 'fatal', 'counter_overflow', 'all_empty']
for case in cases:
    expected = [1, 1, 1, 1] if case['case'] in ('fatal', 'counter_overflow') else [0, 0, 0, 0]
    assert case['errors'] == expected
    assert case['input_sha256'] and case['output_sha256']
receipt = {'status': 'passed', 'physical_chips': 4, 'physical_shards_per_rank': 2,
    'cases': [case['case'] for case in cases], 'all_output_arrays_equal_to_serial': True,
    'source_archive_sha256': package['archive_sha256'], 'verifier_sha256': digest(Path(__file__).read_bytes()),
    'scope': 'isolated S4 service on TPU; no search integration, speed or CUDA parity'}
(results / 's4-parallel-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
