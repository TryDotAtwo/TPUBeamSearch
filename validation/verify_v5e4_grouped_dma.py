"""Verify source-pinned four-chip final-parent DMA component evidence."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-f29b7e01'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-grouped-dma-package-f29b7e01.json').read_text())
archive = root / '.local/tpubeam-grouped-dma-f29b7e01.tar.gz'


def verified_file(name):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    data = (results / name).read_bytes()
    assert sha256(data).hexdigest() == item['sha256'], name
    return data


assert sha256(archive.read_bytes()).hexdigest() == package['archive_sha256']
with tarfile.open(archive, 'r:gz') as tar:
    for name, digest in package['files'].items():
        assert sha256(tar.extractfile(name).read()).hexdigest() == digest, name
assert set(verified_file('grouped-dma-source-check.log').decode().splitlines()) == {
    name + ': OK' for name in package['files']}
assert verified_file('grouped-dma-probe.exit').decode().strip() == '0'
report = json.loads(verified_file('grouped-dma-probe.json'))
assert report['status'] == 'passed' and report['group_size'] == 8
assert report['request_capacity_per_rank'] == 512 and report['parent_capacity_per_rank'] == 4096
assert report['runtime']['backend'] == 'tpu'
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert len(report['runtime']['devices']) == 4
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
for name, digest in report['source_sha256'].items():
    assert package['files'][name] == digest, name
old, new = (report['runs'][key] for key in ('current', 'grouped'))
assert old['cases'] == new['cases']
assert [case['case'] for case in old['cases']] == ['full', 'asymmetric', 'invalid', 'boundaries']
for run in (old, new):
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 7
    assert statistics.median(run['timed_seconds']) == run['median_seconds']
receipt = {'status': 'passed', 'physical_chips': 4,
    'archive_sha256': package['archive_sha256'], 'case_outputs_equal': True,
    'independent_host_oracle_each_case': True,
    'requests_per_rank': 512, 'group_size': 8,
    'baseline_median_seconds': old['median_seconds'],
    'grouped_median_seconds': new['median_seconds'],
    'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
    'scope': 'single materialization component, no full-search or DMA occupancy claim'}
(results / 'grouped-dma-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
