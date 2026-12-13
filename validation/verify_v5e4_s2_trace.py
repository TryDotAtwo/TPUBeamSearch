"""Verify frozen four-chip XLA ordering evidence for private S2 prefetch."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-f29b7e01'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-s2-search-package-f29b7e01.json').read_text())
archive = root / '.local/tpubeam-s2-search-f29b7e01.tar.gz'


def digest(path):
    value = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def checked(name):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    path = results / name
    assert digest(path) == item['sha256'], name
    return path


assert digest(archive) == package['archive_sha256']
with tarfile.open(archive, 'r:gz') as tar:
    for name, expected in package['files'].items():
        assert sha256(tar.extractfile(name).read()).hexdigest() == expected, name
assert set(checked('s2-search-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
assert checked('s2-prefetch-trace.exit').read_text().strip() == '0'
report = json.loads(checked('s2-prefetch-trace.json').read_text())
assert report['status'] == 'passed' and report['split_peer_s2_overlap']
assert report['parent_capacity_per_rank'] == 64 and report['rings_per_score_group'] == 1
assert report['runtime']['backend'] == 'tpu' and len(report['runtime']['devices']) == 4
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
for name, expected in report['source_sha256'].items():
    assert package['files'][name] == expected, name
profile = checked('s2-prefetch-profile-s2-prefetch-trace.tar.gz')
assert digest(profile) == report['runs']['scatter']['profile']['sha256']
analysis = json.loads((results / 's2-prefetch-trace-analysis.json').read_text())
assert analysis['profile_sha256'] == digest(profile)
assert analysis['analyzer_sha256'] == digest(root / 'validation/inspect_v5e4_s2_prefetch_trace.py')
assert analysis['status'] == 's2_hash_goal_between_start_and_wait_on_every_chip'
assert set(analysis['chips']) == {f'/device:TPU:{i}' for i in range(4)}
assert all(chip['paired_epochs'] >= 6 and chip['max_hash_goal_between_start_wait'] >= 1
           for chip in analysis['chips'].values())
receipt = {'status': 'passed', 'physical_chips': 4,
    'source_archive_sha256': package['archive_sha256'], 'profile_sha256': digest(profile),
    'trace_event_count': analysis['trace_event_count'],
    'max_s2_hash_ops_between_start_wait_per_chip': {
        chip: value['max_hash_goal_between_start_wait'] for chip, value in analysis['chips'].items()},
    'verifier_sha256': digest(Path(__file__)),
    'scope': 'XLA operation ordering on a small trace fixture; ICI DMA occupancy not measured'}
(results / 's2-prefetch-trace-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
