"""Verify the opt-in split-peer S3 path on four physical v5e chips."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
base = json.loads((root / 'test_results/v5e4-flex-package-74ac03d1.json').read_text())
previous = json.loads((root / 'test_results/v5e4-integrated-overlap-package-74ac03d1.json').read_text())
package = json.loads((root / 'test_results/v5e4-split-integration-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
required = ['split-integration-stage', 'split-integration-source-check.log',
            'split-integration-comparison.json', 'histogram-reuse-trained.json']
for label in ('before', 'after', 'pressure', 'trained'):
    required.extend((f'split-integration-{label}.json', f'split-integration-{label}.exit'))
required.append('split-integration-compare.exit')
for name in required:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
    if name.endswith('.exit'):
        assert (results / name).read_text().strip() == '0', name
assert (results / 'split-integration-stage').read_text().strip() == 'complete'
archive_path = root / '.local/tpubeam-split-integration-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / 'split-integration-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name
sources = base['files'] | previous['files'] | package['files']
reports = [json.loads((results / f'split-integration-{label}.json').read_text())
           for label in ('before', 'after')]
for index, report in enumerate(reports):
    assert report['status'] == 'passed' and report['candidate_slots'] == 393216
    assert report['split_peer_transport'] is bool(index)
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
    for name, digest in report['source_sha256'].items():
        assert sources[name] == digest, name
    run = report['runs']['scatter']
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 3
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert run['parent_history_replay_winners'] == 16384
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256', 'source_sha256'):
    assert reports[0][key] == reports[1][key], key
old, new = (report['runs']['scatter'] for report in reports)
assert len(old['all_array_fingerprints']) == 27
assert old['all_array_fingerprints'] == new['all_array_fingerprints']
pressure = json.loads((results / 'split-integration-pressure.json').read_text())
assert pressure['status'] == 'passed' and pressure['ranks'] == 4
assert {d['id'] for d in pressure['runtime']['devices']} == {0, 1, 2, 3}
assert pressure['parent_capacity_per_rank'] == 65536 and pressure['candidate_batch'] == 32
assert pressure['saturated_scores'] and pressure['tied_winner_scores']
assert [event['case'] for event in pressure['events']] == [
    'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
assert min(pressure['events'][0]['pressure_updates_per_rank']) >= 1
assert pressure['events'][0]['tie_boundary']['equal_kept'] > 0
for name, digest in pressure['source_sha256'].items():
    assert sources[name] == digest, name
trained = json.loads((results / 'split-integration-trained.json').read_text())
reference = json.loads((results / 'histogram-reuse-trained.json').read_text())
assert trained.pop('experimental_overlap_local_transport') is False
assert trained.pop('experimental_split_peer_transport') is True
assert trained == reference
assert json.loads((results / 'histogram-suite-verified.json').read_text())['independent_solution_replay']
comparison = json.loads((results / 'split-integration-comparison.json').read_text())
assert comparison['status'] == 'passed' and comparison['returned_array_count'] == 27
assert comparison['all_returned_array_fingerprints_equal'] and comparison['trained_search_identical_except_option']
assert comparison['median_seconds_before'] == old['median_seconds']
assert comparison['median_seconds_after'] == new['median_seconds']
receipt = {'status': 'verified', 'scope': 'sequential split-peer S3 in pressure, depth and search',
           'physical_chips': 4, 'pressure_candidate_slots': 524288,
           'depth_candidate_slots': 393216, 'equal_array_fingerprints': 27,
           'winner_histories_replayed_each': 16384, 'search_depth': 20,
           'median_seconds_before': old['median_seconds'], 'median_seconds_after': new['median_seconds'],
           'architecture_limit': 'the split start/wait path is sequential and is not an S1/S3 pipeline',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'split-integration-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
