"""Verify source, trained measurements and complete-search receipts."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile


root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-c17ea904'
manifest = json.loads((results / 'split-local-perf-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-split-local-perf-package-c17ea904.json').read_text())
previous = json.loads((results / 'split-local-verified.json').read_text())
archive = root / '.local/tpubeam-split-local-perf-c17ea904.tar.gz'
digest = lambda data: sha256(data).hexdigest()


def read(name):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    data = (results / name).read_bytes()
    assert digest(data) == item['sha256'], name
    return data


assert previous['status'] == 'passed' and previous['source_archive_sha256'] == package['parent_archive_sha256']
assert digest(archive.read_bytes()) == package['archive_sha256']
with tarfile.open(archive, 'r:gz') as tar:
    for name, expected in package['files'].items():
        assert digest(tar.extractfile(name).read()) == expected, name
assert set(read('split-local-perf-source-check.log').decode().splitlines()) == {
    name + ': OK' for name in package['files']}
assert read('split-local-perf-stage').decode().strip() == 'complete'
for label in ('split-local-benchmark-0', 'split-local-benchmark-1',
              'split-local-search-0', 'split-local-search-1', 'split-local-perf-compare'):
    assert read(label + '.exit').decode().strip() == '0', label
benchmark = [json.loads(read(f'split-local-benchmark-{i}.json')) for i in (0, 1)]
for index, report in enumerate(benchmark):
    assert report['status'] == 'passed' and report['split_local_overlap'] is bool(index)
    assert report['split_local_perf_mode'] == 'benchmark' and report['split_peer_s2_overlap']
    assert report['split_local_perf_wrapper_sha256'] == package['files']['validation/tpu_v5e4_split_local_perf.py']
    assert report['candidate_slots'] == 393216 and report['parent_capacity_per_rank'] == 4096
    assert report['runtime']['backend'] == 'tpu'
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
    for name, expected in report['source_sha256'].items():
        assert package['files'][name] == expected, name
    sample = report['runs']['scatter']
    assert sample['warmup_runs'] == 1 and len(sample['timed_seconds']) == 3
    assert sample['median_seconds'] == statistics.median(sample['timed_seconds'])
    assert sample['parent_history_replay_winners'] == 16384
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256', 'source_sha256'):
    assert benchmark[0][key] == benchmark[1][key], key
old, new = [report['runs']['scatter'] for report in benchmark]
assert old['all_array_fingerprints'] == new['all_array_fingerprints']
search = [json.loads(read(f'split-local-search-{i}.json')) for i in (0, 1)]
for index, report in enumerate(search):
    assert report['experimental_overlap_local_transport'] is bool(index)
    assert report['experimental_split_peer_s2_overlap'] and report['status'] == 'solved'
    assert report['replay_verified'] and report['graph_sha256'] == benchmark[index]['graph_sha256']
assert {k: v for k, v in search[0].items() if k != 'experimental_overlap_local_transport'} == {
    k: v for k, v in search[1].items() if k != 'experimental_overlap_local_transport'}
remote = json.loads(read('split-local-performance-comparison.json'))
assert remote['status'] == 'passed' and remote['solutions_independently_replayed'] == 2
assert remote['verifier_sha256'] == package['files']['validation/tpu_v5e4_split_local_perf_compare.py']
assert remote['baseline_median_seconds'] == old['median_seconds']
assert remote['split_local_median_seconds'] == new['median_seconds']
receipt = {'status': 'passed', 'physical_chips': 4, 'trained_candidates_per_depth': 393216,
    'replayed_winner_histories_each': 16384, 'returned_arrays_equal': len(old['all_array_fingerprints']),
    'search_solution_depth': search[0]['depth'], 'baseline_median_seconds': old['median_seconds'],
    'split_local_median_seconds': new['median_seconds'], 'search_reports_equal': True,
    'source_archive_sha256': package['archive_sha256'], 'verifier_sha256': digest(Path(__file__).read_bytes()),
    'scope': 'one trained TPU depth and one full search, not CUDA or DMA-engine timing'}
(results / 'split-local-perf-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
