"""Verify source-bound four-chip pressure, trained-depth and search receipts."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
package = json.loads((root / 'test_results/v5e4-flex-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
required = ('stage', 'bootstrap-exit-code', 'supervisor-exit-code', 'overlay-source-check.log',
            'hist-pressure-large.json', 'hist-pressure-large.exit', 'histogram-depth-benchmark.json',
            'histogram-depth-benchmark.exit', 'hist-trained.json', 'hist-trained.exit',
            'hist-trained-verify.exit', 'hist-trained-verified.json')
for name in required:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
assert (results / 'stage').read_text().strip() == 'complete'
for name in required:
    if name.endswith('exit-code') or name.endswith('.exit'):
        assert (results / name).read_text().strip() == '0', name
archive_path = root / '.local/tpubeam-flex-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / 'overlay-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, expected in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == expected, name
    ring_source = archive.extractfile('validation/tpu_v5e4_histogram_ring.py').read().decode()
    assert 'experimental_scatter_histogram=True' in ring_source
    reference = json.load(archive.extractfile('test_results/v5e4-flex-d3845e29/prefetch-trained.json'))

pressure = json.loads((results / 'hist-pressure-large.json').read_text())
depth = json.loads((results / 'histogram-depth-benchmark.json').read_text())
for report in (pressure, depth):
    assert report['status'] == 'passed'
    devices = report['runtime']['devices']
    assert len(devices) == 4 and {d['id'] for d in devices} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
    for name, digest in report['source_sha256'].items():
        assert package['files'][name] == digest, name
assert (pressure['parent_capacity_per_rank'], pressure['ranks'], pressure['candidate_batch']) == (65536, 4, 32)
assert pressure['saturated_scores'] and pressure['tied_winner_scores']
assert [event['case'] for event in pressure['events']] == [
    'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
first = pressure['events'][0]
assert min(first['pressure_updates_per_rank']) >= 1 and first['winners'] == 1024
assert first['tie_boundary']['equal_kept'] > 0
assert depth['candidate_slots'] == 393216 and depth['results_identical_all_returned_arrays']
for run in depth['runs'].values():
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 3
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert run['parent_history_replay_winners'] == 16384

trained = json.loads((results / 'hist-trained.json').read_text())
proof = json.loads((results / 'hist-trained-verified.json').read_text())
assert trained['experimental_scatter_histogram'] is True
assert {k: v for k, v in trained.items() if k != 'experimental_scatter_histogram'} == reference
assert proof['status'] == 'verified' and proof['solution_independently_replayed']
assert proof['actual_sha256'] == sha256((results / 'hist-trained.json').read_bytes()).hexdigest()
assert proof['reference_sha256'] == package['files']['test_results/v5e4-flex-d3845e29/prefetch-trained.json']
assert proof['verifier_sha256'] == package['files']['validation/verify_v5e4_histogram_training.py']
with tarfile.open(root / '.local/megaminx-native-20261114.tar.gz', 'r:gz') as archive:
    graph_bytes = archive.extractfile('puzzle_info.json').read()
assert sha256(graph_bytes).hexdigest() == trained['graph_sha256'] == proof['graph_sha256']
graph = json.loads(graph_bytes)
names = list(graph['generators'])
permutations = list(graph['generators'].values())
state = list(graph['central_state'])
for name in trained['scramble']:
    state = [state[i] for i in permutations[names.index(name)]]
for index in trained['solution_indices']:
    state = [state[i] for i in permutations[index]]
assert state == graph['central_state'] and trained['depth'] == 20
medians = {name: run['median_seconds'] for name, run in depth['runs'].items()}
receipt = {'status': 'verified', 'scope': 'four-v5e pressure, one trained depth, and one complete search',
           'physical_chips': 4, 'pressure_candidate_slots': 524288,
           'depth_candidate_slots': depth['candidate_slots'], 'solution_depth': trained['depth'],
           'independent_solution_replay': True, 'median_seconds': medians,
           'depth_speedup': medians['baseline'] / medians['scatter'],
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'histogram-suite-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
