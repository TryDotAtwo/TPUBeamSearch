"""Verify frozen four-chip S2/peer-prefetch depth and pressure evidence."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-f29b7e01'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-s2-prefetch-package-f29b7e01.json').read_text())
archive = root / '.local/tpubeam-s2-prefetch-f29b7e01.tar.gz'
digest = lambda path: sha256(path.read_bytes()).hexdigest()


def read(name):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    data = (results / name).read_bytes()
    assert sha256(data).hexdigest() == item['sha256'], name
    return data


assert digest(archive) == package['archive_sha256']
with tarfile.open(archive, 'r:gz') as tar:
    for name, expected in package['files'].items():
        assert sha256(tar.extractfile(name).read()).hexdigest() == expected, name
assert set(read('s2-prefetch-source-check.log').decode().splitlines()) == {
    name + ': OK' for name in package['files']}
assert read('s2-prefetch-stage').decode().strip() == 'complete'
for label in ('trained-0', 'trained-1', 'pressure-0', 'pressure-1', 'compare'):
    assert read(f's2-prefetch-{label}.exit').decode().strip() == '0', label
trained = [json.loads(read(f's2-prefetch-trained-{i}.json')) for i in (0, 1)]
pressure = [json.loads(read(f's2-prefetch-pressure-{i}.json')) for i in (0, 1)]
for index, report in enumerate(trained):
    assert report['status'] == 'passed' and report['split_peer_score_overlap']
    assert report['split_peer_s2_overlap'] is bool(index)
    assert report['candidate_slots'] == 393216 and report['parent_capacity_per_rank'] == 4096
    assert report['runtime']['backend'] == 'tpu'
    assert len(report['runtime']['devices']) == 4
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
    for name, expected in report['source_sha256'].items():
        assert package['files'][name] == expected, name
    run = report['runs']['scatter']
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 3
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert run['parent_history_replay_winners'] == 16384
for key in ('source_sha256', 'input_parents_sha256', 'graph_sha256', 'weights_sha256'):
    assert trained[0][key] == trained[1][key], key
before, after = [report['runs']['scatter'] for report in trained]
assert len(before['all_array_fingerprints']) == 27
assert before['all_array_fingerprints'] == after['all_array_fingerprints']
for index, report in enumerate(pressure):
    assert report['status'] == 'passed' and report['split_peer_s2_overlap'] is bool(index)
    assert report['parent_capacity_per_rank'] == 65536 and report['beam_width'] == 1024
    assert report['runtime']['backend'] == 'tpu'
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert report['wrapper_sha256'] == package['files']['validation/tpu_v5e4_s2_prefetch_pressure.py']
    for name, expected in report['source_sha256'].items():
        assert package['files'][name] == expected, name
    assert report['prepared_tie_boundary']['equal_total'] == 2185
    assert min(report['events'][0]['pressure_updates_per_rank']) >= 1
    assert [event['case'] for event in report['events']] == [
        'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
for key in ('source_sha256', 'wrapper_sha256', 'initial_input_sha256', 'prepared_tie_boundary'):
    assert pressure[0][key] == pressure[1][key], key
for first, second in zip(pressure[0]['events'], pressure[1]['events'], strict=True):
    assert {k: v for k, v in first.items() if k != 'seconds'} == {
        k: v for k, v in second.items() if k != 'seconds'}
remote = json.loads(read('s2-prefetch-comparison.json'))
assert remote['status'] == 'passed' and remote['returned_arrays_equal'] == 27
assert remote['verifier_sha256'] == package['files']['validation/tpu_v5e4_s2_prefetch_compare.py']
receipt = {'status': 'passed', 'physical_chips': 4, 'source_archive_sha256': package['archive_sha256'],
    'trained_live_candidates': 393216, 'returned_arrays_equal': 27,
    'replayed_winner_histories_each': 16384, 'pressure_candidate_slots': 524288,
    'pressure_events_equal': True, 'baseline_median_seconds': before['median_seconds'],
    'prefetch_median_seconds': after['median_seconds'],
    'verifier_sha256': digest(Path(__file__)),
    'scope': 'single trained depth and pressure fixture; not a complete search or engine overlap trace'}
(results / 's2-prefetch-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
