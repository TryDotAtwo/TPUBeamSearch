"""Independently verify source and downloaded four-v5e collect receipts."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile


root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-c17ea904'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-flex-package-c17ea904.json').read_text())
archive = root / '.local/tpubeam-flex-c17ea904.tar.gz'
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
assert set(read('overlay-source-check.log').decode().splitlines()) == {
    name + ': OK' for name in package['files']}
assert read('stage').decode().strip() == 'complete'
assert read('bootstrap-exit-code').decode().strip() == '0'
assert read('supervisor-exit-code').decode().strip() == '0'
for label in ('collect-s2-0', 'collect-s2-1', 'collect-denied-0', 'collect-denied-1', 'collect-compare'):
    assert read(label + '.exit').decode().strip() == '0', label
collect = [json.loads(read(f'collect-s2-{i}.json')) for i in (0, 1)]
denied = [json.loads(read(f'collect-denied-{i}.json')) for i in (0, 1)]
for index, report in enumerate(collect):
    assert report['status'] == 'passed' and report['s2_overlap'] is bool(index)
    assert report['candidate_slots'] == 262144 and report['oracle_unique_states'] == 262138
    assert report['replayed_winners'] == 262138 and report['depth'] == 2
    assert report['collection_status'] == 'window_reached'
    assert report['parents_sha256'] == '6a3fb7345e17ca126be245ad755707117e39b3743a6eec8bfb40bda67bf00217'
    assert report['runtime']['backend'] == 'tpu'
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
    for name, expected in report['source_sha256'].items():
        assert package['files'][name] == expected, name
for key in ('source_sha256', 'parents_sha256', 'generators_sha256', 'goal_sha256',
            'final_counts', 'frontier_sha256', 'history_sha256', 'solutions'):
    assert collect[0][key] == collect[1][key], key
for index, report in enumerate(denied):
    assert report['status'] == 'passed' and report['solution_mode'] == 'collect'
    assert report['split_peer_s2_overlap'] is bool(index)
    assert report['candidate_slots'] == 524288 and report['bank_capacity'] == 2048
    assert report['prepared_tie_boundary']['equal_total'] == 18975
    assert min(report['pressure_updates_per_rank']) >= 1
    assert report['runtime']['backend'] == 'tpu'
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert report['collect_wrapper_sha256'] == package['files']['validation/tpu_v5e4_collect_s2_denied.py']
    for name, expected in report['source_sha256'].items():
        assert package['files'][name] == expected, name
for key in ('source_sha256', 'initial_input_sha256', 'prepared_tie_boundary'):
    assert denied[0][key] == denied[1][key], key
remote = json.loads(read('collect-s2-comparison.json'))
assert remote['status'] == 'passed'
assert remote['verifier_sha256'] == package['files']['validation/tpu_v5e4_collect_s2_compare.py']
receipt = {'status': 'passed', 'physical_chips': 4, 'candidate_slots': 262144,
    'replayed_winners_in_each_run': 262138, 'identical_frontiers_histories_solutions': True,
    'pressure_candidate_slots': 524288, 'cutoff_ties': 18975,
    'source_archive_sha256': package['archive_sha256'], 'verifier_sha256': digest(Path(__file__)),
    'scope': 'TPU collect mode on/off; coordinated pressure failure, not CUDA or DMA timing'}
(results / 'collect-s2-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
