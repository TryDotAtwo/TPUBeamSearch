"""Verify the frozen four-chip split-local fixtures and their receipts."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile


root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-c17ea904'
manifest = json.loads((results / 'split-local-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-split-local-package-c17ea904.json').read_text())
archive = root / '.local/tpubeam-split-local-c17ea904.tar.gz'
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
assert set(read('split-local-source-check.log').decode().splitlines()) == {
    name + ': OK' for name in package['files']}
assert read('split-local-stage').decode().strip() == 'complete'
reports = {}
for kind in ('collect', 'pressure', 'denied'):
    for index in (0, 1):
        label = f'split-local-{kind}-{index}'
        assert read(label + '.exit').decode().strip() == '0', label
        report = json.loads(read(label + '.json'))
        assert report['status'] == 'passed' and report['split_local_mode'] == kind
        assert report['split_local_overlap'] is bool(index)
        assert report['split_local_wrapper_sha256'] == package['files']['validation/tpu_v5e4_split_local_probe.py']
        assert report['runtime']['backend'] == 'tpu'
        assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
        assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
        for name, expected in report['source_sha256'].items():
            assert package['files'][name] == expected, name
        reports[kind, index] = report

collect = [reports['collect', i] for i in (0, 1)]
for report in collect:
    assert report['s2_overlap'] and report['candidate_slots'] == 262144
    assert report['oracle_unique_states'] == report['replayed_winners'] == 262138
    assert report['depth'] == 2 and report['collection_status'] == 'window_reached'
for key in ('source_sha256', 'parents_sha256', 'generators_sha256', 'goal_sha256',
            'final_counts', 'frontier_sha256', 'history_sha256', 'solutions'):
    assert collect[0][key] == collect[1][key], key

pressure = [reports['pressure', i] for i in (0, 1)]
for report in pressure:
    assert report['parent_capacity_per_rank'] == 65536 and report['candidate_batch'] == 32
    assert report['bank_capacity'] == 2048 and report['beam_width'] == 1024
    assert report['prepared_tie_boundary']['equal_total'] == 2185
    assert [x['case'] for x in report['events']] == [
        'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
    assert min(report['events'][0]['pressure_updates_per_rank']) >= 1
assert pressure[0]['source_sha256'] == pressure[1]['source_sha256']
for first, second in zip(pressure[0]['events'], pressure[1]['events'], strict=True):
    assert {k: v for k, v in first.items() if k != 'seconds'} == {
        k: v for k, v in second.items() if k != 'seconds'}, first['case']

denied = [reports['denied', i] for i in (0, 1)]
for report in denied:
    assert report['split_peer_s2_overlap'] and report['candidate_slots'] == 524288
    assert report['prepared_tie_boundary']['equal_total'] == 18975
    assert min(report['pressure_updates_per_rank']) >= 1
for key in ('source_sha256', 'initial_input_sha256', 'prepared_tie_boundary'):
    assert denied[0][key] == denied[1][key], key

receipt = {'status': 'passed', 'physical_chips': 4, 'candidate_slots': 262144,
    'replayed_winners_in_each_run': 262138, 'identical_frontiers_histories_solutions': True,
    'pressure_candidate_slots': 524288, 'accepted_cutoff_ties': 2185,
    'rejected_cutoff_ties': 18975, 'source_archive_sha256': package['archive_sha256'],
    'verifier_sha256': digest(Path(__file__).read_bytes()),
    'scope': 'TPU split-local correctness; not native CUDA or ICI-engine timing'}
(results / 'split-local-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
