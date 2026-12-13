"""Verify frozen four-chip oversubscribed-pressure failure evidence."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-f29b7e01'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-s2-denied-package-f29b7e01.json').read_text())
archive = root / '.local/tpubeam-s2-denied-f29b7e01.tar.gz'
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
assert set(read('s2-denied-source-check.log').decode().splitlines()) == {
    name + ': OK' for name in package['files']}
assert read('s2-denied-stage').decode().strip() == 'complete'
for label in ('0', '1', 'compare'):
    assert read(f's2-denied-{label}.exit').decode().strip() == '0', label
reports = [json.loads(read(f's2-denied-{i}.json')) for i in (0, 1)]
for index, report in enumerate(reports):
    assert report['status'] == 'passed' and report['split_peer_s2_overlap'] is bool(index)
    assert report['runtime']['backend'] == 'tpu' and len(report['runtime']['devices']) == 4
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
    assert report['candidate_slots'] == 524288 and report['bank_capacity'] == 2048
    assert report['prepared_tie_boundary']['equal_total'] == 18975
    assert min(report['pressure_updates_per_rank']) >= 1
    for name, expected in report['source_sha256'].items():
        assert package['files'][name] == expected, name
for key in ('source_sha256', 'initial_input_sha256', 'prepared_tie_boundary',
            'pressure_updates_per_rank', 'all_array_fingerprints'):
    assert reports[0][key] == reports[1][key], key
remote = json.loads(read('s2-denied-comparison.json'))
assert remote['status'] == 'passed' and remote['all_ranks_failed_and_no_final_history_published']
assert remote['returned_arrays_equal'] == len(reports[0]['all_array_fingerprints']) == 27
assert remote['verifier_sha256'] == package['files']['validation/tpu_v5e4_s2_denied_compare.py']
receipt = {'status': 'passed', 'physical_chips': 4, 'candidate_slots': 524288,
    'cutoff_ties': 18975, 'returned_arrays_equal': 27,
    'pressure_updates_per_rank': reports[0]['pressure_updates_per_rank'],
    'source_archive_sha256': package['archive_sha256'], 'verifier_sha256': digest(Path(__file__)),
    'scope': 'collective error and unpublished final outputs; internal failure branch not traced'}
(results / 's2-denied-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
