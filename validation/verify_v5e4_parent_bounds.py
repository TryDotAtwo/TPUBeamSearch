"""Verify frozen four-chip parent bounds, pressure, and trained-search results."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-f29b7e01'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-parent-bounds-package-f29b7e01.json').read_text())
archive = root / '.local/tpubeam-parent-bounds-f29b7e01.tar.gz'
digest = lambda path: sha256(path.read_bytes()).hexdigest()

names = ['parent-bounds-stage', 'parent-bounds-source-check.log', 'parent-bounds-comparison.json']
for label in ('probe', 'pressure', 'trained', 'compare'):
    names.append(f'parent-bounds-{label}.exit')
    if label != 'compare':
        names.append(f'parent-bounds-{label}.json')
for name in names:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert digest(results / name) == item['sha256'], name
    if name.endswith('.exit'):
        assert (results / name).read_text().strip() == '0', name
assert (results / 'parent-bounds-stage').read_text().strip() == 'complete'
assert digest(archive) == package['archive_sha256']
assert set((results / 'parent-bounds-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive, 'r:gz') as source:
    for name, expected in package['files'].items():
        assert sha256(source.extractfile(name).read()).hexdigest() == expected, name


def physical(report):
    assert report['runtime']['backend'] == 'tpu'
    devices = report['runtime']['devices']
    assert len(devices) == 4 and {d['id'] for d in devices} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
    for path, expected in report['source_sha256'].items():
        assert package['files'][path] == expected, path


probe = json.loads((results / 'parent-bounds-probe.json').read_text())
assert probe['status'] == 'passed'
physical(probe)
assert probe['component_error_counts'] == [0, 1, 1, 1]
assert probe['component_first_error'] == [0xffffffff, 1, 0, 0]
assert [item['case'] for item in probe['epochs']] == ['valid', 'rank2_invalid']
assert [item['common_error'] for item in probe['epochs']] == [[0, 0, 0, 0], [1, 1, 1, 1]]
pressure = json.loads((results / 'parent-bounds-pressure.json').read_text())
assert pressure['status'] == 'passed'
physical(pressure)
assert pressure['parent_capacity_per_rank'] == 65536 and pressure['beam_width'] == 1024
assert pressure['prepared_tie_boundary']['equal_total'] == 2185
assert [event['case'] for event in pressure['events']] == [
    'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
assert min(pressure['events'][0]['pressure_updates_per_rank']) >= 1
reference = json.loads((results / 'tied-v2-fit-1.json').read_text())
assert pressure['initial_input_sha256'] == reference['initial_input_sha256']
for a, b in zip(pressure['events'], reference['events'], strict=True):
    assert {k: v for k, v in a.items() if k != 'seconds'} == {k: v for k, v in b.items() if k != 'seconds'}
before = results / 'bounded-search-trained-1.json'
after = results / 'parent-bounds-trained.json'
assert json.loads(before.read_text()) == json.loads(after.read_text())
remote = json.loads((results / 'parent-bounds-comparison.json').read_text())
assert remote['status'] == 'passed' and remote['solutions_independently_replayed'] == 2
assert remote['report_sha256'] == [digest(before), digest(after)]
assert remote['verifier_sha256'] == package['files']['validation/tpu_v5e4_parent_bounds_compare.py']
prior = json.loads((results / 'bounded-search-verified.json').read_text())
assert prior['status'] == 'passed' and prior['independent_replays'] == 2
receipt = {'status': 'passed', 'physical_chips': 4,
    'logical_parent_error_coordinated_on_all_ranks': True,
    'pressure_candidate_slots': 524288, 'pressure_events_equal_to_previous': True,
    'trained_search_depth': 20, 'trained_search_report_identical_to_previous': True,
    'source_archive_sha256': package['archive_sha256'],
    'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
    'scope': 'source-parent request guard; host history publication checks remain required'}
(results / 'parent-bounds-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
