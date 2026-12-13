"""Verify the frozen two-mode real search, reports, and independent replay."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-f29b7e01'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-bounded-search-package-f29b7e01.json').read_text())
archive_path = root / '.local/tpubeam-bounded-search-f29b7e01.tar.gz'
digest = lambda path: sha256(path.read_bytes()).hexdigest()

for name in ('bounded-search-stage', 'bounded-search-source-check.log',
             'bounded-search-trained-0.exit', 'bounded-search-trained-1.exit',
             'bounded-search-trained-0.json', 'bounded-search-trained-1.json',
             'bounded-search-trained-0-wall-seconds', 'bounded-search-trained-1-wall-seconds',
             'bounded-search-compare.exit', 'bounded-search-comparison.json'):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert digest(results / name) == item['sha256'], name
    if name.endswith('.exit'):
        assert (results / name).read_text().strip() == '0', name
assert (results / 'bounded-search-stage').read_text().strip() == 'complete'
assert digest(archive_path) == package['archive_sha256']
assert set((results / 'bounded-search-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, expected in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == expected, name

model = root / '.local/megaminx-native-20261114.tar.gz'
assert digest(model) == '07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4'
with tarfile.open(model, 'r:gz') as archive:
    graph_bytes = archive.extractfile('puzzle_info.json').read()
graph = json.loads(graph_bytes)
names = list(graph['generators'])
generators = list(graph['generators'].values())
scramble = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)
paths = [results / f'bounded-search-trained-{i}.json' for i in (0, 1)]
reports = [json.loads(path.read_text()) for path in paths]
for index, report in enumerate(reports):
    assert report['status'] == 'solved' and report['depth'] == 20
    assert report['experimental_bounded_live_loop'] is bool(index)
    assert report['beam_width'] == 16384 and report['parent_capacity_per_rank'] == 4096
    assert report['graph_sha256'] == sha256(graph_bytes).hexdigest()
    assert report['scramble'] == [names[i] for i in scramble]
    assert report['solution_moves'] == [names[i] for i in report['solution_indices']]
    assert len(report['solution_indices']) == report['depth']
    state = list(graph['central_state'])
    for move in (*scramble, *report['solution_indices']):
        state = [state[position] for position in generators[move]]
    assert state == graph['central_state']
assert {k: v for k, v in reports[0].items() if k != 'experimental_bounded_live_loop'} == {
    k: v for k, v in reports[1].items() if k != 'experimental_bounded_live_loop'}
remote = json.loads((results / 'bounded-search-comparison.json').read_text())
assert remote['status'] == 'passed' and remote['solutions_independently_replayed'] == 2
assert remote['report_sha256'] == [digest(path) for path in paths]
assert remote['verifier_sha256'] == package['files']['validation/tpu_v5e4_bounded_search_compare.py']
receipt = {'status': 'passed', 'depth': 20, 'beam_width': 16384,
           'independent_replays': 2, 'reports_equal_except_option': True,
           'whole_process_wall_seconds_including_compilation': [
               int((results / f'bounded-search-trained-{i}-wall-seconds').read_text()) for i in (0, 1)],
           'source_archive_sha256': package['archive_sha256'], 'graph_sha256': sha256(graph_bytes).hexdigest(),
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
           'scope': 'two same-machine trained searches, not a warmed speed benchmark or CUDA parity'}
(results / 'bounded-search-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
