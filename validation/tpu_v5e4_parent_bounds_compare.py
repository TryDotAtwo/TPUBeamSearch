"""Compare the guarded trained search to the prior frozen unguarded search."""
from hashlib import sha256
import json
from pathlib import Path

root = Path('/opt/tpu-beam-run')
results = root / 'results'
paths = [results / 'bounded-search-trained-1.json', results / 'parent-bounds-trained.json']
reports = [json.loads(path.read_bytes()) for path in paths]
assert reports[0] == reports[1]
graph_bytes = (root / 'model/puzzle_info.json').read_bytes()
graph = json.loads(graph_bytes)
names = list(graph['generators'])
generators = list(graph['generators'].values())
for report in reports:
    assert report['status'] == 'solved' and report['replay_verified']
    assert report['depth'] == len(report['solution_indices'])
    assert report['graph_sha256'] == sha256(graph_bytes).hexdigest()
    assert report['scramble'] == [names[i] for i in
        (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)]
    state = list(graph['central_state'])
    for name in report['scramble']:
        state = [state[p] for p in generators[names.index(name)]]
    for index in report['solution_indices']:
        state = [state[p] for p in generators[index]]
    assert state == graph['central_state']
receipt = {'status': 'passed', 'solution_depth': reports[0]['depth'],
           'reports_identical': True, 'solutions_independently_replayed': 2,
           'graph_sha256': sha256(graph_bytes).hexdigest(),
           'report_sha256': [sha256(path.read_bytes()).hexdigest() for path in paths],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'parent-bounds-comparison.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2), flush=True)
