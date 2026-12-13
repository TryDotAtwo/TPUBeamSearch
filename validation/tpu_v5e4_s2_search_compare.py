"""Compare full trained search reports and independently replay solutions."""
from hashlib import sha256
import json
from pathlib import Path

root = Path('/opt/tpu-beam-run')
results = root / 'results'
paths = [results / f's2-search-trained-{i}.json' for i in (0, 1)]
reports = [json.loads(path.read_bytes()) for path in paths]
graph_bytes = (root / 'model/puzzle_info.json').read_bytes()
graph = json.loads(graph_bytes)
names = list(graph['generators'])
permutations = list(graph['generators'].values())
for expected, report in enumerate(reports):
    assert report['experimental_split_peer_s2_overlap'] is bool(expected)
    assert report['experimental_split_peer_score_overlap'] is True
    assert report['status'] == 'solved' and report['replay_verified'] is True
    assert report['graph_sha256'] == sha256(graph_bytes).hexdigest()
    assert report['scramble'] == [names[i] for i in
        (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)]
    state = list(graph['central_state'])
    for name in report['scramble']:
        state = [state[p] for p in permutations[names.index(name)]]
    assert len(report['solution_indices']) == report['depth']
    for index in report['solution_indices']:
        state = [state[p] for p in permutations[index]]
    assert state == graph['central_state']
assert {k: v for k, v in reports[0].items() if k != 'experimental_split_peer_s2_overlap'} == {
    k: v for k, v in reports[1].items() if k != 'experimental_split_peer_s2_overlap'}
receipt = {'status': 'passed', 'solution_depth': reports[0]['depth'],
           'reports_identical_except_option': True, 'solutions_independently_replayed': 2,
           'graph_sha256': sha256(graph_bytes).hexdigest(),
           'report_sha256': [sha256(path.read_bytes()).hexdigest() for path in paths],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 's2-search-comparison.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2), flush=True)
