"""Replay a trained search and compare it to the frozen earlier TPU result."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path('/opt/tpu-beam-run')
reference = json.loads((ROOT / 'work/test_results/v5e4-flex-d3845e29/prefetch-trained.json').read_text())
actual_path = ROOT / 'results/hist-trained.json'
actual = json.loads(actual_path.read_text())
assert actual['experimental_scatter_histogram'] is True
assert {k: v for k, v in actual.items() if k != 'experimental_scatter_histogram'} == reference
graph_path = ROOT / 'model/puzzle_info.json'
raw = graph_path.read_bytes()
assert sha256(raw).hexdigest() == actual['graph_sha256']
graph = json.loads(raw)
names = list(graph['generators'])
permutations = list(graph['generators'].values())
state = list(graph['central_state'])
assert actual['scramble'] == [names[i] for i in
    (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)]
for name in actual['scramble']:
    state = [state[p] for p in permutations[names.index(name)]]
for index in actual['solution_indices']:
    state = [state[p] for p in permutations[index]]
assert state == graph['central_state']
receipt = {'status': 'verified', 'solution_depth': actual['depth'],
           'result_identical_to_reference_except_scatter_flag': True,
           'solution_independently_replayed': True,
           'actual_sha256': sha256(actual_path.read_bytes()).hexdigest(),
           'reference_sha256': sha256((ROOT / 'work/test_results/v5e4-flex-d3845e29/prefetch-trained.json').read_bytes()).hexdigest(),
           'graph_sha256': sha256(raw).hexdigest(),
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(ROOT / 'results/hist-trained-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
