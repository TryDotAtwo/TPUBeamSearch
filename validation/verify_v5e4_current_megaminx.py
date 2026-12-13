"""Verify a source-pinned four-v5e trained Megaminx result and replay."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-many-a1b3129f'
MODEL_SHA = '07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4'
SCRAMBLE = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


model = ROOT / '.local/megaminx-native-20261114.tar.gz'
assert digest(model) == MODEL_SHA
with tarfile.open(model, 'r:gz') as archive:
    graph_bytes = archive.extractfile('puzzle_info.json').read()
graph = json.loads(graph_bytes)
names = list(graph['generators'])
generators = [list(value) for value in graph['generators'].values()]
goal = list(graph['central_state'])
assert len(goal) == 120 and len(generators) == 24
assert all(sorted(move) == list(range(120)) for move in generators)

report_path = RESULTS / 'current-megaminx20.json'
report = json.loads(report_path.read_text())
assert (RESULTS / 'current-megaminx20.exit').read_text().strip() == '0'
assert report['status'] == 'passed' and report['search_status'] == 'solved'
assert report['replay_verified'] and report['depth'] >= 2
assert report['bundle_sha256'] == MODEL_SHA
assert report['graph_sha256'] == sha256(graph_bytes).hexdigest()
assert report['beam'] == 16384 and report['parent_capacity_per_rank'] == 4096
assert report['bank_capacity'] == 8192 and report['resident_shards_per_rank'] == 2
assert [d['id'] for d in report['runtime']['devices']] == [0, 1, 2, 3]
assert all(d['kind'] == 'TPU v5 lite' for d in report['runtime']['devices'])
assert report['graph']['scramble'] == [names[index] for index in SCRAMBLE]
assert report['graph']['generator_names'] == names
package = json.loads((ROOT / 'test_results/v5e4-many-package-a1b3129f.json').read_text())
assert digest(ROOT / '.local/tpubeam-many-a1b3129f.tar.gz') == package['archive_sha256']
for name, expected in report['source_sha256'].items():
    if name.startswith('src/'):
        assert package['files'][name] == expected, name
    else:
        assert name == 'validation/tpu_v5e4_megaminx.py'
        assert digest(ROOT / name) == expected
check_lines = (RESULTS / 'current-megaminx-source-check.log').read_text().splitlines()
assert len(check_lines) == len(package['files'])
assert all(line.endswith(': OK') for line in check_lines)

def apply(state, move):
    return [state[position] for position in generators[move]]

state = goal.copy()
for move in SCRAMBLE:
    state = apply(state, move)
assert state != goal
indices = report['solution_indices']
assert len(indices) == report['depth']
assert all(isinstance(move, int) and 0 <= move < len(names) for move in indices)
assert report['solution_moves'] == [names[index] for index in indices]
for move in indices:
    state = apply(state, move)
assert state == goal
assert len(report['layer_counts']) == report['depth']
assert all(len(counts) == 4 and all(0 <= c <= 4096 for c in counts)
           for counts in report['layer_counts'])

old_path = ROOT / 'test_results/v5e4-suite-ecd8fac3/large-trained-scramble20.json'
old = json.loads(old_path.read_text())
assert old['status'] == 'passed' and old['replay_verified']
receipt = {'status': 'passed',
           'scope': 'One trained Megaminx problem, four physical v5e chips; independent '
                    'scalar replay and source/fixture binding. Not full multi-GPU CUDA parity.',
           'depth': report['depth'], 'solution_indices': indices,
           'same_solution_as_previous_snapshot': old['solution_indices'] == indices,
           'same_layer_counts_as_previous_snapshot': old['layer_counts'] == report['layer_counts'],
           'model_sha256': MODEL_SHA, 'package_sha256': package['archive_sha256'],
           'result_sha256': digest(report_path), 'prior_result_sha256': digest(old_path),
           'source_check_sha256': digest(RESULTS / 'current-megaminx-source-check.log'),
           'verifier_sha256': digest(Path(__file__))}
target = RESULTS / 'verified-current-megaminx20.json'
with target.open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
