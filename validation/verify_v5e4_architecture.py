"""Verify source-bound same-VM search outputs and independently replay solutions."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABEL = 'b7e6c421'
RESULTS = ROOT / f'test_results/v5e4-architecture-{LABEL}'


def digest(data):
    return sha256(data).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


package = json.loads((ROOT / f'test_results/v5e4-architecture-package-{LABEL}.json').read_text())
overlay = ROOT / f'.local/tpubeam-architecture-{LABEL}.tar.gz'
base = ROOT / '.local/tpubeam-fp16-precise-03b9e6a7.tar.gz'
runner = ROOT / 'validation/tpu_v5e4_architecture_runner.sh'
assert file_hash(overlay) == package['archive_sha256']
assert file_hash(base) == package['base_sha256']
assert file_hash(runner) == package['runner_sha256']
with tarfile.open(overlay, 'r:gz') as tar:
    for name, expected in package['files'].items():
        assert digest(tar.extractfile(name).read()) == expected, name
with tarfile.open(base, 'r:gz') as tar:
    for name, key in (('src/tpu_beam_search/beam_search_api.py', 'reference_search_sha256'),
                      ('src/tpu_beam_search/beam_fixed_score_depth.py', 'reference_depth_sha256')):
        assert digest(tar.extractfile(name).read()) == package[key], name

for name, expected in (('overlay-source-check.log', len(package['files'])),
                       ('base-source-check.log', None)):
    rows = (RESULTS / name).read_text().splitlines()
    assert rows and all(row.endswith(': OK') for row in rows), name
    if expected is not None:
        assert len(rows) == expected, name
for name in ('bootstrap-exit-code', 'supervisor-exit-code', 'search-candidate.exit',
             'search-reference.exit'):
    assert (RESULTS / name).read_text().strip() == '0', name
assert (RESULTS / 'stage').read_text().strip() == 'complete'

bundle = ROOT / '.local/megaminx-native-20261114.tar.gz'
with tarfile.open(base, 'r:gz') as tar:
    assert digest(tar.extractfile('.local/megaminx-native-20261114.tar.gz').read()) == file_hash(bundle)
with tarfile.open(bundle, 'r:gz') as tar:
    graph_bytes = tar.extractfile('puzzle_info.json').read()
    graph = json.loads(graph_bytes)
    model_hashes = {m.name.removeprefix('weights/'): digest(tar.extractfile(m).read())
                    for m in tar.getmembers() if m.isfile() and m.name.startswith('weights/')}
names = list(graph['generators'])
permutations = list(graph['generators'].values())
goal = graph['central_state']
scramble = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)
scrambled = list(goal)
for index in scramble:
    scrambled = [scrambled[p] for p in permutations[index]]
initial = np.zeros(128, dtype=np.uint8)
initial[:len(scrambled)] = scrambled
expected = {'beam_width': 16384, 'max_depth': 26, 'parent_batch': 4,
            'parent_capacity_per_rank': 4096, 'inference_batch': 128, 'bank_capacity': 8192,
            'resident_shards_per_rank': 2, 'scoring_precision': 'fp16_precise',
            'weights_conversion': 'fp16_to_float32_preserving_values', 'model_family': 'native_mlp',
            'zobrist_scheme': 'numpy', 'zobrist_seed': 20261115}
reports = {}
summaries = {}
for label in ('candidate', 'reference'):
    path = RESULTS / f'search-{label}.json'
    result = json.loads(path.read_text(encoding='utf-8'))
    for key, value in expected.items():
        assert result[key] == value, (label, key, result[key], value)
    assert result['graph_sha256'] == digest(graph_bytes)
    assert result['weights_sha256'] == model_hashes
    assert result['scramble'] == [names[index] for index in scramble]
    assert result['initial_state_sha256'] == digest(initial.tobytes())
    assert result['status'] in ('solved', 'depth_limit')
    solved = result['status'] == 'solved'
    if solved:
        moves = result['solution_indices']
        assert len(moves) == result['depth'] and result['solution_moves'] == [names[i] for i in moves]
        replay = list(scrambled)
        for index in moves:
            assert 0 <= index < len(permutations)
            replay = [replay[p] for p in permutations[index]]
        assert replay == goal and result['replay_verified']
    reports[label] = result
    summaries[label] = {'status': result['status'], 'depth': result['depth'],
                        'final_counts': result['final_counts'],
                        'solution_indices': result['solution_indices'],
                        'independent_replay': solved,
                        'wall_seconds_including_compilation': int((RESULTS / f'search-{label}-wall-seconds').read_text()),
                        'result_sha256': file_hash(path)}

comparison_keys = ('status', 'depth', 'final_counts', 'solution_indices', 'solution_moves')
differences = {key: {'candidate': reports['candidate'][key], 'reference': reports['reference'][key]}
               for key in comparison_keys if reports['candidate'][key] != reports['reference'][key]}
receipt = {'status': 'verified',
           'scope': 'one trained Megaminx CLI search per source on one v5e-4; '
                    'independent replay where solved, not matched multi-GPU dispatcher or throughput acceptance',
           'outcome_fields_identical': not bool(differences), 'outcome_differences': differences,
           'searches': summaries, 'package_sha256': package['archive_sha256'],
           'base_sha256': package['base_sha256'], 'bundle_sha256': file_hash(bundle),
           'verifier_sha256': file_hash(Path(__file__))}
(RESULTS / 'verified.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2))
