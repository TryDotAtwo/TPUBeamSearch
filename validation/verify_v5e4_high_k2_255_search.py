"""Verify the four-v5e 255-move K2 full-search receipt and fixture."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-many-a1b3129f'
sys.path.insert(0, str(ROOT / 'validation'))
import tpu_v5e4_high_move_k2_255_search as case


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


package = json.loads((ROOT / 'test_results/v5e4-many-package-a1b3129f.json').read_text())
assert digest(ROOT / '.local/tpubeam-many-a1b3129f.tar.gz') == package['archive_sha256']
path = RESULTS / 'high-k2-255-search.json'
result = json.loads(path.read_text())
assert (RESULTS / 'high-k2-255-search.exit').read_text().strip() == '0'
assert result['status'] == 'passed' and result['moves'] == 255
assert result['parents_per_rank'] == 32 and result['bank_capacity'] == 16384
assert result['candidate_positions'] == 32640
assert result['host_checked_immediate_and_suffix_positions'] == 8355840
assert result['solution'] == {'origin_rank': 2, 'origin_parent': 31,
                              'moves': [254, 128], 'independent_replay': True}
assert [d['id'] for d in result['devices']] == [0, 1, 2, 3]
assert all(d['kind'] == 'TPU v5 lite' for d in result['devices'])
for name, expected in result['source_sha256'].items():
    if name.startswith('src/'):
        assert package['files'][name] == expected, name
    else:
        assert name == 'validation/tpu_v5e4_high_move_k2_255_search.py'
        assert digest(ROOT / name) == expected
lines = (RESULTS / 'high-k2-255-source-check.log').read_text().splitlines()
assert len(lines) == len(package['files']) and all(line.endswith(': OK') for line in lines)
parents, generators, goal = case.fixture()
fixture_hashes = {'parents': sha256(parents.tobytes()).hexdigest(),
                  'generators': sha256(generators.tobytes()).hexdigest(),
                  'goal': sha256(goal.tobytes()).hexdigest()}
assert result['fixture_sha256'] == fixture_hashes
state = parents[2, 31].copy()
for move in (254, 128):
    state = state[generators[move]]
np.testing.assert_array_equal(state, goal)
receipt = {'status': 'passed',
           'scope': 'Four physical v5e, synthetic zero-weight model, 255 moves, '
                    'K2 radius one; not CUDA K2 byte parity or performance acceptance.',
           'fixture_sha256': fixture_hashes, 'package_sha256': package['archive_sha256'],
           'result_sha256': digest(path), 'verifier_sha256': digest(Path(__file__))}
target = RESULTS / 'verified-high-k2-255-search.json'
with target.open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
