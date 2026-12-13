"""Verify source and independent fixture binding for the physical K2 cases."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-many-a1b3129f'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'validation')]
import tpu_v5e4_high_move_k2_search as search_case
import tpu_v5e4_high_move_k2_projection as projection_case


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def devices_checked(devices):
    assert [item['id'] for item in devices] == [0, 1, 2, 3]
    assert all(item['kind'] == 'TPU v5 lite' for item in devices)


package = json.loads((ROOT / 'test_results/v5e4-many-package-a1b3129f.json').read_text())
assert digest(ROOT / '.local/tpubeam-many-a1b3129f.tar.gz') == package['archive_sha256']
result_hashes = {}
for name, parent_count, capacity, driver in (
        ('high-k2-room.json', 64, 4096, 'tpu_v5e4_high_k2_room.py'),
        ('high-k2-large.json', 256, 16384, 'tpu_v5e4_high_k2_large.py')):
    path = RESULTS / name
    result = json.loads(path.read_text())
    assert result['status'] == 'passed'
    devices_checked(result['devices'])
    assert result['moves'] == 34 and result['parents_per_rank'] == parent_count
    assert result['candidate_positions'] == 4 * parent_count * 34
    assert result['host_checked_immediate_and_suffix_positions'] == 4 * parent_count * 34 * 35
    assert result['bank_capacity'] == capacity
    assert result['solution'] == {'origin_rank': 2, 'origin_parent': parent_count - 1,
                                  'moves': [33, 32], 'independent_replay': True}
    assert result['driver_sha256'] == digest(ROOT / 'validation' / driver)
    for source, expected in result['source_sha256'].items():
        if source.startswith('src/'):
            assert package['files'][source] == expected, source
        else:
            assert source == 'validation/tpu_v5e4_high_move_k2_search.py'
            assert digest(ROOT / source) == expected, source
    search_case.PARENTS = parent_count
    parents, generators, goal = search_case.fixture()
    fixture_hashes = {'parents': sha256(parents.tobytes()).hexdigest(),
                      'generators': sha256(generators.tobytes()).hexdigest(),
                      'goal': sha256(goal.tobytes()).hexdigest()}
    assert result['fixture_sha256'] == fixture_hashes
    result_hashes[name] = digest(path)

path = RESULTS / 'high-k2-projection.json'
projection = json.loads(path.read_text())
assert projection['status'] == 'passed'
devices_checked(projection['devices'])
for source, expected in projection['source_sha256'].items():
    if source.startswith('src/'):
        assert package['files'][source] == expected, source
    else:
        assert source == 'validation/tpu_v5e4_high_move_k2_projection.py'
        assert digest(ROOT / source) == expected, source
assert len(projection['cases']) == 8
for moves, radius in ((34, 3), (255, 2)):
    generators, words, expected, _ = projection_case.fixture(moves, radius)
    input_hash = sha256(generators.tobytes() + words.tobytes()).hexdigest()
    output_hash = sha256(expected.tobytes()).hexdigest()
    rows = [row for row in projection['cases'] if row['moves'] == moves and row['radius'] == radius]
    assert [row['device'] for row in rows] == [0, 1, 2, 3]
    for row in rows:
        assert row['suffixes'] == 128 and row['projection_positions'] == 128 * 128
        assert row['input_sha256'] == input_hash and row['output_sha256'] == output_hash
result_hashes[path.name] = digest(path)

controls_path = RESULTS / 'high-k2-controls.json'
controls = json.loads(controls_path.read_text())
diagnostic_path = RESULTS / 'high-k2-diagnostic.json'
diagnostic = json.loads(diagnostic_path.read_text())
assert diagnostic['status'] == 'failed' and diagnostic['controls'] == controls
assert controls['stops'] == [[1]] * 4 and controls['solved_control'] == [[0, 0, 0, 0]] * 4
assert controls['threshold_b'] == [[0, 1]] * 4
assert controls['bank_controls'][0][0][:2] == [498, 410]
assert 512 - 498 < 136 and 512 - 410 < 136
result_hashes[controls_path.name] = digest(controls_path)
result_hashes[diagnostic_path.name] = digest(diagnostic_path)

receipt = {'status': 'passed',
           'scope': 'Four physical v5e chips; K2 first-solution with zero-weight model '
                    'at 34 moves and radius one, plus isolated suffix projection at '
                    '34 moves/radius three and 255 moves/radius two. No CUDA K2 '
                    'byte parity or trained-model quality claim.',
           'package_sha256': package['archive_sha256'], 'result_sha256': result_hashes,
           'verifier_sha256': digest(Path(__file__))}
target = RESULTS / 'verified-high-k2-results.json'
with target.open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
