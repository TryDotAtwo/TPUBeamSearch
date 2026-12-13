"""Compare four-pair physical pressure reports and their output fingerprints."""
from hashlib import sha256
import json
from pathlib import Path
import sys


root = Path(sys.argv[1])
wrapper = root / 'multipair-pressure-wrapper.py'
wrapper_hash = sha256(wrapper.read_bytes()).hexdigest()
reports = []
for flag in (0, 1):
    label = f'multipair-pressure-{flag}'
    assert (root / (label + '.exit')).read_text().strip() == '0', label
    data = json.loads((root / (label + '.json')).read_text(encoding='utf-8'))
    assert data['status'] == 'passed' and data['independent_s4'] is bool(flag)
    assert data['independent_s4_mode'] == 'pressure' and data['resident_shards'] == 4
    assert data['multipair_wrapper_sha256'] == wrapper_hash
    assert data['runtime']['backend'] == 'tpu'
    assert {d['id'] for d in data['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in data['runtime']['devices'])
    assert data['parent_capacity_per_rank'] == 65536 and data['bank_capacity'] == 512
    assert data['beam_width'] == 1024 and data['prepared_tie_boundary']['equal_total'] == 2185
    assert [event['case'] for event in data['events']] == [
        'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
    assert min(data['events'][0]['pressure_updates_per_rank']) >= 1
    reports.append(data)

for key in ('source_sha256', 'initial_input_sha256', 'prepared_tie_boundary',
            'multipair_wrapper_sha256', 'independent_s4_wrapper_sha256'):
    assert reports[0][key] == reports[1][key], key
for left, right in zip(reports[0]['events'], reports[1]['events'], strict=True):
    assert {key: value for key, value in left.items() if key != 'seconds'} == {
        key: value for key, value in right.items() if key != 'seconds'}, left['case']

receipt = {'status': 'passed', 'physical_chips': 4, 'pairs_per_chip': 4,
    'candidate_slots': 524288, 'beam_width': 1024, 'ties_at_cutoff': 2185,
    'cases': ['all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow'],
    'wrapper_sha256': wrapper_hash,
    'comparator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
    'scope': 'four-chip TPU on/off comparison with a host hash/score oracle; '
             'not native CUDA equality or measured S3/S4 overlap'}
(root / 'multipair-pressure-comparison.json').write_text(
    json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2), flush=True)
