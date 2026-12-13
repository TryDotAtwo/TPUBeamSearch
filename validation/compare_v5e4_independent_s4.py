"""Compare four-chip S4 on/off reports; never substitute for source verification."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys


root = Path(sys.argv[1])
wrapper_sha = sha256((Path(__file__).parent / 'tpu_v5e4_independent_s4_probe.py').read_bytes()).hexdigest()
reports = {}
for mode in ('collect', 'pressure', 'denied', 'benchmark'):
    for flag in (0, 1):
        label = f'independent-s4-{mode}-{flag}'
        assert (root / (label + '.exit')).read_text().strip() == '0', label
        data = json.loads((root / (label + '.json')).read_text(encoding='utf-8'))
        assert data['status'] == 'passed' and data['independent_s4'] is bool(flag)
        assert data['independent_s4_mode'] == mode
        assert data['independent_s4_wrapper_sha256'] == wrapper_sha
        assert data['runtime']['backend'] == 'tpu'
        assert {d['id'] for d in data['runtime']['devices']} == {0, 1, 2, 3}
        assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in data['runtime']['devices'])
        reports[mode, flag] = data
    assert reports[mode, 0]['source_sha256'] == reports[mode, 1]['source_sha256']
    assert reports[mode, 0]['independent_s4_wrapper_sha256'] == reports[mode, 1]['independent_s4_wrapper_sha256']

collect = [reports['collect', i] for i in (0, 1)]
for data in collect:
    assert data['s2_overlap'] and data['resident_shards'] == 4
    assert data['candidate_slots'] == 262144
    assert data['oracle_unique_states'] == data['replayed_winners'] == 262138
    assert data['depth'] == 2 and data['collection_status'] == 'window_reached'
for key in ('parents_sha256', 'generators_sha256', 'goal_sha256', 'final_counts',
            'frontier_sha256', 'history_sha256', 'solutions'):
    assert collect[0][key] == collect[1][key], key

pressure = [reports['pressure', i] for i in (0, 1)]
for data in pressure:
    assert data['parent_capacity_per_rank'] == 65536 and data['bank_capacity'] == 2048
    assert data['beam_width'] == 1024 and data['prepared_tie_boundary']['equal_total'] == 2185
    assert [event['case'] for event in data['events']] == [
        'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
    assert min(data['events'][0]['pressure_updates_per_rank']) >= 1
for left, right in zip(pressure[0]['events'], pressure[1]['events'], strict=True):
    assert {k: v for k, v in left.items() if k != 'seconds'} == {
        k: v for k, v in right.items() if k != 'seconds'}, left['case']

denied = [reports['denied', i] for i in (0, 1)]
for data in denied:
    assert data['candidate_slots'] == 524288
    assert data['prepared_tie_boundary']['equal_total'] == 18975
    assert min(data['pressure_updates_per_rank']) >= 1
for key in ('initial_input_sha256', 'prepared_tie_boundary', 'all_array_fingerprints'):
    assert denied[0][key] == denied[1][key], key

bench = [reports['benchmark', i] for i in (0, 1)]
for data in bench:
    assert data['split_peer_score_overlap'] and data['split_peer_s2_overlap']
    assert data['candidate_slots'] == 393216 and data['parent_capacity_per_rank'] == 4096
    measured = data['runs']['scatter']
    assert measured['parent_history_replay_winners'] == 16384
    assert measured['warmup_runs'] == 1 and len(measured['timed_seconds']) == 3
    assert measured['median_seconds'] == statistics.median(measured['timed_seconds'])
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256'):
    assert bench[0][key] == bench[1][key], key
assert bench[0]['runs']['scatter']['all_array_fingerprints'] == bench[1]['runs']['scatter']['all_array_fingerprints']
receipt = {'status': 'passed', 'physical_chips': 4,
    'collect_candidates': 262144, 'collect_pairs_per_chip': 4,
    'replayed_collect_winners_each': 262138, 'collect_depths': 2,
    'trained_candidates_per_depth': 393216, 'replayed_trained_winners_each': 16384,
    'trained_serial_median_seconds': bench[0]['runs']['scatter']['median_seconds'],
    'trained_independent_median_seconds': bench[1]['runs']['scatter']['median_seconds'],
    'pressure_candidate_slots': 524288, 'accepted_ties': 2185, 'denied_ties': 18975,
    'scope': 'TPU on/off comparison, not native CUDA equivalence or physical execution overlap',
    'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(root / 'independent-s4-comparison.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2), flush=True)
