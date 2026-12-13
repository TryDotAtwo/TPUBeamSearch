"""Compare source-pinned four-chip collect reports and rejection checks."""
from hashlib import sha256
import json
from pathlib import Path
import sys


root = Path(sys.argv[1])
collect = [json.loads((root / f'collect-s2-{i}.json').read_text()) for i in (0, 1)]
denied = [json.loads((root / f'collect-denied-{i}.json').read_text()) for i in (0, 1)]
for index, report in enumerate(collect):
    assert report['status'] == 'passed' and report['s2_overlap'] is bool(index)
    assert report['runtime']['backend'] == 'tpu' and len(report['runtime']['devices']) == 4
    assert report['candidate_slots'] == 262144 and report['oracle_unique_states'] == 262138
    assert report['replayed_winners'] == report['oracle_unique_states']
    assert report['depth'] == 2 and report['collection_status'] == 'window_reached'
for key in ('source_sha256', 'parents_sha256', 'generators_sha256', 'goal_sha256',
            'final_counts', 'frontier_sha256', 'history_sha256', 'solutions'):
    assert collect[0][key] == collect[1][key], key
for index, report in enumerate(denied):
    assert report['status'] == 'passed' and report['split_peer_s2_overlap'] is bool(index)
    assert report['solution_mode'] == 'collect' and report['candidate_slots'] == 524288
    assert report['prepared_tie_boundary']['equal_total'] == 18975
    assert min(report['pressure_updates_per_rank']) >= 1
    assert report['runtime']['backend'] == 'tpu' and len(report['runtime']['devices']) == 4
for key in ('source_sha256', 'collect_wrapper_sha256', 'initial_input_sha256',
            'prepared_tie_boundary'):
    assert denied[0][key] == denied[1][key], key
result = {'status': 'passed', 'physical_chips': 4, 'candidate_slots': 262144,
          'distinct_states_and_replayed_winners': 262138,
          'identical_ordered_frontiers_histories_and_solutions': True,
          'both_collect_modes_rejected_oversubscribed_ties_on_all_ranks': True,
          'pressure_candidate_slots': 524288, 'tied_candidates': 18975,
          'scope': 'TPU on/off comparison; no CUDA dispatcher or DMA-engine timing claim',
          'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(root / 'collect-s2-comparison.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
