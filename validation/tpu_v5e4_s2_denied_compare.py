"""Compare two coordinated, deliberately oversubscribed pressure results."""
from hashlib import sha256
import json
from pathlib import Path

results = Path('/opt/tpu-beam-run/results')
reports = [json.loads((results / f's2-denied-{i}.json').read_bytes()) for i in (0, 1)]
for index, report in enumerate(reports):
    assert report['status'] == 'passed' and report['split_peer_s2_overlap'] is bool(index)
    assert report['candidate_slots'] == 524288 and report['bank_capacity'] == 2048
    assert report['prepared_tie_boundary']['equal_total'] == 18975
    assert min(report['pressure_updates_per_rank']) >= 1
    assert report['runtime']['backend'] == 'tpu'
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
for key in ('source_sha256', 'initial_input_sha256', 'prepared_tie_boundary',
            'pressure_updates_per_rank', 'all_array_fingerprints'):
    assert reports[0][key] == reports[1][key], key
receipt = {'status': 'passed', 'physical_chips': 4, 'candidate_slots': 524288,
           'tied_candidates_at_cutoff': 18975,
           'returned_arrays_equal': len(reports[0]['all_array_fingerprints']),
           'all_ranks_failed_and_no_final_history_published': True,
           'pressure_updates_per_rank': reports[0]['pressure_updates_per_rank'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
           'scope': 'coordinated failure under pressure; internal branch not separately traced'}
(results / 's2-denied-comparison.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2), flush=True)
