"""Compare real search/depth outputs with S3 local/peer overlap enabled."""
from hashlib import sha256
import json
from pathlib import Path
import statistics

results = Path('/opt/tpu-beam-run/results')
before = json.loads((results / 'score-peer-anchored-before.json').read_text())
after = json.loads((results / 'score-peer-anchored-after.json').read_text())
for report, overlap in ((before, False), (after, True)):
    assert report['status'] == 'passed' and report['candidate_slots'] == 393216
    assert report['split_peer_score_overlap'] is overlap
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
    run = report['runs']['scatter']
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 3
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert run['parent_history_replay_winners'] == 16384
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256', 'source_sha256'):
    assert before[key] == after[key], key
old, new = before['runs']['scatter'], after['runs']['scatter']
assert old['all_array_fingerprints'] == new['all_array_fingerprints']
trained_bytes = (results / 'score-peer-anchored-trained.json').read_bytes()
trained = json.loads(trained_bytes)
reference = json.loads((results / 'histogram-reuse-trained.json').read_bytes())
assert trained.pop('experimental_overlap_local_transport') is False
assert trained.pop('experimental_split_peer_transport') is True
assert trained.pop('experimental_split_peer_score_overlap') is True
assert trained == reference
comparison = {'status': 'passed', 'physical_chips': 4, 'candidate_slots': 393216,
    'all_returned_array_fingerprints_equal': True, 'returned_array_count': len(old['all_array_fingerprints']),
    'winner_histories_replayed_each': 16384, 'trained_search_identical_except_option': True,
    'search_sha256': sha256(trained_bytes).hexdigest(),
    'median_seconds_before': old['median_seconds'], 'median_seconds_after': new['median_seconds'],
    'speedup': old['median_seconds'] / new['median_seconds']}
(results / 'score-peer-anchored-comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
print(json.dumps(comparison, indent=2), flush=True)
