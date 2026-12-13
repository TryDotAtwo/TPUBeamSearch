"""Compare source-identical four-chip S2 prefetch and baseline executions."""
from hashlib import sha256
import json
from pathlib import Path
import statistics

results = Path('/opt/tpu-beam-run/results')
reports = [json.loads((results / f's2-prefetch-trained-{i}.json').read_bytes()) for i in (0, 1)]
for index, report in enumerate(reports):
    assert report['status'] == 'passed' and report['split_peer_score_overlap']
    assert report['split_peer_s2_overlap'] is bool(index)
    assert report['candidate_slots'] == 393216 and report['parent_capacity_per_rank'] == 4096
    assert report['runtime']['backend'] == 'tpu'
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
    run = report['runs']['scatter']
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 3
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert run['parent_history_replay_winners'] == 16384
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256', 'source_sha256'):
    assert reports[0][key] == reports[1][key], key
old, new = [report['runs']['scatter'] for report in reports]
assert old['all_array_fingerprints'] == new['all_array_fingerprints']
pressure = [json.loads((results / f's2-prefetch-pressure-{i}.json').read_bytes()) for i in (0, 1)]
for index, report in enumerate(pressure):
    assert report['status'] == 'passed' and report['split_peer_s2_overlap'] is bool(index)
    assert report['parent_capacity_per_rank'] == 65536 and report['beam_width'] == 1024
    assert report['prepared_tie_boundary']['equal_total'] == 2185
    assert min(report['events'][0]['pressure_updates_per_rank']) >= 1
    assert [event['case'] for event in report['events']] == [
        'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
for key in ('source_sha256', 'wrapper_sha256', 'initial_input_sha256', 'prepared_tie_boundary'):
    assert pressure[0][key] == pressure[1][key], key
for a, b in zip(pressure[0]['events'], pressure[1]['events'], strict=True):
    assert {k: v for k, v in a.items() if k != 'seconds'} == {k: v for k, v in b.items() if k != 'seconds'}
receipt = {'status': 'passed', 'physical_chips': 4,
    'trained_live_candidates': 393216,
    'returned_arrays_equal': len(old['all_array_fingerprints']),
    'replayed_winner_histories_each': 16384,
    'pressure_candidate_slots': 524288, 'pressure_events_equal': True,
    'baseline_median_seconds': old['median_seconds'],
    'prefetch_median_seconds': new['median_seconds'],
    'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
    'scope': 'single trained depth and pressure fixture, not complete search or measured engine overlap'}
(results / 's2-prefetch-comparison.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2), flush=True)
