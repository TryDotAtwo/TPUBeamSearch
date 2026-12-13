"""Compare trained TPU depth/search outputs and independently replay solutions."""
from hashlib import sha256
import json
from pathlib import Path
import statistics


root = Path('/opt/tpu-beam-run')
results = root / 'results'
benchmark = [json.loads((results / f'split-local-benchmark-{i}.json').read_bytes()) for i in (0, 1)]
for index, report in enumerate(benchmark):
    assert report['status'] == 'passed' and report['split_local_overlap'] is bool(index)
    assert report['split_peer_score_overlap'] and report['split_peer_s2_overlap']
    assert report['candidate_slots'] == 393216 and report['parent_capacity_per_rank'] == 4096
    assert report['runtime']['backend'] == 'tpu'
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    measured = report['runs']['scatter']
    assert measured['warmup_runs'] == 1 and len(measured['timed_seconds']) == 3
    assert measured['median_seconds'] == statistics.median(measured['timed_seconds'])
    assert measured['parent_history_replay_winners'] == 16384
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256', 'source_sha256'):
    assert benchmark[0][key] == benchmark[1][key], key
old, new = [report['runs']['scatter'] for report in benchmark]
assert old['all_array_fingerprints'] == new['all_array_fingerprints']

search = [json.loads((results / f'split-local-search-{i}.json').read_bytes()) for i in (0, 1)]
graph_bytes = (root / 'model/puzzle_info.json').read_bytes()
graph = json.loads(graph_bytes)
names = list(graph['generators'])
permutations = list(graph['generators'].values())
for index, report in enumerate(search):
    assert report['experimental_overlap_local_transport'] is bool(index)
    assert report['experimental_split_peer_s2_overlap'] and report['experimental_split_peer_score_overlap']
    assert report['status'] == 'solved' and report['replay_verified']
    assert report['graph_sha256'] == sha256(graph_bytes).hexdigest()
    assert report['scramble'] == [names[i] for i in
        (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)]
    state = list(graph['central_state'])
    for name in report['scramble']:
        state = [state[p] for p in permutations[names.index(name)]]
    assert len(report['solution_indices']) == report['depth']
    for move in report['solution_indices']:
        state = [state[p] for p in permutations[move]]
    assert state == graph['central_state']
assert {k: v for k, v in search[0].items() if k != 'experimental_overlap_local_transport'} == {
    k: v for k, v in search[1].items() if k != 'experimental_overlap_local_transport'}
receipt = {'status': 'passed', 'physical_chips': 4, 'trained_candidates_per_depth': 393216,
    'returned_arrays_equal': len(old['all_array_fingerprints']),
    'replayed_winner_histories_each': 16384, 'search_solution_depth': search[0]['depth'],
    'search_reports_equal': True, 'solutions_independently_replayed': 2,
    'baseline_median_seconds': old['median_seconds'],
    'split_local_median_seconds': new['median_seconds'],
    'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
    'scope': 'single trained TPU depth and one full search, not CUDA or DMA-engine timing'}
(results / 'split-local-performance-comparison.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2), flush=True)
