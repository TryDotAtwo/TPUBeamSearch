"""Verify the source-bound four-v5e S2 and trained-prefetch receipts."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-flex-d3845e29'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(data):
    return sha256(data).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


packages = [read(ROOT / name) for name in (
    'test_results/v5e4-flex-package-d3845e29.json',
    'test_results/v5e4-pipeline-package-d3845e29.json',
    'test_results/v5e4-independent-r1-package-d3845e29.json',
    'test_results/v5e4-independent-model-package-d3845e29.json',
    'test_results/v5e4-prefetch-package-d3845e29.json')]
for package, name in zip(packages, (
        '.local/tpubeam-flex-d3845e29.tar.gz', '.local/tpubeam-pipeline-d3845e29.tar.gz',
        '.local/tpubeam-independent-r1-d3845e29.tar.gz',
        '.local/tpubeam-independent-model-d3845e29.tar.gz',
        '.local/tpubeam-prefetch-d3845e29.tar.gz'), strict=True):
    assert file_hash(ROOT / name) == package['archive_sha256'], name
for package, name in zip(packages[2:], ('independent-r1-source-check.log',
        'independent-model-source-check.log', 'prefetch-source-check.log'), strict=True):
    assert set((RESULTS / name).read_text().splitlines()) == {
        path + ': OK' for path in package['files']}, name

manifest = read(RESULTS / 'direct-download-manifest.json')
required = ['independent-r1-faults.json', 'independent-r1-large.json',
    'independent-r1-benchmark.json', 'independent-trained.json',
    'independent-profile-small.json', 'independent-profile-small.tar.gz',
    'pipeline-profile-small.tar.gz', 'prefetch-trained.json',
    'prefetch-benchmark.json', 'prefetch-benchmark-source-check.log',
    'prefetch-model-profile.json', 'prefetch-model-profile-analysis.json',
    'prefetch-profile-source-check.log', 'prefetch-model-profile-serial.tar.gz',
    'prefetch-model-profile-prefetch.tar.gz',
    'independent-r1-source-check.log', 'independent-model-source-check.log', 'prefetch-source-check.log']
required += [name.removesuffix('.json') + '.exit' for name in required if name.endswith('.json')]
for name in required:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert file_hash(RESULTS / name) == item['sha256'], name
    if name.endswith('.exit'):
        assert (RESULTS / name).read_text().strip() == '0', name


def physical_four(devices):
    assert len(devices) == 4 and {d['id'] for d in devices} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in ('tpu v5 lite', 'tpu v5e') for d in devices)


faults = read(RESULTS / 'independent-r1-faults.json')
assert faults['status'] == 'passed'
physical_four(faults['devices'])
assert [r['case'] for r in faults['cases']] == [
    'solved_two_slots', 'invalid_first_slot', 'invalid_second_slot', 'prior_error']
assert faults['cases'][0]['solved_attempts'] == [2, 0, 0, 0]
assert all(row['error'] == [1] * 4 for row in faults['cases'][1:])
for name, value in faults['source_sha256'].items():
    assert value == packages[2]['files'][name], name

large = read(RESULTS / 'independent-r1-large.json')
prior = read(RESULTS / 'pipeline-large.json')
assert large['status'] == 'passed' and large['parent_capacity_per_rank'] == 65536
physical_four(large['runtime']['devices'])
assert [r['case'] for r in large['events']] == [
    'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
for actual, expected in zip(large['events'], prior['events'], strict=True):
    ignored = {'seconds', 'input_sha256'}
    assert {k: v for k, v in actual.items() if k not in ignored} == {
        k: v for k, v in expected.items() if k not in ignored}
expected_sources = packages[0]['files'] | packages[1]['files'] | packages[2]['files']
for name, value in large['source_sha256'].items():
    assert value == expected_sources[name], name

bench = read(RESULTS / 'independent-r1-benchmark.json')
assert bench['status'] == 'passed' and bench['candidate_slots'] == 524288
physical_four(bench['runtime']['devices'])
for value in bench['runs'].values():
    assert value['warmup_runs'] == 1 and len(value['timed_seconds']) == 3
    assert value['median_seconds'] == statistics.median(value['timed_seconds'])
    assert value['independent_oracle']['winners'] == 1024
assert bench['runs']['serial']['independent_oracle'] == bench['runs']['independent']['independent_oracle']

pipeline, independent, prefetch = [read(RESULTS / name) for name in (
    'pipeline-trained.json', 'independent-trained.json', 'prefetch-trained.json')]
assert {k: v for k, v in independent.items() if k != 'experimental_independent_s2'} == pipeline
assert {k: v for k, v in prefetch.items() if k != 'experimental_prefetch_score_groups'} == independent
assert independent['experimental_independent_s2'] and prefetch['experimental_prefetch_score_groups']
bundle = ROOT / '.local/megaminx-native-20261114.tar.gz'
with tarfile.open(bundle, 'r:gz') as tar:
    graph_bytes = tar.extractfile('puzzle_info.json').read()
    graph = json.loads(graph_bytes)
    weights = {m.name.removeprefix('weights/'): digest(tar.extractfile(m).read())
               for m in tar.getmembers() if m.isfile() and m.name.startswith('weights/')}
names, permutations, goal = list(graph['generators']), list(graph['generators'].values()), graph['central_state']
scramble = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)
initial = list(goal)
for index in scramble:
    initial = [initial[p] for p in permutations[index]]
initial_storage = np.zeros(128, np.uint8)
initial_storage[:len(initial)] = initial
for cli in (pipeline, independent, prefetch):
    assert (cli['status'], cli['depth'], cli['replay_verified']) == ('solved', 20, True)
    assert cli['graph_sha256'] == digest(graph_bytes) and cli['weights_sha256'] == weights
    assert cli['initial_state_sha256'] == digest(initial_storage.tobytes())
    assert cli['scramble'] == [names[i] for i in scramble]
    assert cli['solution_moves'] == [names[i] for i in cli['solution_indices']]
    state = list(initial)
    for index in cli['solution_indices']:
        state = [state[p] for p in permutations[index]]
    assert state == goal

model_bench = read(RESULTS / 'prefetch-benchmark.json')
assert model_bench['status'] == 'passed' and model_bench['candidate_slots'] == 393216
assert model_bench['parent_capacity_per_rank'] == 4096
assert model_bench['results_identical_all_returned_arrays'] is True
assert model_bench['graph_sha256'] == digest(graph_bytes) and model_bench['weights_sha256'] == weights
physical_four(model_bench['runtime']['devices'])
expected_sources = (packages[0]['files'] | packages[1]['files'] | packages[2]['files'] |
                    packages[3]['files'] | packages[4]['files'])
expected_sources = {name: value for name, value in expected_sources.items() if name.startswith('src/')}
benchmark_source = 'validation/tpu_v5e4_prefetch_benchmark.py'
expected_sources[benchmark_source] = file_hash(ROOT / benchmark_source)
assert set(model_bench['source_sha256']) == set(expected_sources)
for name, value in model_bench['source_sha256'].items():
    assert value == expected_sources[name], name
assert (RESULTS / 'prefetch-benchmark-source-check.log').read_text().strip() == (
    '/tmp/tpu_v5e4_prefetch_benchmark.py: OK')
for value in model_bench['runs'].values():
    assert value['warmup_runs'] == 1 and len(value['timed_seconds']) == 3
    assert value['median_seconds'] == statistics.median(value['timed_seconds'])
    assert value['parent_history_replay_winners'] == 16384
    assert value['target_counts'] == [4096] * 4

model_profile = read(RESULTS / 'prefetch-model-profile.json')
assert model_profile['status'] == 'passed' and model_profile['candidate_slots'] == 98304
assert model_profile['results_identical_all_returned_arrays'] is True
assert model_profile['graph_sha256'] == digest(graph_bytes) and model_profile['weights_sha256'] == weights
physical_four(model_profile['runtime']['devices'])
profile_source = 'validation/tpu_v5e4_prefetch_profile.py'
profile_sources = {name: value for name, value in expected_sources.items() if name.startswith('src/')}
profile_sources[profile_source] = file_hash(ROOT / profile_source)
assert model_profile['source_sha256'] == profile_sources
assert set((RESULTS / 'prefetch-profile-source-check.log').read_text().splitlines()) == {
    '/tmp/tpu_v5e4_prefetch_profile.py: OK', '/tmp/analyze_v5e4_prefetch_model_profile.py: OK'}
remote_analysis = read(RESULTS / 'prefetch-model-profile-analysis.json')
assert remote_analysis['analyzer_sha256'] == file_hash(ROOT / 'validation/analyze_v5e4_prefetch_model_profile.py')
source_overlap = read(RESULTS / 'prefetch-model-source-overlap.json')
assert source_overlap['analyzer_sha256'] == file_hash(ROOT / 'validation/analyze_v5e4_model_source_overlap.py')
for label in ('serial', 'prefetch'):
    archive = RESULTS / f'prefetch-model-profile-{label}.tar.gz'
    trace = source_overlap['traces'][label]
    assert trace['archive_sha256'] == file_hash(archive)
    assert trace['trace_sha256'] == remote_analysis['traces'][label]['trace_sha256']
    profile_files = model_profile['runs'][label]['profile_files']
    assert trace['trace_sha256'] in {item['sha256'] for item in profile_files}
    assert model_profile['runs'][label]['parent_history_replay_winners'] == 4096
    assert len(trace['ranks']) == 4
    for rank in trace['ranks']:
        assert rank['model_matrix_intervals'] == 64 and rank['s2_intervals'] == 256
        assert rank['overlapping_pairs'] == 0

profile = read(RESULTS / 'independent-profile-full-analysis.json')
assert profile['analyzer_sha256'] == file_hash(ROOT / 'validation/analyze_v5e4_independent_profile_full.py')
for label, archive in [('serial', 'pipeline-profile-small.tar.gz'),
                       ('independent', 'independent-profile-small.tar.gz')]:
    trace = profile['traces'][label]
    assert trace['archive_sha256'] == file_hash(RESULTS / archive)
    assert len(trace['ranks']) == 4
    for rank in trace['ranks']:
        assert rank['total_s2_intervals'] == 1024
        assert set(rank['events_by_name'].values()) == {256}
        assert rank['overlapping_interval_pairs'] == 0 and rank['max_simultaneous_intervals'] == 1

receipt = {'status': 'verified', 'physical_devices': 4, 'fixed_score_slots': 524288,
    'independent_ring_fault_cases': [r['case'] for r in faults['cases']],
    'trained_model_solution_depth': 20, 'trained_model_solution_independently_replayed': True,
    'trained_search_results_equal_except_experimental_flags': True,
    's2_xla_intervals_per_chip': 1024, 's2_overlapping_intervals_per_chip': 0,
    'fixed_score_median_seconds': {name: value['median_seconds'] for name, value in bench['runs'].items()},
    'trained_model_depth_candidate_slots': model_bench['candidate_slots'],
    'trained_model_depth_all_returned_arrays_equal': True,
    'trained_model_depth_replayed_winners': 16384,
    'trained_model_depth_median_seconds': {name: value['median_seconds']
                                           for name, value in model_bench['runs'].items()},
    'profiled_model_matrix_intervals_per_chip': 64,
    'profiled_s2_intervals_per_chip': 256,
    'profiled_model_matrix_s2_overlapping_pairs_per_chip': 0,
    'verifier_sha256': file_hash(Path(__file__)),
    'scope': 'bounded four-v5e experiments; not complete CUDA dispatcher parity or proof of stage overlap'}
(RESULTS / 'independent-prefetch-verified.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2))
