"""Verify the source-bound receipts from the four-chip Flex-start run.

This checks these experiments only; it is not end-to-end MultiGPU parity.
"""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-flex-d3845e29'
PRIOR = ROOT / 'test_results/v5e4-flex-5e11f1e1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(data):
    return sha256(data).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


base = read(ROOT / 'test_results/v5e4-flex-package-d3845e29.json')
overlay = read(ROOT / 'test_results/v5e4-pipeline-package-d3845e29.json')
assert file_hash(ROOT / '.local/tpubeam-flex-d3845e29.tar.gz') == base['archive_sha256']
assert file_hash(ROOT / '.local/tpubeam-pipeline-d3845e29.tar.gz') == overlay['archive_sha256']
assert file_hash(ROOT / 'validation/tpu_v5e4_pipeline_benchmark.py') == (
    'dbf11bf6c5f5fef98b0a94e2723170094731f1f2b3d321a7e8e0afdea25dc01f')

required = [
    'async-medium.json', 'async-large.json', 'trained-async.json',
    'pipeline-transport.json', 'pipeline-pressure.json', 'pipeline-large.json',
    'pipeline-trained.json', 'pipeline-benchmark.json', 'pipeline-source-check.log',
    'pipeline-benchmark-source-check.log',
]
required += [name.removesuffix('.json') + '.exit' for name in required if name.endswith('.json')]
manifest = read(RESULTS / 'direct-download-manifest.json')
for name in required:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert file_hash(RESULTS / name) == item['sha256'], name
    if name.endswith('.exit'):
        assert (RESULTS / name).read_text().strip() == '0', name

lines = (RESULTS / 'pipeline-source-check.log').read_text().splitlines()
assert set(lines) == {name + ': OK' for name in overlay['files']}
assert (RESULTS / 'pipeline-benchmark-source-check.log').read_text().strip().endswith(': OK')


def physical_four(report):
    devices = report['runtime']['devices']
    assert len(devices) == 4 and {d['id'] for d in devices} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in ('tpu v5 lite', 'tpu v5e') for d in devices)


def sources(report, expected):
    for name, observed in report['source_sha256'].items():
        assert name in expected and observed == expected[name], name


async_reports = {}
for label, expected_slots, expected_unique in [('medium', 4096, 4088), ('large', 65536, 65528)]:
    report = read(RESULTS / f'async-{label}.json')
    assert report['status'] == 'passed'
    assert report['initial_candidate_slots'] == expected_slots
    assert report['expected_unique_states'] == expected_unique
    physical_four(report)
    sources(report, base['files'])
    assert [r['case'] for r in report['runs']] == [
        'baseline_first', 'async_first', 'baseline_repeat', 'async_repeat']
    outcomes = [r['result'] for r in report['runs']]
    assert all(outcome == outcomes[0] for outcome in outcomes)
    assert outcomes[0]['unique_states'] == expected_unique
    assert sum(outcomes[0]['counts']) == expected_unique
    async_reports[label] = {'candidate_slots': expected_slots, 'unique_states': expected_unique,
                            'result': outcomes[0]}

transport = read(RESULTS / 'pipeline-transport.json')
assert transport['status'] == 'passed' and transport['capacity'] == 4096
physical_four(transport)
assert len(transport['events']) == 36
assert {event['implementation'] for event in transport['events']} == {'whole', 'tiled', 'pipelined'}

case_names = ['all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
for label, parent_capacity in [('pressure', 4096), ('large', 65536)]:
    report = read(RESULTS / f'pipeline-{label}.json')
    prior = read(PRIOR / f'ring-{label}.json')
    assert report['status'] == 'passed' and report['ranks'] == 4
    assert report['parent_capacity_per_rank'] == parent_capacity
    assert report['runtime']['backend'] == 'tpu'
    physical_four(report)
    sources(report, base['files'] | overlay['files'])
    assert [event['case'] for event in report['events']] == case_names
    assert min(report['events'][0]['pressure_updates_per_rank']) >= 1
    assert min(report['events'][2]['pressure_updates_per_rank']) >= 1
    for current, previous in zip(report['events'], prior['events'], strict=True):
        ignore = {'seconds', 'input_sha256'}
        assert {k: v for k, v in current.items() if k not in ignore} == {
            k: v for k, v in previous.items() if k not in ignore}, current['case']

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
clis = [read(RESULTS / name) for name in ('trained-async.json', 'pipeline-trained.json')]
assert {k: v for k, v in clis[1].items() if k != 'experimental_pipeline_tiles'} == clis[0]
assert clis[1]['experimental_pipeline_tiles'] is True
for cli in clis:
    assert (cli['status'], cli['depth']) == ('solved', 20)
    assert cli['experimental_async_history'] and cli['replay_verified']
    assert cli['graph_sha256'] == digest(graph_bytes) and cli['weights_sha256'] == weights
    assert cli['initial_state_sha256'] == digest(initial_storage.tobytes())
    assert cli['scramble'] == [names[i] for i in scramble]
    assert cli['solution_moves'] == [names[i] for i in cli['solution_indices']]
    assert len(cli['solution_indices']) == cli['depth']
    state = list(initial)
    for index in cli['solution_indices']:
        state = [state[p] for p in permutations[index]]
    assert state == goal

benchmark = read(RESULTS / 'pipeline-benchmark.json')
assert benchmark['status'] == 'passed' and benchmark['candidate_slots'] == 524288
physical_four(benchmark)
expected_sources = base['files'] | overlay['files'] | {
    'validation/tpu_v5e4_pipeline_benchmark.py': file_hash(ROOT / 'validation/tpu_v5e4_pipeline_benchmark.py')}
sources(benchmark, expected_sources)
assert set(benchmark['runs']) == {'ring_tiled', 'ring_pipelined'}
for run in benchmark['runs'].values():
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 3
    assert min(run['timed_seconds']) > 0
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert abs(run['candidate_slots_per_second'] * run['median_seconds'] - 524288) < 1e-6
    assert run['independent_oracle']['winners'] == 1024
    assert run['independent_oracle']['target_counts'] == [256] * 4
assert benchmark['runs']['ring_tiled']['independent_oracle'] == (
    benchmark['runs']['ring_pipelined']['independent_oracle'])

receipt = {
    'status': 'verified', 'physical_devices': 4, 'async_history': async_reports,
    'transport_cases_per_implementation': 12, 'fixed_score_candidate_slots': 524288,
    'fixed_cases_equal_to_prior_except_timing_and_input_hash': case_names,
    'trained_cli_independently_replayed': True, 'trained_solution_depth': 20,
    'benchmark': {name: {'median_seconds': run['median_seconds'],
                         'candidate_slots_per_second': run['candidate_slots_per_second']}
                  for name, run in benchmark['runs'].items()},
    'base_overlay_sha256': base['archive_sha256'], 'pipeline_overlay_sha256': overlay['archive_sha256'],
    'verifier_sha256': file_hash(Path(__file__)),
    'scope': 'four physical v5e chips; synthetic fixed-score and trained replay only; '
             'does not establish end-to-end MultiGPU dispatcher parity or S1-S5 overlap',
}
(RESULTS / 'async-pipeline-verified.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2))
