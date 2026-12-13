"""Verify the four-v5e whole-ring results and independently replay Megaminx."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABEL = '5e11f1e1'
RESULTS = ROOT / f'test_results/v5e4-flex-{LABEL}'
PRIOR = ROOT / 'test_results/v5e4-integrated-c4d90e71'
digest = lambda data: sha256(data).hexdigest()
file_hash = lambda path: digest(path.read_bytes())
package = json.loads((ROOT / f'test_results/v5e4-flex-package-{LABEL}.json').read_text())
manifest = json.loads((RESULTS / 'direct-download-manifest.json').read_text())
assert json.loads((PRIOR / 'verified.json').read_text())['status'] == 'verified'
overlay = ROOT / f'.local/tpubeam-flex-{LABEL}.tar.gz'
base = ROOT / '.local/tpubeam-fp16-precise-03b9e6a7.tar.gz'
assert file_hash(overlay) == package['archive_sha256']
assert file_hash(base) == package['base_sha256']
assert file_hash(ROOT / 'validation/tpu_v5e4_flex_runner.sh') == package['runner_sha256']
with tarfile.open(overlay, 'r:gz') as tar:
    for name, expected in package['files'].items():
        assert digest(tar.extractfile(name).read()) == expected, name
for name in ('base-source-check.log', 'overlay-source-check.log'):
    rows = (RESULTS / name).read_text().splitlines()
    assert rows and all(row.endswith(': OK') for row in rows), name
    if name.startswith('overlay'):
        assert len(rows) == len(package['files'])
names = ('base-source-check.log', 'overlay-source-check.log', 'stage', 'bootstrap-exit-code',
         'supervisor-exit-code', 'transport-512.exit', 'transport-4096.exit',
         'ring-pressure.exit', 'ring-large.exit', 'trained-search.exit',
         'transport-512.json', 'transport-4096.json', 'ring-pressure.json', 'ring-large.json',
         'trained-search.json', 'trained-search-wall-seconds', 'depth-stop.log', 'depth-stop.exit',
         'depth-stop-source.sha256', 'solved-1024.json', 'solved-1024.exit',
         'solved-overflow.json', 'solved-overflow.exit', 'defaults-source.sha256',
         'solved-api-default.json', 'solved-api-default.exit',
         'trained-default.json', 'trained-default.exit', 'trained-default-wall-seconds',
         'defaults-beam-search-api.py', 'defaults-cli.py',
         'first-overflow.json', 'first-overflow.exit', 'fixed-benchmark.json', 'fixed-benchmark.exit')
for name in names:
    assert manifest[name]['status'] == 'downloaded' and manifest[name]['sha256'] == file_hash(RESULTS / name), name
for name in ('bootstrap-exit-code', 'supervisor-exit-code', 'transport-512.exit',
             'transport-4096.exit', 'ring-pressure.exit', 'ring-large.exit', 'trained-search.exit'):
    assert (RESULTS / name).read_text().strip() == '0', name
for name in ('solved-1024.exit', 'solved-overflow.exit', 'solved-api-default.exit',
             'trained-default.exit', 'first-overflow.exit', 'fixed-benchmark.exit'):
    assert (RESULTS / name).read_text().strip() == '0', name
# The remote printf lost the backslash in its format string through SSH,
# yielding literal "0n". Its final, independently parsed report must also pass.
assert (RESULTS / 'depth-stop.exit').read_text().strip() == '0n'
assert (RESULTS / 'depth-stop-source.sha256').read_text().split()[0] == file_hash(
    ROOT / 'validation/tpu_v5e4_flex_depth_stop.py')
depth_stop = json.loads((RESULTS / 'depth-stop.log').read_text().splitlines()[-1])
assert depth_stop['status'] == 'passed' and len({d['id'] for d in depth_stop['devices']}) == 4
assert [(event['mode'], event['solution_moves'], event['origin_parent'], event['solution_records'])
        for event in depth_stop['events']] == [
    ('early', [1, 1], 0, 1), ('depth', [1], 1, 2),
    ('ring_one', [1], 1, 2), ('ring_two', [1], 1, 2)]
solved = json.loads((RESULTS / 'solved-1024.json').read_text())
overflow = json.loads((RESULTS / 'solved-overflow.json').read_text())
for report in (solved, overflow):
    assert report['status'] == 'passed'
    assert len({d['id'] for d in report['runtime']['devices']}) == 4
    assert report['source_sha256']['validation/tpu_v5e4_solved_capacity.py'] == file_hash(
        ROOT / 'validation/tpu_v5e4_solved_capacity.py')
    for name, expected in package['files'].items():
        if name.startswith('src/'):
            assert report['source_sha256'][name] == expected, name
assert solved['solved_capacity_per_rank'] == 1024 and solved['replayed_unique_roots'] == 4096
assert solved['parents_per_rank'] == 1024 and solved['depth'] == 1 and not solved['expect_overflow']
assert overflow['solved_capacity_per_rank'] == 128 and overflow['observed_overflow']
assert 'solved-record capacity' in overflow['error'] and overflow['expect_overflow']
default_hashes = {line.split(maxsplit=1)[1].lstrip('*'): line.split(maxsplit=1)[0]
                  for line in (RESULTS / 'defaults-source.sha256').read_text().splitlines()}
for original, downloaded in (('src/tpu_beam_search/beam_search_api.py', 'defaults-beam-search-api.py'),
                             ('src/tpu_beam_search/cli.py', 'defaults-cli.py')):
    assert file_hash(RESULTS / downloaded) == default_hashes[original]
for name in ('validation/tpu_v5e4_flex_solved.py', 'validation/tpu_v5e4_solved_capacity.py',
             'validation/tpu_v5e4_flex_defaults.sh'):
    assert file_hash(ROOT / name) == default_hashes[name], name
solved_default = json.loads((RESULTS / 'solved-api-default.json').read_text())
assert solved_default['status'] == 'passed' and solved_default['solved_capacity_per_rank'] == 1024
assert solved_default['replayed_unique_roots'] == 4096 and not solved_default['expect_overflow']
assert len({d['id'] for d in solved_default['runtime']['devices']}) == 4
for name, expected in package['files'].items():
    if name.startswith('src/'):
        assert solved_default['source_sha256'][name] == default_hashes.get(name, expected), name
trained_default = json.loads((RESULTS / 'trained-default.json').read_text(encoding='utf-8'))
assert trained_default['solved_capacity_per_rank'] == 1024
assert {k: v for k, v in trained_default.items() if k != 'solved_capacity_per_rank'} == {
    k: v for k, v in json.loads((RESULTS / 'trained-search.json').read_text(encoding='utf-8')).items()
    if k != 'solved_capacity_per_rank'}
first_overflow = json.loads((RESULTS / 'first-overflow.json').read_text())
assert first_overflow['status'] == 'passed' and first_overflow['mode'] == 'first'
assert first_overflow['solved_capacity_per_rank'] == 128
assert first_overflow['attempted_counts'] == [256] * 4 and first_overflow['overflow_ranks'] == [0, 1, 2, 3]
assert first_overflow['solution_indices'] == [0] and first_overflow['solution_replayed']
assert (first_overflow['origin_rank'], first_overflow['origin_parent']) == (0, 0)
assert len({d['id'] for d in first_overflow['runtime']['devices']}) == 4
first_overrides = {
    'src/tpu_beam_search/beam_search_api.py': RESULTS / 'first-beam-search-api.py',
    'src/tpu_beam_search/beam_reflection.py': RESULTS / 'first-beam-reflection.py',
    'src/tpu_beam_search/cli.py': RESULTS / 'first-cli.py',
}
for name, expected in package['files'].items():
    if name.startswith('src/'):
        assert first_overflow['source_sha256'][name] == (
            file_hash(first_overrides[name]) if name in first_overrides else expected), name
for name in ('validation/tpu_v5e4_flex_first_overflow.py', 'validation/tpu_v5e4_solved_capacity.py'):
    assert first_overflow['source_sha256'][name] == file_hash(ROOT / name), name
benchmark = json.loads((RESULTS / 'fixed-benchmark.json').read_text())
assert benchmark['status'] == 'passed' and benchmark['candidate_slots'] == 524288
assert benchmark['parent_capacity_per_rank'] == 65536 and benchmark['moves'] == 2
assert benchmark['parent_batch'] == 16 and benchmark['bank_capacity'] == 2048 and benchmark['beam_width'] == 1024
assert len({d['id'] for d in benchmark['runtime']['devices']}) == 4
for name, expected in package['files'].items():
    if name.startswith('src/'):
        assert benchmark['source_sha256'][name] == (
            file_hash(first_overrides[name]) if name in first_overrides else expected), name
for name in ('validation/tpu_v5e4_flex_fixed_benchmark.py', 'validation/tpu_v5e4_fixed_depth.py',
             'tests/test_beam_hash.py'):
    assert benchmark['source_sha256'][name] == file_hash(ROOT / name), name
for run in benchmark['runs'].values():
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 3 and min(run['timed_seconds']) > 0
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert abs(run['candidate_slots_per_second'] * run['median_seconds'] - 524288) < 1e-6
    assert run['independent_oracle']['winners'] == 1024
    assert run['independent_oracle']['target_counts'] == [256] * 4
assert benchmark['runs']['legacy']['independent_oracle'] == benchmark['runs']['ring_tiled']['independent_oracle']
assert (RESULTS / 'stage').read_text().strip() == 'complete'
transport = {}
for capacity in (512, 4096):
    report = json.loads((RESULTS / f'transport-{capacity}.json').read_text())
    assert report['status'] == 'passed' and report['capacity'] == capacity and len(report['events']) == 24
    assert len({d['id'] for d in report['runtime']['devices']}) == 4
    assert all(d['kind'].lower() in ('tpu v5 lite', 'tpu v5e') for d in report['runtime']['devices'])
    assert {event['implementation'] for event in report['events']} == {'whole', 'tiled'}
    transport[capacity] = {'cases': len(report['events']), 'ranks': 4}
large = json.loads((RESULTS / 'ring-large.json').read_text())
small = json.loads((RESULTS / 'ring-pressure.json').read_text())
old = json.loads((PRIOR / 'fixed-integrated.json').read_text())
case_names = ['all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
for report, expected_capacity in ((small, 4096), (large, 65536)):
    assert report['status'] == 'passed' and report['ranks'] == 4
    assert report['parent_capacity_per_rank'] == expected_capacity
    assert report['runtime']['backend'] == 'tpu'
    assert len({d['id'] for d in report['runtime']['devices']}) == 4
    assert [event['case'] for event in report['events']] == case_names
    assert min(report['events'][0]['pressure_updates_per_rank']) >= 1
    assert min(report['events'][2]['pressure_updates_per_rank']) >= 1
for name, expected in package['files'].items():
    if name.startswith('src/') or name in ('validation/tpu_v5e4_fixed_depth.py', 'tests/test_beam_hash.py'):
        assert large['source_sha256'][name] == expected, name
for left, right in zip(large['events'], old['events'], strict=True):
    assert {k: v for k, v in left.items() if k not in ('seconds', 'input_sha256')} == {
        k: v for k, v in right.items() if k not in ('seconds', 'input_sha256')}, left['case']
bundle = ROOT / '.local/megaminx-native-20261114.tar.gz'
with tarfile.open(base, 'r:gz') as tar:
    assert digest(tar.extractfile('.local/megaminx-native-20261114.tar.gz').read()) == file_hash(bundle)
with tarfile.open(bundle, 'r:gz') as tar:
    graph_bytes = tar.extractfile('puzzle_info.json').read()
    graph = json.loads(graph_bytes)
    weights = {m.name.removeprefix('weights/'): digest(tar.extractfile(m).read())
               for m in tar.getmembers() if m.isfile() and m.name.startswith('weights/')}
names_, permutations, goal = list(graph['generators']), list(graph['generators'].values()), graph['central_state']
scramble = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)
initial = list(goal)
for index in scramble:
    initial = [initial[p] for p in permutations[index]]
initial_storage = np.zeros(128, np.uint8)
initial_storage[:len(initial)] = initial
cli = json.loads((RESULTS / 'trained-search.json').read_text(encoding='utf-8'))
prior_cli = json.loads((PRIOR / 'cli-integrated.json').read_text(encoding='utf-8'))
experimental = {'experimental_ring_slots': 4, 'experimental_live_schedule': True,
                'experimental_tiled_transport': True}
assert all(cli[k] == value for k, value in experimental.items())
assert {k: v for k, v in cli.items() if k not in experimental} == prior_cli
assert (cli['status'], cli['depth']) == ('solved', 20)
assert cli['graph_sha256'] == digest(graph_bytes) and cli['weights_sha256'] == weights
assert cli['initial_state_sha256'] == digest(initial_storage.tobytes())
assert cli['scramble'] == [names_[i] for i in scramble]
assert cli['solution_moves'] == [names_[i] for i in cli['solution_indices']]
assert len(cli['solution_indices']) == cli['depth'] and cli['replay_verified']
replay = list(initial)
for index in cli['solution_indices']:
    replay = [replay[p] for p in permutations[index]]
assert replay == goal
receipt = {'status': 'verified', 'physical_devices': 4, 'transport': transport,
           'fixed_score_candidates': 524288, 'fixed_cases': case_names,
           'fixed_case_fields_equal_to_prior_except_timing_and_input_padding_hash': True,
           'trained_cli_outputs_equal_to_prior_except_new_flags': True,
           'trained_cli_independently_replayed': True,
           'trained_cli_wall_seconds_including_compilation': int((RESULTS / 'trained-search-wall-seconds').read_text()),
           'depth_stop': {'early_moves': 2, 'full_depth_moves': 1, 'ring_slots_checked': [1, 2]},
           'solved_arena': {'capacity_per_rank': 1024, 'unique_roots_replayed': 4096,
                            'overflow_capacity_per_rank': 128, 'overflow_detected': True},
           'new_api_default_replayed_unique_roots': 4096,
           'trained_cli_default_equal_to_previous_except_capacity': True,
           'trained_cli_default_wall_seconds_including_compilation': int(
               (RESULTS / 'trained-default-wall-seconds').read_text()),
           'first_mode_overflow_ranks': first_overflow['overflow_ranks'],
           'first_mode_attempted_counts': first_overflow['attempted_counts'],
           'fixed_score_warm_median_seconds': {k: v['median_seconds'] for k, v in benchmark['runs'].items()},
           'fixed_score_warm_candidate_slots_per_second': {
               k: v['candidate_slots_per_second'] for k, v in benchmark['runs'].items()},
           'scope': 'experimental whole ring and tiled DMA on four physical v5e; '
                    'not full MultiGPU dispatcher parity, stage overlap, peak memory proof or end-to-end benchmark',
           'package_sha256': package['archive_sha256'], 'base_sha256': package['base_sha256'],
           'verifier_sha256': file_hash(Path(__file__))}
(RESULTS / 'verified.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2))
