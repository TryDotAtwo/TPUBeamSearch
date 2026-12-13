"""Verify the same-VM schedule comparison and independently replay its solution."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABEL = 'cb52a91e'
RESULTS = ROOT / f'test_results/v5e4-live-{LABEL}'
digest = lambda data: sha256(data).hexdigest()
file_hash = lambda path: digest(path.read_bytes())
package = json.loads((ROOT / f'test_results/v5e4-live-package-{LABEL}.json').read_text())
manifest = json.loads((RESULTS / 'direct-download-manifest.json').read_text())
overlay = ROOT / f'.local/tpubeam-live-{LABEL}.tar.gz'
base = ROOT / '.local/tpubeam-fp16-precise-03b9e6a7.tar.gz'
assert file_hash(overlay) == package['archive_sha256']
assert file_hash(base) == package['base_sha256']
assert file_hash(ROOT / 'validation/tpu_v5e4_live_runner.sh') == package['runner_sha256']
with tarfile.open(overlay, 'r:gz') as tar:
    for name, expected in package['files'].items():
        assert digest(tar.extractfile(name).read()) == expected, name
for name in ('base-source-check.log', 'overlay-source-check.log'):
    rows = (RESULTS / name).read_text().splitlines()
    assert rows and all(row.endswith(': OK') for row in rows), name
    if name.startswith('overlay'):
        assert len(rows) == len(package['files'])
for name in ('bootstrap-exit-code', 'supervisor-exit-code', 'fixed-reference.exit',
             'fixed-live.exit', 'cli-reference.exit', 'cli-live.exit'):
    assert (RESULTS / name).read_text().strip() == '0', name
assert (RESULTS / 'stage').read_text().strip() == 'complete'
for name in ('base-source-check.log', 'overlay-source-check.log', 'stage', 'bootstrap-exit-code',
             'supervisor-exit-code', 'fixed-reference.exit', 'fixed-live.exit', 'cli-reference.exit',
             'cli-live.exit', 'fixed-reference.json', 'fixed-live.json', 'cli-reference.json',
             'cli-live.json', 'cli-reference-wall-seconds', 'cli-live-wall-seconds'):
    assert manifest[name]['status'] == 'downloaded' and manifest[name]['sha256'] == file_hash(RESULTS / name), name

fixed = {label: json.loads((RESULTS / f'fixed-{label}.json').read_text())
         for label in ('reference', 'live')}
case_names = ['all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
for label, report in fixed.items():
    assert report['status'] == 'passed' and report['ranks'] == 4
    assert (report['parent_capacity_per_rank'], report['candidate_batch'], report['bank_capacity'],
            report['beam_width']) == (65536, 32, 2048, 1024)
    assert report['saturated_scores'] and report['tied_winner_scores']
    assert [event['case'] for event in report['events']] == case_names
    assert min(report['events'][0]['pressure_updates_per_rank']) >= 1
    assert min(report['events'][2]['pressure_updates_per_rank']) >= 1
    devices = report['runtime']['devices']
    assert report['runtime']['backend'] == 'tpu' and len(devices) == 4
    assert len({d['id'] for d in devices}) == 4
    assert all(d['kind'].lower() in ('tpu v5 lite', 'tpu v5e') for d in devices)
    for name, expected in package['files'].items():
        if name.startswith('src/') or name in ('validation/tpu_v5e4_fixed_depth.py', 'tests/test_beam_hash.py'):
            assert report['source_sha256'][name] == expected, (label, name)
for left, right in zip(fixed['reference']['events'], fixed['live']['events'], strict=True):
    assert {k: v for k, v in left.items() if k != 'seconds'} == {
        k: v for k, v in right.items() if k != 'seconds'}, left['case']
assert fixed['reference']['initial_input_sha256'] == fixed['live']['initial_input_sha256']

bundle = ROOT / '.local/megaminx-native-20261114.tar.gz'
with tarfile.open(base, 'r:gz') as tar:
    assert digest(tar.extractfile('.local/megaminx-native-20261114.tar.gz').read()) == file_hash(bundle)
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
cli = {label: json.loads((RESULTS / f'cli-{label}.json').read_text(encoding='utf-8'))
       for label in ('reference', 'live')}
assert cli['reference'] == cli['live']
for label, report in cli.items():
    assert (report['status'], report['depth']) == ('solved', 20)
    assert report['graph_sha256'] == digest(graph_bytes) and report['weights_sha256'] == weights
    assert report['initial_state_sha256'] == digest(initial_storage.tobytes())
    assert report['scramble'] == [names[i] for i in scramble]
    for key, expected in {'beam_width': 16384, 'parent_capacity_per_rank': 4096,
                          'parent_batch': 4, 'inference_batch': 128, 'bank_capacity': 8192,
                          'resident_shards_per_rank': 2, 'scoring_precision': 'fp16_precise',
                          'zobrist_scheme': 'numpy', 'zobrist_seed': 20261115}.items():
        assert report[key] == expected, (label, key)
    assert report['solution_moves'] == [names[i] for i in report['solution_indices']]
    assert len(report['solution_indices']) == report['depth'] and report['replay_verified']
    replay = list(initial)
    for index in report['solution_indices']:
        replay = [replay[p] for p in permutations[index]]
    assert replay == goal
receipt = {'status': 'verified', 'physical_devices': 4, 'fixed_score_candidates': 524288,
           'fixed_cases': case_names, 'fixed_case_fields_equal_excluding_timing': True,
           'fixed_next_depth_seconds': {label: fixed[label]['events'][1]['seconds'] for label in fixed},
           'fixed_timing_scope': 'one warmed executable call including input/output transfers and host checks; '
                                 '256 live parents per rank, capacity 65536, fixed scores',
           'trained_cli_outputs_identical': True, 'trained_cli_replayed': True,
           'trained_cli_wall_seconds_including_compilation': {
               label: int((RESULTS / f'cli-{label}-wall-seconds').read_text()) for label in cli},
           'scope': 'two TPU schedules on four physical v5e; not full MultiGPU dispatcher parity or benchmark',
           'package_sha256': package['archive_sha256'], 'base_sha256': package['base_sha256'],
           'verifier_sha256': file_hash(Path(__file__))}
(RESULTS / 'verified.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2))
