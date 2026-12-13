"""Verify a four-chip scorer trace and independently replay CLI solutions."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABEL = '61af9d2c'
RESULTS = ROOT / f'test_results/v5e4-stages-{LABEL}'
digest = lambda p: sha256(p.read_bytes()).hexdigest()
package = json.loads((ROOT / f'test_results/v5e4-stages-package-{LABEL}.json').read_text())
assert digest(ROOT / f'.local/tpubeam-stages-{LABEL}.tar.gz') == package['archive_sha256']
for check, expected in (('overlay-source-check.log', len(package['files'])),):
    rows = (RESULTS / check).read_text().splitlines()
    assert len(rows) == expected and all(row.endswith(': OK') for row in rows)
assert (RESULTS / 'base-source-check.log').read_text().splitlines()
assert all(row.endswith(': OK') for row in (RESULTS / 'base-source-check.log').read_text().splitlines())
for name in ('bootstrap-exit-code', 'supervisor-exit-code', 'layers.exit', 'cli-numpy.exit', 'cli-native.exit'):
    assert (RESULTS / name).read_text().strip() == '0', name
assert (RESULTS / 'stage').read_text().strip() == 'complete'
report = json.loads((RESULTS / 'layers.json').read_text())
assert report['platform'] == 'tpu' and report['parents'] == 512 and report['parents_per_device'] == 128
assert len(report['devices']) == 4 and len({d['id'] for d in report['devices']}) == 4
assert all(d['kind'] == 'TPU v5 lite' for d in report['devices'])
assert report['integrated_vs_instrumented_logits_mismatches'] == 0
assert report['result_sha256'] == digest(RESULTS / 'layers.npz')
for key, source in (('driver', 'validation/compare_fp16_stages.py'),
                    ('production', 'src/tpu_beam_search/stream1_fp16_bitround.py'),
                    ('rounding', 'src/tpu_beam_search/fp16_rounding.py')):
    assert report['source_hashes'][key] == package['files'][source]

fixture = ROOT / 'test_results/native-cuda-stages-20261115'
cpu_file = ROOT / 'test_results/fp16-stage-cpu-20261115/stages.npz'
prior_file = ROOT / 'test_results/v5e4-fp16-03b9e6a7/bitround-scoring.npz'
assert report['input_hashes']['cpu_reference'] == digest(cpu_file)
assert report['input_hashes']['prior_tpu'] == digest(prior_file)
metrics, triplets = {}, {}
with np.load(RESULTS / 'layers.npz') as measured, np.load(cpu_file) as cpu, np.load(prior_file) as prior:
    assert np.array_equal(prior['indices'][:512], np.arange(512))
    assert measured['scores'].shape == (512, 24)
    score_differences = int(np.count_nonzero(measured['scores'] != prior['scores'][:512]))
    assert score_differences == report['scores_different_from_prior_tpu']
    for name in ('input', 'hidden', 'residual0', 'residual1', 'residual2'):
        cuda = np.fromfile(fixture / 'stages' / (name + '.bin'), '<u2').reshape(measured[name].shape)
        host, tpu = cpu[name], measured[name]
        difference = cuda != tpu
        metrics[name] = {'elements': int(difference.size), 'key_mismatches': int(difference.sum()),
                         'rows_with_mismatch': int(np.any(difference, axis=1).sum())}
        triplets[name] = {
            'all_equal': int(np.count_nonzero((cuda == host) & (host == tpu))),
            'cpu_tpu_equal_cuda_differs': int(np.count_nonzero((host == tpu) & (cuda != host))),
            'cuda_cpu_equal_tpu_differs': int(np.count_nonzero((cuda == host) & (tpu != cuda))),
            'cuda_tpu_equal_cpu_differs': int(np.count_nonzero((cuda == tpu) & (host != cuda))),
            'all_different': int(np.count_nonzero((cuda != host) & (cuda != tpu) & (host != tpu))),
        }
assert metrics == report['stage_comparisons_vs_cuda']
assert triplets == report['three_way_stage_partitions']

bundle = ROOT / '.local/megaminx-native-20261114.tar.gz'
assert digest(bundle) == report['input_hashes']['bundle']
with tarfile.open(bundle, 'r:gz') as archive:
    graph_bytes = archive.extractfile('puzzle_info.json').read()
    graph = json.loads(graph_bytes)
    model_hashes = {member.name.removeprefix('weights/'): sha256(archive.extractfile(member).read()).hexdigest()
                    for member in archive.getmembers() if member.isfile() and member.name.startswith('weights/')}
names, permutations, goal = list(graph['generators']), list(graph['generators'].values()), graph['central_state']
scramble = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)
scrambled = list(goal)
for index in scramble:
    scrambled = [scrambled[p] for p in permutations[index]]
initial = np.zeros(128, dtype=np.uint8)
initial[:len(scrambled)] = scrambled
expected = {'beam_width': 16384, 'max_depth': 26, 'parent_batch': 4,
            'parent_capacity_per_rank': 4096, 'inference_batch': 128, 'bank_capacity': 8192,
            'resident_shards_per_rank': 2, 'scoring_precision': 'fp16_precise',
            'weights_conversion': 'fp16_to_float32_preserving_values', 'model_family': 'native_mlp'}
cli_results = {}
for scheme, seed in (('numpy', 20261115), ('native', 3235823838)):
    path = RESULTS / ('cli-' + scheme + '.json')
    result = json.loads(path.read_text())
    for key, value in expected.items():
        assert result[key] == value, (scheme, key, result[key], value)
    assert result['zobrist_scheme'] == scheme and result['zobrist_seed'] == seed
    assert result['graph_sha256'] == sha256(graph_bytes).hexdigest()
    assert result['weights_sha256'] == model_hashes
    assert result['scramble'] == [names[index] for index in scramble]
    assert result['initial_state_sha256'] == sha256(initial.tobytes()).hexdigest()
    assert result['status'] in ('solved', 'depth_limit')
    solved = result['status'] == 'solved'
    if solved:
        moves = result['solution_indices']
        assert len(moves) == result['depth'] and result['solution_moves'] == [names[i] for i in moves]
        replay = list(scrambled)
        for index in moves:
            assert 0 <= index < len(permutations)
            replay = [replay[p] for p in permutations[index]]
        assert replay == goal and result['replay_verified']
    cli_results[scheme] = {'status': result['status'], 'depth': result['depth'],
                           'independent_replay': solved, 'result_sha256': digest(path)}
receipt = {'status': 'verified', 'scope': '512 fixed parents on four physical v5e chips; '
           'two full CLI searches with replay where solved; not full CUDA dispatcher/NCCL parity',
           'stage_comparisons_vs_cuda': metrics, 'three_way_stage_partitions': triplets,
           'score_values_different_from_prior_tpu': score_differences, 'cli': cli_results,
           'package_sha256': package['archive_sha256'], 'verifier_sha256': digest(Path(__file__))}
with (RESULTS / 'verified.json').open('x', encoding='utf-8') as output:
    json.dump(receipt, output, indent=2)
    output.write('\n')
print(json.dumps(receipt, indent=2))
