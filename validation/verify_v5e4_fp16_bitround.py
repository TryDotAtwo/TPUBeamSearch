"""Independently verify the physical TPU bit-rounding follow-up and replay."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-fp16-03b9e6a7'
sys.path.insert(0, str(ROOT / 'validation'))
from compare_native_megaminx_scores import metrics

digest = lambda path: sha256(path.read_bytes()).hexdigest()
base = json.loads((ROOT / 'test_results/v5e4-fp16-package-03b9e6a7.json').read_text())
overlay = json.loads((ROOT / 'test_results/v5e4-fp16-overlay-package-03b9e6a7.json').read_text())
bitround = json.loads((ROOT / 'test_results/v5e4-fp16-bitround-package-03b9e6a7.json').read_text())
assert digest(ROOT / '.local/tpubeam-fp16-bitround-03b9e6a7.tar.gz') == bitround['archive_sha256']
checks = (RESULTS / 'bitround-source-check.log').read_text().splitlines()
assert len(checks) == len(bitround['files']) and all(row.endswith(': OK') for row in checks)
files = dict(base['files'], **overlay['files'], **bitround['files'])
assert (RESULTS / 'bitround-probe.exit').read_text().strip() == '0'
probe = json.loads((RESULTS / 'bitround-probe.json').read_text())
assert probe['status'] == 'measured' and probe['inputs'] == 100057
assert probe['source_sha256'] == bitround['files']['src/tpu_beam_search/fp16_rounding.py']
assert probe['driver_sha256'] == bitround['files']['validation/tpu_v5e4_fp16_rounding_probe.py']
assert probe['arrays_sha256'] == digest(RESULTS / 'bitround-probe.npz')
with np.load(RESULTS / 'bitround-probe.npz') as data:
    inputs, saved = data['inputs'], data['expected']
    with np.errstate(over='ignore', invalid='ignore'):
        reference = inputs.astype(np.float16).astype(np.float32)
    assert np.array_equal(np.isnan(saved), np.isnan(reference))
    valid = ~np.isnan(reference)
    np.testing.assert_array_equal(saved[valid].view(np.uint32), reference[valid].view(np.uint32))
    for name in ('cast', 'reduce_precision', 'bitround'):
        result = data[name]
        differences = ((result.view(np.uint32) != reference.view(np.uint32)) & valid
                       | (np.isnan(result) != np.isnan(reference)))
        assert int(differences.sum()) == probe['methods'][name]['mismatches']
    assert probe['methods']['bitround']['mismatches'] == 0
assert (RESULTS / 'bitround-scoring.exit').read_text().strip() == '0'
scores_report = json.loads((RESULTS / 'bitround-scoring.json').read_text())
assert scores_report['status'] == 'measured' and scores_report['platform'] == 'tpu'
assert scores_report['parents'] == 4096 and scores_report['candidates'] == 98304
assert [d['id'] for d in scores_report['devices']] == [0, 1, 2, 3]
assert all(d['kind'] == 'TPU v5 lite' for d in scores_report['devices'])
assert scores_report['result_sha256'] == digest(RESULTS / 'bitround-scoring.npz')
assert scores_report['source_hashes']['candidate_sha256'] == files['src/tpu_beam_search/stream1_fp16_bitround.py']
assert scores_report['source_hashes']['rounding_sha256'] == files['src/tpu_beam_search/fp16_rounding.py']
assert scores_report['source_hashes']['driver_sha256'] == files['validation/compare_fp16_bitround.py']
fixture = ROOT / 'test_results/native-cuda-megaminx-wide-20261114/scores.npz'
baseline = ROOT / 'test_results/v5e4-suite-ecd8fac3/trained-megaminx-precision.npz'
with np.load(RESULTS / 'bitround-scoring.npz') as current, np.load(fixture) as cuda, np.load(baseline) as old:
    scores, keys = current['scores'], current['keys']
    assert np.array_equal(current['indices'], np.arange(4096))
    assert scores.shape == keys.shape == (4096, 24) and np.isfinite(scores).all()
    assert np.array_equal(keys, np.rint(np.clip(scores, 0, 300) * 1024).astype(np.uint32))
    widths = (80, 1024, 4096, 16384)
    comparisons = {
        'cuda_fp16_vs_candidate': metrics(cuda['cuda_fp16_scores'], scores, cuda['cuda_fp16_keys'], keys, widths),
        'cuda_fp16_vs_tpu_bf16': metrics(cuda['cuda_fp16_scores'], old['logits'], cuda['cuda_fp16_keys'], old['keys'], widths),
        'cuda_bf16_vs_candidate': metrics(cuda['cuda_bf16_scores'], scores, cuda['cuda_bf16_keys'], keys, widths),
    }
assert comparisons == scores_report['comparisons']
assert (RESULTS / 'bitround-search.exit').read_text().strip() == '0'
search = json.loads((RESULTS / 'bitround-search.json').read_text())
assert search['status'] == 'passed' and search['search_status'] in ('solved', 'depth_limit')
assert search['scoring_precision'] == 'fp16_bitround_experimental' and search['beam'] == 16384
assert search['parent_capacity_per_rank'] == 4096 and search['bank_capacity'] == 8192
assert search['resident_shards_per_rank'] == 2 and search['inference_batch'] == 128
assert [d['id'] for d in search['runtime']['devices']] == [0, 1, 2, 3]
for name, expected in search['source_sha256'].items():
    assert files[name] == expected, name
model = ROOT / '.local/megaminx-native-20261114.tar.gz'
assert digest(model) == base['files']['.local/megaminx-native-20261114.tar.gz']
with tarfile.open(model, 'r:gz') as archive:
    graph_bytes = archive.extractfile('puzzle_info.json').read()
graph = json.loads(graph_bytes)
names = list(graph['generators'])
generators = list(graph['generators'].values())
goal = list(graph['central_state'])
scramble = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)
assert search['graph_sha256'] == sha256(graph_bytes).hexdigest()
assert search['graph']['scramble'] == [names[index] for index in scramble]
verified_solution = False
if search['search_status'] == 'solved':
    state = goal.copy()
    for index in scramble:
        state = [state[position] for position in generators[index]]
    moves = search['solution_indices']
    assert len(moves) == search['depth']
    assert search['solution_moves'] == [names[index] for index in moves]
    for index in moves:
        state = [state[position] for position in generators[index]]
    assert state == goal and search['replay_verified']
    verified_solution = True
receipt = {'status': 'verified', 'scope': 'Four physical v5e, scalar rounding corpus, '
           'fixed-parent score comparison, one trained Megaminx search and independent replay; '
           'not full CUDA dispatcher or NCCL parity',
           'probe': probe['methods'], 'comparisons': comparisons,
           'search': {'status': search['search_status'], 'depth': search['depth'],
                      'verified_solution': verified_solution,
                      'result_sha256': digest(RESULTS / 'bitround-search.json')},
           'package_sha256': bitround['archive_sha256'], 'verifier_sha256': digest(Path(__file__))}
with (RESULTS / 'verified-bitround.json').open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
