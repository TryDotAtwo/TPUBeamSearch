"""Independently verify source binding, fixed-parent scores, and any search path."""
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
package = json.loads((ROOT / 'test_results/v5e4-fp16-package-03b9e6a7.json').read_text())
overlay = json.loads((ROOT / 'test_results/v5e4-fp16-overlay-package-03b9e6a7.json').read_text())
assert digest(ROOT / '.local/tpubeam-fp16-precise-03b9e6a7.tar.gz') == package['archive_sha256']
assert digest(ROOT / '.local/tpubeam-fp16-overlay-03b9e6a7.tar.gz') == overlay['archive_sha256']
check_lines = (RESULTS / 'source-check.log').read_text().splitlines()
assert len(check_lines) == len(package['files']) and all(x.endswith(': OK') for x in check_lines)
overlay_lines = (RESULTS / 'overlay-check.log').read_text().splitlines()
assert len(overlay_lines) == len(overlay['files']) and all(x.endswith(': OK') for x in overlay_lines)
source_files = dict(package['files'], **overlay['files'])
model = ROOT / '.local/megaminx-native-20261114.tar.gz'
assert digest(model) == package['files']['.local/megaminx-native-20261114.tar.gz']
with tarfile.open(model, 'r:gz') as archive:
    graph_bytes = archive.extractfile('puzzle_info.json').read()
graph = json.loads(graph_bytes)
names = list(graph['generators'])
generators = list(graph['generators'].values())
goal = list(graph['central_state'])
assert len(goal) == 120 and len(generators) == 24
assert all(sorted(move) == list(range(120)) for move in generators)

assert (RESULTS / 'scoring.exit').read_text().strip() == '0'
report = json.loads((RESULTS / 'scoring.json').read_text())
assert report['status'] == 'measured' and report['platform'] == 'tpu'
assert report['parents'] == 4096 and report['candidates'] == 98304
assert [d['id'] for d in report['devices']] == [0, 1, 2, 3]
assert all(d['kind'] == 'TPU v5 lite' for d in report['devices'])
assert report['result_sha256'] == digest(RESULTS / 'scoring.npz')
assert report['source_hashes']['candidate_sha256'] == source_files['src/tpu_beam_search/stream1_fp16_precise.py']
assert report['source_hashes']['driver_sha256'] == package['files']['validation/compare_fp16_precise.py']
fixture = ROOT / 'test_results/native-cuda-megaminx-wide-20261114'
tpu_baseline = ROOT / 'test_results/v5e4-suite-ecd8fac3/trained-megaminx-precision.npz'
with np.load(RESULTS / 'scoring.npz') as current, np.load(fixture / 'scores.npz') as cuda, np.load(tpu_baseline) as old:
    indices, scores, keys = current['indices'], current['scores'], current['keys']
    assert np.array_equal(indices, np.arange(4096))
    assert scores.shape == keys.shape == (4096, 24) and np.isfinite(scores).all()
    assert np.array_equal(keys, np.rint(np.clip(scores, 0, 300) * 1024).astype(np.uint32))
    widths = (80, 1024, 4096, 16384)
    comparisons = {
        'cuda_fp16_vs_candidate': metrics(cuda['cuda_fp16_scores'], scores, cuda['cuda_fp16_keys'], keys, widths),
        'cuda_fp16_vs_tpu_bf16': metrics(cuda['cuda_fp16_scores'], old['logits'], cuda['cuda_fp16_keys'], old['keys'], widths),
        'cuda_bf16_vs_candidate': metrics(cuda['cuda_bf16_scores'], scores, cuda['cuda_bf16_keys'], keys, widths),
    }
assert comparisons == report['comparisons']
scramble = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)
search_rc = int((RESULTS / 'search.exit').read_text().strip())
search_receipt = {'process_exit': search_rc, 'verified_solution': False}
if search_rc == 0:
    search = json.loads((RESULTS / 'search.json').read_text())
    assert search['status'] == 'passed' and search['search_status'] in ('solved', 'depth_limit')
    assert search['scoring_precision'] == 'fp16_precise' and search['beam'] == 16384
    assert search['parent_capacity_per_rank'] == 4096 and search['bank_capacity'] == 8192
    assert search['resident_shards_per_rank'] == 2 and search['inference_batch'] == 128
    assert search['graph_sha256'] == sha256(graph_bytes).hexdigest()
    assert search['graph']['scramble'] == [names[index] for index in scramble]
    assert [d['id'] for d in search['runtime']['devices']] == [0, 1, 2, 3]
    for name, expected in search['source_sha256'].items():
        assert source_files[name] == expected, name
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
        search_receipt['verified_solution'] = True
    search_receipt.update(status=search['search_status'], depth=search['depth'],
                          result_sha256=digest(RESULTS / 'search.json'))
overflow_rc = int((RESULTS / 'overflow.exit').read_text().strip())
overflow_receipt = {'process_exit': overflow_rc}
if (RESULTS / 'overflow.json').exists():
    overflow = json.loads((RESULTS / 'overflow.json').read_text())
    assert overflow['source_sha256'] == source_files['src/tpu_beam_search/stream1_fp16_precise.py']
    assert overflow['driver_sha256'] == source_files['validation/tpu_v5e4_fp16_overflow.py']
    overflow_receipt.update(status=overflow['status'], result_sha256=digest(RESULTS / 'overflow.json'))
receipt = {'status': 'verified',
           'scope': 'Four physical v5e, one fixed-parent numerical comparison and one '
                    'trained Megaminx search; not full CUDA dispatcher or NCCL parity',
           'scoring_sha256': digest(RESULTS / 'scoring.json'), 'comparisons': comparisons,
           'search': search_receipt, 'overflow_edge': overflow_receipt,
           'source_package_sha256': package['archive_sha256'], 'overlay_sha256': overlay['archive_sha256'],
           'verifier_sha256': digest(Path(__file__))}
with (RESULTS / 'verified.json').open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
