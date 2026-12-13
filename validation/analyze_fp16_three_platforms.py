"""Compare saved CUDA, JAX CPU and physical v5e scores without rerunning them."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'validation'))
from compare_native_megaminx_scores import metrics

TPU = ROOT / 'test_results/v5e4-fp16-03b9e6a7'
CPU = ROOT / 'test_results/fp16-precise-cpu-20261115b'
CUDA = ROOT / 'test_results/native-cuda-megaminx-wide-20261114'
MODEL = ROOT / '.local/megaminx-native-20261114.tar.gz'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


cpu_report = json.loads((CPU / 'report.json').read_text())
tpu_report = json.loads((TPU / 'bitround-scoring.json').read_text())
assert cpu_report['result_sha256'] == digest(CPU / 'scores.npz')
assert tpu_report['result_sha256'] == digest(TPU / 'bitround-scoring.npz')
assert cpu_report['input_hashes'] == tpu_report['input_hashes']
assert digest(CUDA / 'scores.npz') == tpu_report['input_hashes']['cuda_baseline_sha256']
assert digest(MODEL) == tpu_report['input_hashes']['bundle_sha256']
with tarfile.open(MODEL, 'r:gz') as archive:
    output_bias = np.frombuffer(archive.extractfile('weights/output_bias.fp16').read(),
                                dtype='<f2').astype(np.float32)

with np.load(CUDA / 'scores.npz') as native, np.load(CPU / 'scores.npz') as cpu, \
        np.load(TPU / 'bitround-scoring.npz') as tpu:
    assert np.array_equal(cpu['indices'], np.arange(4096))
    assert np.array_equal(cpu['indices'], tpu['indices'])
    values = {'cuda': native['cuda_fp16_scores'], 'cpu': cpu['scores'], 'tpu': tpu['scores']}
    keys = {'cuda': native['cuda_fp16_keys'], 'cpu': cpu['keys'], 'tpu': tpu['keys']}
    assert all(value.shape == (4096, 24) and np.isfinite(value).all() for value in values.values())
    for name in values:
        expected = np.rint(np.clip(values[name], 0, 300) * 1024).astype(np.uint32)
        np.testing.assert_array_equal(expected, keys[name])
    c, h, t = keys['cuda'], keys['cpu'], keys['tpu']
    partitions = {
        'all_equal': int(np.count_nonzero((c == h) & (h == t))),
        'cpu_tpu_equal_cuda_differs': int(np.count_nonzero((h == t) & (c != h))),
        'cuda_cpu_equal_tpu_differs': int(np.count_nonzero((c == h) & (t != c))),
        'cuda_tpu_equal_cpu_differs': int(np.count_nonzero((c == t) & (h != c))),
        'all_different': int(np.count_nonzero((c != h) & (c != t) & (h != t))),
    }
    assert sum(partitions.values()) == 4096 * 24
    comparisons = {f'{a}_vs_{b}': metrics(values[a], values[b], keys[a], keys[b],
                                          (80, 1024, 4096, 16384))
                   for a, b in (('cuda', 'cpu'), ('cuda', 'tpu'), ('cpu', 'tpu'))}
    raw = values['tpu'] - output_bias
    grid_mismatches = int(np.count_nonzero(raw != raw.astype(np.float16).astype(np.float32)))

receipt = {
    'status': 'measured_from_saved_arrays',
    'scope': 'Fixed parent scores only; before move filtering, deduplication and routing. '
             'Agreement and disagreement do not identify a causal layer or establish beam parity.',
    'input_hashes': tpu_report['input_hashes'],
    'source_hashes': {'cpu_cast_scorer': cpu_report['source_hashes']['candidate_sha256'],
                      'tpu_explicit_scorer': tpu_report['source_hashes']['candidate_sha256'],
                      'tpu_rounding': tpu_report['source_hashes']['rounding_sha256']},
    'result_hashes': {'cpu': digest(CPU / 'scores.npz'),
                      'tpu': digest(TPU / 'bitround-scoring.npz'),
                      'cuda': digest(CUDA / 'scores.npz')},
    'score_key_partitions': partitions,
    'comparisons': comparisons,
    'tpu_results_off_fp16_grid_after_output_bias_removed': grid_mismatches,
    'analyzer_sha256': digest(Path(__file__)),
}
with (TPU / 'three-platform-analysis.json').open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
