"""Check whether saved CUDA/CPU/TPU scores occupy the native FP16 output grid."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-fp16-03b9e6a7'
model = ROOT / '.local/megaminx-native-20261114.tar.gz'
cpu = ROOT / 'test_results/fp16-precise-cpu-20261115b/scores.npz'
tpu = RESULTS / 'scoring.npz'
report = json.loads((RESULTS / 'scoring.json').read_text())
cpu_report = json.loads((cpu.parent / 'report.json').read_text())
digest = lambda path: sha256(path.read_bytes()).hexdigest()
assert digest(model) == report['input_hashes']['bundle_sha256']
assert digest(cpu) == cpu_report['result_sha256'] and digest(tpu) == report['result_sha256']
with tarfile.open(model, 'r:gz') as archive:
    bias = np.frombuffer(archive.extractfile('weights/output_bias.fp16').read(), '<f2').astype(np.float32)
with np.load(cpu) as cpu_data, np.load(tpu) as tpu_data:
    assert np.array_equal(cpu_data['indices'], tpu_data['indices'])
    output = {}
    for name, scores in (('cpu_fp16_roundtrip', cpu_data['scores']),
                         ('tpu_fp16_roundtrip', tpu_data['scores'])):
        raw = scores - bias
        half_widened = raw.astype(np.float16).astype(np.float32)
        output[name] = {'scores': int(raw.size),
                        'not_representable_as_fp16_after_bias_removed': int(np.count_nonzero(raw != half_widened)),
                        'max_distance_to_fp16': float(np.max(np.abs(raw - half_widened)))}
receipt = {'status': 'measured', 'scope': 'output-matrix result inferred by subtracting the exact '
           'FP16 bias; no claim about where compiler changed rounding', 'methods': output,
           'cpu_scores_sha256': digest(cpu), 'tpu_scores_sha256': digest(tpu),
           'model_sha256': digest(model), 'analyzer_sha256': digest(Path(__file__))}
with (RESULTS / 'fp16-output-grid.json').open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
