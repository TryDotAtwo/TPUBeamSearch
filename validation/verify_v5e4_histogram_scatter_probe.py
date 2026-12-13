"""Verify the isolated histogram receipt and independently rebuild its cases."""
from hashlib import sha256
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-flex-d3845e29'
report_path = RESULTS / 'histogram-scatter-probe.json'
report = json.loads(report_path.read_text(encoding='utf-8'))
manifest = json.loads((RESULTS / 'direct-download-manifest.json').read_text(encoding='utf-8'))
for name in ('histogram-scatter-probe.json', 'histogram-scatter-probe-source-check.log'):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation']
    assert sha256((RESULTS / name).read_bytes()).hexdigest() == item['sha256']
assert set((RESULTS / 'histogram-scatter-probe-source-check.log').read_text().splitlines()) == {
    '/tmp/beam_s4_histogram_scatter_experimental.py: OK',
    '/tmp/tpu_v5e4_histogram_scatter_probe.py: OK'}
paths = ('validation/tpu_v5e4_histogram_scatter_probe.py',
         'src/tpu_beam_search/beam_s4_histogram.py',
         'src/tpu_beam_search/beam_s4_histogram_scatter_experimental.py')
for name in paths:
    path = ROOT / name
    assert sha256(path.read_bytes()).hexdigest() == report['source_sha256'][path.name]
assert report['status'] == 'passed'
assert len(report['runtime']['devices']) == 4
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
bins, width, n = report['bins'], report['padded_bins'], report['capacity']
assert (bins, width, n, report['seed']) == (307201, 307328, 8192, 20261116)
rng = np.random.default_rng(report['seed'])
words = np.zeros((4, 8, n), np.uint32)
words[:, 6] = rng.integers(0, bins + 4, (4, n), dtype=np.uint32)
words[1, 6], words[2, 6] = 127, 0xffffffff
words[3, 6, :8] = [0, bins - 1, bins, 0xffffffff] * 2
edge = np.zeros_like(words)
edge[:, 6] = np.resize(np.array([0, 0, 127, 128, bins - 1, bins, 0xffffffff], np.uint32), (4, n))
cases = [('random_concentrated_empty_partial', words, [n, n, 0, 4093]),
         ('boundaries_many_collisions', edge, [n, n - 1, 1, n])]
for actual, (name, array, counts) in zip(report['cases'], cases, strict=True):
    expected = np.zeros((4, 1, width), np.uint32)
    for rank, count in enumerate(counts):
        scores = array[rank, 6, :count]
        expected[rank, 0] = np.bincount(scores[scores < bins].astype(np.int64), minlength=width)
    assert actual == {'name': name, 'counts': counts,
                      'expected_sha256': sha256(expected.tobytes()).hexdigest()}
for run in report['runs'].values():
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 5
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
receipt = {'status': 'verified', 'scope': report['scope'], 'physical_devices': 4,
           'capacity_per_chip': n, 'score_bins': bins, 'cases': [x[0] for x in cases],
           'median_seconds': {k: v['median_seconds'] for k, v in report['runs'].items()},
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(RESULTS / 'histogram-scatter-probe-verified.json').write_text(
    json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2))
