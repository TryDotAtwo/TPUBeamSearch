"""Create a source-pinned A/B caller from the existing trained depth benchmark."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / 'validation/tpu_v5e4_prefetch_benchmark.py'
target = root / 'validation/tpu_v5e4_histogram_depth_benchmark.py'
text = source.read_text(encoding='utf-8')
replacements = [
    ('"""Compare warm trained-model beam depths with and without score prefetch."""',
     '"""Compare trained beam depths with the existing and experimental S4 histograms."""'),
    ("results/prefetch-benchmark.json", "results/histogram-depth-benchmark.json"),
    ("compares TPU schedulers, not CUDA or complete search", "compares TPU histograms, not CUDA or complete search"),
    ('def factory(prefetch):', 'def factory(scatter):'),
    ('experimental_prefetch_score_groups=prefetch)',
     'experimental_prefetch_score_groups=False, experimental_scatter_histogram=scatter)'),
    ("for label, enabled in [('serial', False), ('prefetch', True)]:\n",
     "for label, enabled in [('baseline', False), ('scatter', True)]:\n"),
]
for old, new in replacements:
    if text.count(old) != 1:
        raise RuntimeError(f'expected one source anchor: {old!r}')
    text = text.replace(old, new, 1)
target.write_text(text, encoding='utf-8', newline='\n')
print(target)

ring_source = root / 'validation/tpu_v5e4_independent_ring.py'
ring_target = root / 'validation/tpu_v5e4_histogram_ring.py'
text = ring_source.read_text(encoding='utf-8')
old = 'experimental_independent_s2=True,'
new = 'experimental_independent_s2=True, experimental_scatter_histogram=True,'
if text.count(old) != 1:
    raise RuntimeError('expected one independent S2 anchor')
ring_target.write_text(text.replace(old, new, 1), encoding='utf-8', newline='\n')
print(ring_target)
