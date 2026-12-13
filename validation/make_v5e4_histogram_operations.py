"""Derive a fresh, bounded Flex-start run from the existing owned workflow."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
old_label, label = 'd3845e29', '74ac03d1'
old_prior = 'test_results/v5e4-flex-5e11f1e1/cloud-cleanup.json'
prior = 'test_results/v5e4-flex-d3845e29/cloud-cleanup.json'
old_paths = """paths += [ROOT / name for name in ('tests/test_beam_hash.py',
    'validation/tpu_v5e4_fixed_depth.py', 'validation/tpu_v5e4_flex_ring.py',
    'validation/tpu_v5e4_flex_transport.py', 'validation/tpu_v5e4_collect_search.py', 'validation/tpu_v5e4_async_history.py')]"""
new_paths = """paths += [ROOT / name for name in ('tests/test_beam_hash.py',
    'validation/tpu_v5e4_fixed_depth.py', 'validation/tpu_v5e4_histogram_ring.py',
    'validation/tpu_v5e4_histogram_depth_benchmark.py',
    'validation/verify_v5e4_histogram_training.py',
    'test_results/v5e4-flex-d3845e29/prefetch-trained.json')]"""
jobs = {
    'package_v5e4_async.py': ('package_v5e4_histogram.py', {old_prior: prior, old_paths: new_paths}),
    'stage_v5e4_async.py': ('stage_v5e4_histogram.py', {}),
    'prepare_v5e4_async.py': ('prepare_v5e4_histogram.py', {}),
    'arm_v5e4_async_guards.py': ('arm_v5e4_histogram_guards.py', {}),
    'cleanup_v5e4_async.py': ('cleanup_v5e4_histogram.py', {}),
    'status_v5e4_async_resources.py': ('status_v5e4_histogram_resources.py', {}),
    'sync_v5e4_async_known.py': ('sync_v5e4_histogram_known.py', {}),
}
for source, (target, replacements) in jobs.items():
    text = (root / 'validation' / source).read_text(encoding='utf-8')
    for before, after in replacements.items():
        if text.count(before) != 1:
            raise ValueError(f'expected one replacement in {source}: {before}')
        text = text.replace(before, after, 1)
    # Preserve references to frozen evidence from the previous run.
    text = text.replace('v5e4-flex-d3845e29/cloud-cleanup.json', '__PRIOR_RECEIPT__')
    text = text.replace('v5e4-flex-d3845e29/prefetch-trained.json', '__PRIOR_TRAINED__')
    text = text.replace(old_label, label)
    text = text.replace('__PRIOR_RECEIPT__', 'v5e4-flex-d3845e29/cloud-cleanup.json')
    text = text.replace('__PRIOR_TRAINED__', 'v5e4-flex-d3845e29/prefetch-trained.json')
    text = text.replace('tpu_v5e4_async_runner.sh', 'tpu_v5e4_histogram_runner.sh')
    if source == 'sync_v5e4_async_known.py':
        start = text.index("names = ['bootstrap.log'")
        end = text.index('\n\n\ndef fetch(name):', start)
        names = """names = ['bootstrap.log', 'base-source-check.log', 'overlay-source-check.log', 'stage',
         'bootstrap-exit-code', 'supervisor-exit-code', 'hist-trained-verified.json']
for label in ('hist-pressure-large', 'histogram-depth-benchmark', 'hist-trained', 'hist-trained-verify'):
    names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))"""
        text = text[:start] + names + text[end:]
    compile(text, target, 'exec')
    path = root / 'validation' / target
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', path.name)
