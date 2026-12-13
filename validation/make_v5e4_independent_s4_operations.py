"""Derive a guarded, separately identified S4 validation series."""
from pathlib import Path


root = Path(__file__).resolve().parents[1]
old_label, label = 'c17ea904', 'b4126c90'
old_paths = """paths += [ROOT / name for name in ('tests/test_beam_hash.py',
    'validation/tpu_v5e4_fixed_depth.py', 'validation/tpu_v5e4_collect_search.py',
    'validation/tpu_v5e4_s2_prefetch_pressure.py', 'validation/tpu_v5e4_s2_denied_probe.py',
    'validation/tpu_v5e4_collect_s2.py', 'validation/tpu_v5e4_collect_s2_denied.py',
    'validation/tpu_v5e4_collect_s2_compare.py')]"""
new_paths = """paths += [ROOT / name for name in ('tests/test_beam_hash.py',
    'validation/tpu_v5e4_fixed_depth.py', 'validation/tpu_v5e4_collect_search.py',
    'validation/tpu_v5e4_s2_prefetch_pressure.py', 'validation/tpu_v5e4_s2_denied_probe.py',
    'validation/tpu_v5e4_collect_s2.py', 'validation/tpu_v5e4_s2_prefetch_benchmark.py',
    'validation/tpu_v5e4_independent_s4_probe.py', 'validation/compare_v5e4_independent_s4.py')]"""
jobs = {
    'package_v5e4_collect_s2.py': 'package_v5e4_independent_s4.py',
    'stage_v5e4_collect_s2.py': 'stage_v5e4_independent_s4.py',
    'prepare_v5e4_collect_s2.py': 'prepare_v5e4_independent_s4.py',
    'arm_v5e4_collect_s2_guards.py': 'arm_v5e4_independent_s4_guards.py',
    'cleanup_v5e4_collect_s2.py': 'cleanup_v5e4_independent_s4.py',
    'status_v5e4_collect_s2_resources.py': 'status_v5e4_independent_s4_resources.py',
    'sync_v5e4_collect_s2_known.py': 'sync_v5e4_independent_s4_known.py',
}
for source, target in jobs.items():
    text = (root / 'validation' / source).read_text(encoding='utf-8')
    if source == 'package_v5e4_collect_s2.py':
        assert text.count(old_paths) == 1
        text = text.replace(old_paths, new_paths)
        assert text.count('test_results/v5e4-flex-f29b7e01/cloud-cleanup.json') == 1
        text = text.replace('test_results/v5e4-flex-f29b7e01/cloud-cleanup.json', '__PRIOR_CLEANUP__')
    text = text.replace(old_label, label)
    text = text.replace('__PRIOR_CLEANUP__', 'test_results/v5e4-flex-c17ea904/cloud-cleanup.json')
    text = text.replace('tpu_v5e4_collect_s2_runner.sh', 'tpu_v5e4_independent_s4_runner.sh')
    if source == 'sync_v5e4_collect_s2_known.py':
        start = text.index("names = ['bootstrap.log'")
        end = text.index('\n\n\ndef fetch(name):', start)
        names = """names = ['bootstrap.log', 'base-source-check.log', 'overlay-source-check.log', 'stage',
         'bootstrap-exit-code', 'supervisor-exit-code', 'independent-s4-comparison.json']
for kind in ('collect', 'pressure', 'denied', 'benchmark'):
    for flag in (0, 1):
        label = f'independent-s4-{kind}-{flag}'
        names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))
names.extend('independent-s4-compare' + suffix for suffix in ('.log', '.exit', '-wall-seconds'))"""
        text = text[:start] + names + text[end:]
    compile(text, target, 'exec')
    path = root / 'validation' / target
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', path.name)
