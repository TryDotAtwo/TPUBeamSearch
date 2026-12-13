"""Derive isolated operations for one source-frozen, bounded follow-up run."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
old_label, label = '74ac03d1', 'f29b7e01'
old_paths = """paths += [ROOT / name for name in ('tests/test_beam_hash.py',
    'validation/tpu_v5e4_fixed_depth.py', 'validation/tpu_v5e4_histogram_ring.py',
    'validation/tpu_v5e4_histogram_depth_benchmark.py',
    'validation/verify_v5e4_histogram_training.py',
    'test_results/v5e4-flex-d3845e29/prefetch-trained.json')]"""
new_paths = """paths += [ROOT / name for name in ('tests/test_beam_hash.py',
    'validation/tpu_v5e4_fixed_depth.py',
    'validation/tpu_v5e4_score_peer_pressure_diagnostic3.py',
    'validation/tpu_v5e4_score_peer_early_trace.py')]"""
jobs = {
    'package_v5e4_histogram.py': 'package_v5e4_tied_followup.py',
    'stage_v5e4_histogram.py': 'stage_v5e4_tied_followup.py',
    'prepare_v5e4_histogram.py': 'prepare_v5e4_tied_followup.py',
    'arm_v5e4_histogram_guards.py': 'arm_v5e4_tied_followup_guards.py',
    'cleanup_v5e4_histogram.py': 'cleanup_v5e4_tied_followup.py',
    'status_v5e4_histogram_resources.py': 'status_v5e4_tied_followup_resources.py',
    'sync_v5e4_histogram_known.py': 'sync_v5e4_tied_followup_known.py',
}
for source, target in jobs.items():
    text = (root / 'validation' / source).read_text(encoding='utf-8')
    if source == 'package_v5e4_histogram.py':
        assert text.count(old_paths) == 1
        text = text.replace(old_paths, new_paths)
        assert text.count('test_results/v5e4-flex-d3845e29/cloud-cleanup.json') == 1
        text = text.replace('test_results/v5e4-flex-d3845e29/cloud-cleanup.json',
                            '__PRIOR_CLEANUP__')
    text = text.replace('codex-flex-261116-', 'codex-flex-261117-')
    text = text.replace(old_label, label)
    text = text.replace('__PRIOR_CLEANUP__', 'test_results/v5e4-flex-74ac03d1/cloud-cleanup.json')
    text = text.replace('tpu_v5e4_histogram_runner.sh', 'tpu_v5e4_tied_followup_runner.sh')
    if source == 'sync_v5e4_histogram_known.py':
        start = text.index("names = ['bootstrap.log'")
        end = text.index('\n\n\ndef fetch(name):', start)
        names = """names = ['bootstrap.log', 'base-source-check.log', 'overlay-source-check.log', 'stage',
         'bootstrap-exit-code', 'supervisor-exit-code']
for label in ('tied-fit-0', 'tied-fit-1', 'tied-wide-0', 'tied-wide-1', 'score-peer-early-trace'):
    names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))"""
        text = text[:start] + names + text[end:]
    compile(text, target, 'exec')
    path = root / 'validation' / target
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', path.name)
