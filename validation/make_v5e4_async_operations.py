"""Derive a new owned, budget-guarded run from the reviewed Flex workflow."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
label = 'd3845e29'
old_label = '5e11f1e1'
jobs = {
    'package_v5e4_flex.py': ('package_v5e4_async.py', {
        'test_results/v5e4-integrated-c4d90e71/cloud-cleanup.json':
            'test_results/v5e4-flex-5e11f1e1/cloud-cleanup.json',
        "'validation/tpu_v5e4_flex_transport.py')]":
            "'validation/tpu_v5e4_flex_transport.py', "
            "'validation/tpu_v5e4_collect_search.py', "
            "'validation/tpu_v5e4_async_history.py')]",
    }),
    'stage_v5e4_flex.py': ('stage_v5e4_async.py', {}),
    'prepare_v5e4_flex.py': ('prepare_v5e4_async.py', {}),
    'arm_v5e4_flex_guards.py': ('arm_v5e4_async_guards.py', {}),
    'cleanup_v5e4_flex.py': ('cleanup_v5e4_async.py', {}),
    'status_v5e4_flex_resources.py': ('status_v5e4_async_resources.py', {}),
    'sync_v5e4_flex_known.py': ('sync_v5e4_async_known.py', {
        "('transport-512', 'transport-4096', 'ring-pressure', 'ring-large', 'trained-search')":
            "('async-medium', 'async-large', 'trained-async')",
    }),
}
for source, (target, specific) in jobs.items():
    text = (root / 'validation' / source).read_text(encoding='utf-8')
    for before, after in specific.items():
        if before not in text:
            raise ValueError(f'missing replacement in {source}: {before}')
        text = text.replace(before, after)
    # Keep the preceding run's cleanup receipt as the cost baseline.
    text = text.replace('v5e4-flex-5e11f1e1/cloud-cleanup.json', '__PRIOR_RECEIPT__')
    text = text.replace(old_label, label)
    text = text.replace('__PRIOR_RECEIPT__', 'v5e4-flex-5e11f1e1/cloud-cleanup.json')
    text = text.replace('tpu_v5e4_flex_runner.sh', 'tpu_v5e4_async_runner.sh')
    compile(text, target, 'exec')
    path = root / 'validation' / target
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', path.name)
