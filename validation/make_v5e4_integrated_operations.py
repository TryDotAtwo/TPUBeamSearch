"""Derive a separately owned integrated run from the verified guard scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
common = {
    'codex-resident-261116-e8c415a2': 'codex-integrated-261116-c4d90e71',
    'codex-resident-261116-': 'codex-integrated-261116-',
    'v5e4-resident-e8c415a2': 'v5e4-integrated-c4d90e71',
    'v5e4-resident-': 'v5e4-integrated-',
    'tpubeam-resident-': 'tpubeam-integrated-',
    'tpu_v5e4_resident_runner.sh': 'tpu_v5e4_integrated_runner.sh',
    "'resident-' + LABEL": "'integrated-' + LABEL",
    "f'resident-{LABEL}/'": "f'integrated-{LABEL}/'",
    "LABEL = 'e8c415a2'": "LABEL = 'c4d90e71'",
}
jobs = {
    'stage_v5e4_resident.py': ('stage_v5e4_integrated.py', {}),
    'prepare_v5e4_resident.py': ('prepare_v5e4_integrated.py', {
        'v5e4-live-cb52a91e/cloud-cleanup.json': 'PRIOR_CLEANUP_PATH',
        '(11, 12, 13)': '(12, 13, 14)',
        'if upper >= 29:': 'if upper >= 29.6:',
    }),
    'arm_v5e4_resident_guards.py': ('arm_v5e4_integrated_guards.py', {}),
    'sync_v5e4_resident_known.py': ('sync_v5e4_integrated_known.py', {
        "names.extend(('collector.log', 'collector.json', 'collector.exit'))":
        "for label in ('fixed-integrated', 'cli-integrated'):\n"
        "    names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))",
    }),
    'cleanup_v5e4_resident.py': ('cleanup_v5e4_integrated.py', {}),
}
for source, (target, special) in jobs.items():
    text = (ROOT / 'validation' / source).read_text(encoding='utf-8')
    for before, after in special.items():
        if before not in text:
            raise ValueError(f'missing replacement in {source}: {before}')
        text = text.replace(before, after)
    for before, after in common.items():
        text = text.replace(before, after)
    text = text.replace('PRIOR_CLEANUP_PATH', 'v5e4-resident-e8c415a2/cloud-cleanup.json')
    if 'codex-resident-261116-e8c415a2' in text:
        raise ValueError('stale ownership target')
    compile(text, target, 'exec')
    dest = ROOT / 'validation' / target
    with dest.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', dest.name)
