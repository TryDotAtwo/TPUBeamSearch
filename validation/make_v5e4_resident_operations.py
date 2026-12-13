"""Derive a short, independently guarded resident-collector run."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
common = {
    'codex-live-261116-cb52a91e': 'codex-resident-261116-e8c415a2',
    'codex-live-261116-': 'codex-resident-261116-',
    'v5e4-live-cb52a91e': 'v5e4-resident-e8c415a2',
    'v5e4-live-': 'v5e4-resident-',
    'tpubeam-live-': 'tpubeam-resident-',
    'tpu_v5e4_live_runner.sh': 'tpu_v5e4_resident_runner.sh',
    "'live-' + LABEL": "'resident-' + LABEL",
    "f'live-{LABEL}/'": "f'resident-{LABEL}/'",
    "LABEL = 'cb52a91e'": "LABEL = 'e8c415a2'",
}
jobs = {
    'stage_v5e4_live.py': ('stage_v5e4_resident.py', {}),
    'prepare_v5e4_live.py': ('prepare_v5e4_resident.py', {
        "v5e4-architecture-b7e6c421/cloud-cleanup.json": "PRIOR_CLEANUP_PATH",
        '(18, 19, 20)': '(11, 12, 13)',
        '5.664 * 25 / 60': '5.664 * 18 / 60',
        "'guardPlusDeletionMinutes': 25": "'guardPlusDeletionMinutes': 18",
        '25 minutes': '18 minutes',
    }),
    'arm_v5e4_live_guards.py': ('arm_v5e4_resident_guards.py', {
        '15 * 60': '9 * 60',
    }),
    'sync_v5e4_live_known.py': ('sync_v5e4_resident_known.py', {
        "for label in ('fixed-reference', 'fixed-live', 'cli-reference', 'cli-live'):\n"
        "    names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))":
        "names.extend(('collector.log', 'collector.json', 'collector.exit'))",
    }),
    'cleanup_v5e4_live.py': ('cleanup_v5e4_resident.py', {}),
}
for source, (target, special) in jobs.items():
    text = (ROOT / 'validation' / source).read_text(encoding='utf-8')
    for before, after in special.items():
        if before not in text:
            raise ValueError(f'missing replacement in {source}: {before}')
        text = text.replace(before, after)
    for before, after in common.items():
        text = text.replace(before, after)
    text = text.replace('PRIOR_CLEANUP_PATH', 'v5e4-live-cb52a91e/cloud-cleanup.json')
    if 'codex-live-261116-cb52a91e' in text:
        raise ValueError('stale ownership target')
    compile(text, target, 'exec')
    dest = ROOT / 'validation' / target
    with dest.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', dest.name)
