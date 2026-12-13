"""Derive owner-scoped operations from the previously exercised helpers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
old = 'codex-arch-261116-b7e6c421'
new = 'codex-live-261116-cb52a91e'
replacements = {
    'arm_v5e4_architecture_guards.py': {
        old: new,
    },
    'sync_v5e4_architecture.py': {
        old: new,
        'v5e4-architecture-b7e6c421': 'v5e4-live-cb52a91e',
        "'search-candidate.exit', 'search-reference.exit', 'bootstrap-exit-code', 'supervisor-exit-code'":
        "'fixed-reference.exit', 'fixed-live.exit', 'cli-reference.exit', 'cli-live.exit', "
        "'bootstrap-exit-code', 'supervisor-exit-code'",
    },
    'cleanup_v5e4_architecture.py': {
        old: new,
        'v5e4-architecture-b7e6c421': 'v5e4-live-cb52a91e',
        "created = datetime.fromisoformat('2026-11-16T11:31:22.090186+00:00')":
        "created = datetime.fromisoformat(run['preparedUtc'].replace('Z', '+00:00'))",
        "'queue_create_utc': created.isoformat()": "'cost_bound_start_utc': created.isoformat()",
        'Catalog estimate from request to confirmed resource absence':
        'Catalog estimate from preparation to confirmed resource absence',
    },
}
targets = {
    'arm_v5e4_architecture_guards.py': 'arm_v5e4_live_guards.py',
    'sync_v5e4_architecture.py': 'sync_v5e4_live.py',
    'cleanup_v5e4_architecture.py': 'cleanup_v5e4_live.py',
}
for source, edits in replacements.items():
    text = (ROOT / 'validation' / source).read_text(encoding='utf-8')
    for before, after in edits.items():
        if before not in text:
            raise ValueError(f'missing replacement in {source}: {before}')
        text = text.replace(before, after)
    if old in text:
        raise ValueError('stale ownership target')
    compile(text, targets[source], 'exec')
    dest = ROOT / 'validation' / targets[source]
    with dest.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', dest.name)
