"""Derive run-specific operations from the already used guarded workflow."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
common = {
    'codex-integrated-261116-c4d90e71': 'codex-flex-261116-5e11f1e1',
    'v5e4-integrated-c4d90e71': 'v5e4-flex-5e11f1e1',
}
jobs = {
    'arm_v5e4_integrated_guards.py': ('arm_v5e4_flex_guards.py', {}),
    'sync_v5e4_integrated_known.py': ('sync_v5e4_flex_known.py', {
        "for label in ('fixed-integrated', 'cli-integrated'):":
        "for label in ('transport-512', 'transport-4096', 'ring-pressure', 'ring-large', 'trained-search'):",
    }),
    'cleanup_v5e4_integrated.py': ('cleanup_v5e4_flex.py', {
        "run['priorSeriesTpuSpotEstimateUsd']": "run['priorSeriesTpuEstimateUsd']",
        'new_cost = hours * 3.166288': 'new_cost = hours * 4.8',
        "'spot_catalog_usd_per_hour': 3.166288": "'conservative_ondemand_usd_per_hour': 4.8",
        "'prior_series_tpu_spot_estimate_usd'": "'prior_series_tpu_estimate_usd'",
        'Catalog estimate from preparation to confirmed resource absence':
        'Conservative on-demand estimate from preparation to confirmed resource absence',
    }),
}
for source, (target, special) in jobs.items():
    text = (ROOT / 'validation' / source).read_text(encoding='utf-8')
    for before, after in special.items():
        if before not in text:
            raise ValueError(f'missing replacement in {source}: {before}')
        text = text.replace(before, after)
    for before, after in common.items():
        text = text.replace(before, after)
    if 'codex-integrated-261116-c4d90e71' in text:
        raise ValueError(f'stale ownership target in {source}')
    compile(text, target, 'exec')
    dest = ROOT / 'validation' / target
    with dest.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', dest.name)
