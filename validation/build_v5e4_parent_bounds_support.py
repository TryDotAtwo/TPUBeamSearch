"""Build isolated package, staging, and launch helpers for parent-bound checks."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
directory = root / 'validation'
for action in ('package', 'stage', 'launch'):
    source = directory / f'{action}_v5e4_bounded_search.py'
    target = directory / f'{action}_v5e4_parent_bounds.py'
    if target.exists():
        raise FileExistsError(target)
    data = source.read_text(encoding='utf-8')
    data = data.replace('bounded-search', 'parent-bounds')
    data = data.replace('bounded_search', 'parent_bounds')
    data = data.replace('BOUNDED-SEARCH', 'PARENT-BOUNDS')
    data = data.replace('bounded search', 'parent bounds')
    if action == 'package':
        old = "    'validation/tpu_v5e4_parent_bounds_compare.py',"
        new = ("    'validation/tpu_v5e4_parent_bounds_compare.py',\n"
               "    'validation/tpu_v5e4_parent_bounds_probe.py',\n"
               "    'validation/tpu_v5e4_bounded_live_pressure.py',")
        assert old in data
        data = data.replace(old, new, 1)
    target.write_text(data, encoding='utf-8')
    print(target.relative_to(root))
