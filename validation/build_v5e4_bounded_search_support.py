"""Build isolated packaging, staging, and launch helpers for the real-search pair."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
directory = root / 'validation'
for action in ('package', 'stage', 'launch'):
    source = directory / f'{action}_v5e4_bounded_live.py'
    target = directory / f'{action}_v5e4_bounded_search.py'
    if target.exists():
        raise FileExistsError(target)
    data = source.read_text(encoding='utf-8')
    data = data.replace('bounded-live', 'bounded-search')
    data = data.replace('bounded_live', 'bounded_search')
    data = data.replace('BOUNDED-LIVE', 'BOUNDED-SEARCH')
    data = data.replace('bounded live', 'bounded search')
    if action == 'package':
        data = data.replace('tests/test_beam_bounded_search_loop.py',
                            'tests/test_beam_bounded_live_loop.py')
        old = "    'validation/tpu_v5e4_bounded_search_pressure.py',\n    'validation/tpu_v5e4_bounded_search_benchmark.py',"
        new = "    'validation/tpu_v5e4_bounded_search_compare.py',"
        assert old in data
        data = data.replace(old, new, 1)
    target.write_text(data, encoding='utf-8')
    print(target.relative_to(root))
