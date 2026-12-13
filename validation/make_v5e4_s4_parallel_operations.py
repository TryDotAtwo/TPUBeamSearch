"""Create run-specific staging and launch scripts for the owned TPU."""
from pathlib import Path


root = Path(__file__).resolve().parents[1]
for kind in ('stage', 'launch'):
    source = root / f'validation/{kind}_v5e4_s2_search.py'
    target = root / f'validation/{kind}_v5e4_s4_parallel.py'
    if target.exists():
        raise FileExistsError(target)
    text = source.read_text(encoding='utf-8')
    for old, new in (('f29b7e01', 'c17ea904'), ('s2-search', 's4-parallel'),
                     ('s2_search', 's4_parallel'), ('S2 search', 'S4 parallel')):
        text = text.replace(old, new)
    if kind == 'launch':
        needle = "results = root / 'results'\\nmetadata = "
        replacement = ("results = root / 'results'\\n"
            "assert (results / 'split-local-perf-stage').read_text().strip() == 'complete'\\n"
            "assert (results / 'split-local-perf-compare.exit').read_text().strip() == '0'\\nmetadata = ")
        assert needle in text
        text = text.replace(needle, replacement, 1)
    target.write_text(text, encoding='utf-8')
