"""Create run-specific staging and launch scripts from the owned-VM helpers."""
from pathlib import Path


root = Path(__file__).resolve().parents[1]
for kind in ('stage', 'launch'):
    source = root / f'validation/{kind}_v5e4_s2_search.py'
    target = root / f'validation/{kind}_v5e4_split_local.py'
    if target.exists():
        raise FileExistsError(target)
    text = source.read_text(encoding='utf-8')
    for old, new in (('f29b7e01', 'c17ea904'), ('s2-search', 'split-local'),
                     ('s2_search', 'split_local'), ('S2 search', 'split local')):
        text = text.replace(old, new)
    if kind == 'launch':
        needle = "results = root / 'results'\\nmetadata = "
        replacement = ("results = root / 'results'\\n"
                       "assert (results / 'stage').read_text().strip() == 'complete'\\nmetadata = ")
        assert needle in text
        text = text.replace(needle, replacement, 1)
    target.write_text(text, encoding='utf-8')
