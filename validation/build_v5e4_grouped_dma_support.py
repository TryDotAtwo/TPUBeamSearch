"""Build isolated staging and launch helpers for the grouped DMA probe."""
from pathlib import Path

directory = Path(__file__).resolve().parent
for action in ('stage', 'launch'):
    source = directory / f'{action}_v5e4_parent_bounds.py'
    target = directory / f'{action}_v5e4_grouped_dma.py'
    if target.exists():
        raise FileExistsError(target)
    data = source.read_text(encoding='utf-8')
    data = data.replace('parent-bounds', 'grouped-dma')
    data = data.replace('parent_bounds', 'grouped_dma')
    data = data.replace('parent bounds', 'grouped dma')
    target.write_text(data, encoding='utf-8')
    print(target.name)
