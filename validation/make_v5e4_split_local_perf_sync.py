"""Create a checksum-verified downloader for the trained performance suite."""
from pathlib import Path


root = Path(__file__).resolve().parents[1]
source = root / 'validation/sync_v5e4_split_local.py'
target = root / 'validation/sync_v5e4_split_local_perf.py'
if target.exists():
    raise FileExistsError(target)
text = source.read_text(encoding='utf-8')
start = text.index("names = ['split-local-stage'")
end = text.index('\n\n\ndef fetch', start)
replacement = """names = ['split-local-perf-stage', 'split-local-perf-source-check.log',
         'split-local-perf-launch.log', 'split-local-performance-comparison.json']
for label in ('split-local-benchmark-0', 'split-local-benchmark-1',
              'split-local-search-0', 'split-local-search-1',
              'split-local-perf-compare', 'split-local-trace'):
    names.extend(label + suffix for suffix in ('.log', '.json', '.exit', '-wall-seconds'))"""
text = text[:start] + replacement + text[end:]
text = text.replace("'split-local-download-manifest.json'", "'split-local-perf-download-manifest.json'")
text = text.replace("stage = dest / 'split-local-stage'", "stage = dest / 'split-local-perf-stage'")
target.write_text(text, encoding='utf-8')
