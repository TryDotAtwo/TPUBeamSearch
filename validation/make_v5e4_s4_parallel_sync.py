"""Create a checksum-verified downloader for the standalone S4 probe."""
from pathlib import Path


root = Path(__file__).resolve().parents[1]
source = root / 'validation/sync_v5e4_split_local.py'
target = root / 'validation/sync_v5e4_s4_parallel.py'
if target.exists():
    raise FileExistsError(target)
text = source.read_text(encoding='utf-8')
start = text.index("names = ['split-local-stage'")
end = text.index('\n\n\ndef fetch', start)
replacement = """names = ['s4-parallel-stage', 's4-parallel-source-check.log', 's4-parallel-launch.log',
         's4-parallel.log', 's4-parallel.json', 's4-parallel.exit', 's4-parallel-wall-seconds']"""
text = text[:start] + replacement + text[end:]
text = text.replace("'split-local-download-manifest.json'", "'s4-parallel-download-manifest.json'")
text = text.replace("stage = dest / 'split-local-stage'", "stage = dest / 's4-parallel-stage'")
target.write_text(text, encoding='utf-8')
