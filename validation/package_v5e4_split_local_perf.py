"""Freeze the trained split-local measurements against the tested sources."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile


root = Path(__file__).resolve().parents[1]
archive = root / '.local/tpubeam-split-local-perf-c17ea904.tar.gz'
receipt = root / 'test_results/v5e4-split-local-perf-package-c17ea904.json'
prior = json.loads((root / 'test_results/v5e4-split-local-package-c17ea904.json').read_text())
paths = sorted((root / 'src/tpu_beam_search').glob('*.py'))
paths += [root / name for name in ('validation/tpu_v5e4_s2_prefetch_benchmark.py',
    'validation/tpu_v5e4_s2_prefetch_trace.py', 'validation/tpu_v5e4_split_local_perf.py',
    'validation/tpu_v5e4_split_local_perf_compare.py', 'validation/tpu_v5e4_split_local_perf_runner.sh')]
if archive.exists() or receipt.exists():
    raise FileExistsError('the split-local performance package already exists')
digest = lambda path: sha256(path.read_bytes()).hexdigest()
files = {path.relative_to(root).as_posix(): digest(path) for path in paths}
for name, value in files.items():
    if name.startswith('src/'):
        assert prior['files'][name] == value, name
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for path in paths:
        tar.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    info = tarfile.TarInfo('SPLIT-LOCAL-PERF-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
doc = {'status': 'packaged', 'node': 'codex-flex-261117-c17ea904',
       'parent_archive_sha256': prior['archive_sha256'], 'archive_sha256': digest(archive),
       'archive_bytes': archive.stat().st_size, 'files': files}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(doc, stream, indent=2)
    stream.write('\n')
print(json.dumps({k: v for k, v in doc.items() if k != 'files'}, indent=2))
