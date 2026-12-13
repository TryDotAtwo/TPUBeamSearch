"""Freeze the combined split-peer/local-admission probe for the owned VM."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile


root = Path(__file__).resolve().parents[1]
archive = root / '.local/tpubeam-split-local-c17ea904.tar.gz'
receipt = root / 'test_results/v5e4-split-local-package-c17ea904.json'
paths = sorted((root / 'src/tpu_beam_search').glob('*.py'))
paths += [root / name for name in (
    'tests/test_beam_hash.py', 'tests/test_beam_ring_exchange.py',
    'tests/test_beam_cli_ring.py', 'validation/tpu_v5e4_collect_search.py',
    'validation/tpu_v5e4_collect_s2.py', 'validation/tpu_v5e4_fixed_depth.py',
    'validation/tpu_v5e4_s2_prefetch_pressure.py', 'validation/tpu_v5e4_s2_denied_probe.py',
    'validation/tpu_v5e4_split_local_probe.py', 'validation/tpu_v5e4_split_local_runner.sh')]
if archive.exists() or receipt.exists():
    raise FileExistsError('the split-local package already exists')
digest = lambda path: sha256(path.read_bytes()).hexdigest()
files = {path.relative_to(root).as_posix(): digest(path) for path in paths}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for path in paths:
        tar.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    info = tarfile.TarInfo('SPLIT-LOCAL-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
doc = {'status': 'packaged', 'node': 'codex-flex-261117-c17ea904',
       'archive_sha256': digest(archive), 'archive_bytes': archive.stat().st_size, 'files': files}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(doc, stream, indent=2)
    stream.write('\n')
print(json.dumps({k: v for k, v in doc.items() if k != 'files'}, indent=2))
