"""Freeze model/API and profiling changes for the allocated v5e TPU."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
paths = [root / name for name in (
    'src/tpu_beam_search/beam_model_depth.py',
    'src/tpu_beam_search/beam_search_api.py',
    'src/tpu_beam_search/cli.py',
    'validation/tpu_v5e4_independent_profile.py',
    'validation/analyze_v5e4_independent_profile.py',
)]
runner = root / 'validation/tpu_v5e4_independent_model_runner.sh'
archive = root / '.local/tpubeam-independent-model-d3845e29.tar.gz'
receipt = root / 'test_results/v5e4-independent-model-package-d3845e29.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('independent S2 model package already exists')
digest = lambda path: sha256(path.read_bytes()).hexdigest()
files = {path.relative_to(root).as_posix(): digest(path) for path in paths}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for path in paths:
        tar.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    info = tarfile.TarInfo('INDEPENDENT-MODEL-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
receipt.write_text(json.dumps({'archive_sha256': digest(archive),
    'runner_sha256': digest(runner), 'files': files}, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'archive_sha256': digest(archive), 'runner_sha256': digest(runner),
                  'bytes': archive.stat().st_size}, indent=2))
