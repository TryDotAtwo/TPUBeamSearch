"""Package exact checked sources and CUDA inputs for the next physical run."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
destination = root / '.local/tpubeam-many-a1b3129f.tar.gz'
receipt = root / 'test_results/v5e4-many-package-a1b3129f.json'
if destination.exists() or receipt.exists():
    raise FileExistsError('refuse to overwrite an existing evidence snapshot')
capture_dir = root / 'test_results/many-moves-4rank-20261115a'
capture = json.loads((capture_dir / 'cuda-capture.json').read_text(encoding='utf-8'))
paths = sorted((root / 'src/tpu_beam_search').glob('*.py')) + [
    root / 'tests/test_beam_hash.py', root / 'validation/tpu_v5e4_fixed_depth.py',
    root / 'validation/tpu_v5e4_many_moves.py', capture_dir / 'cuda-capture.json',
    capture_dir / 'cuda-union-four-owners.json',
    *[capture_dir / name for name in capture['files_sha256']],
]
if len(set(paths)) != len(paths):
    raise ValueError('duplicate archive input')
hashes = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
manifest = ''.join(f'{digest}  {name}\n' for name, digest in sorted(hashes.items()))
with tarfile.open(destination, 'x:gz') as archive:
    for path in paths:
        archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    info = tarfile.TarInfo('SHA256SUMS')
    manifest_bytes = manifest.encode('utf-8')
    info.size = len(manifest_bytes)
    archive.addfile(info, BytesIO(manifest_bytes))
runner = root / 'validation/tpu_v5e4_many_moves_runner.sh'
result = {'status': 'packaged', 'scope': 'source snapshot; not a TPU run',
          'archive': str(destination.relative_to(root)), 'archive_sha256': sha256(destination.read_bytes()).hexdigest(),
          'runner': str(runner.relative_to(root)), 'runner_sha256': sha256(runner.read_bytes()).hexdigest(),
          'files': hashes}
receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps({key: value for key, value in result.items() if key != 'files'}, indent=2))
print(len(paths), 'source/fixture files')
