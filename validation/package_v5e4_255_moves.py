"""Stage new fixture and driver without replacing the original VM source."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
directory = root / 'test_results/many-moves-255-4rank-20261115a'
capture = json.loads((directory / 'cuda-capture.json').read_text(encoding='utf-8'))
paths = [root / 'validation/tpu_v5e4_255_moves.py', directory / 'cuda-capture.json',
         directory / 'cuda-union-four-owners.json',
         *[directory / name for name in capture['files_sha256']]]
hashes = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
manifest = ''.join(f'{digest}  {name}\n' for name, digest in sorted(hashes.items())).encode('utf-8')
archive_path = root / '.local/tpubeam-255-a1b3129f.tar.gz'
if archive_path.exists():
    raise FileExistsError(archive_path)
with tarfile.open(archive_path, 'x:gz') as archive:
    for path in paths:
        archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    info = tarfile.TarInfo('SHA256SUMS-255')
    info.size = len(manifest)
    archive.addfile(info, BytesIO(manifest))
receipt = {'archive': str(archive_path.relative_to(root)),
           'archive_sha256': sha256(archive_path.read_bytes()).hexdigest(), 'files': hashes}
out = root / 'test_results/v5e4-255-package-a1b3129f.json'
out.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(f"{len(paths)} files, archive SHA-256 {receipt['archive_sha256']}")
