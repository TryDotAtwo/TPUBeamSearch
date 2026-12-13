"""Overlay the corrected scorer onto the already uploaded immutable base."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
LABEL = '03b9e6a7'
archive_path = ROOT / f'.local/tpubeam-fp16-overlay-{LABEL}.tar.gz'
receipt_path = ROOT / f'test_results/v5e4-fp16-overlay-package-{LABEL}.json'
if archive_path.exists() or receipt_path.exists():
    raise FileExistsError('choose a fresh run label')
paths = [ROOT / 'src/tpu_beam_search/stream1_fp16_precise.py',
         ROOT / 'validation/tpu_v5e4_fp16_overflow.py']
digest = lambda path: sha256(path.read_bytes()).hexdigest()
hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(hashes.items())).encode()
with tarfile.open(archive_path, 'x:gz') as archive:
    for path in paths:
        archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    info = tarfile.TarInfo('OVERLAY-SHA256SUMS')
    info.size = len(checksums)
    archive.addfile(info, BytesIO(checksums))
runner = ROOT / 'validation/tpu_v5e4_fp16_v2_runner.sh'
receipt = {'status': 'packaged', 'archive_sha256': digest(archive_path),
           'runner_sha256': digest(runner), 'files': hashes}
with receipt_path.open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
