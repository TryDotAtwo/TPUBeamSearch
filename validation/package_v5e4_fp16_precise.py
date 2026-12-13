"""Snapshot scorer, search, fixtures and source for one v5e-4 experiment."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
LABEL = '03b9e6a7'
archive_path = ROOT / f'.local/tpubeam-fp16-precise-{LABEL}.tar.gz'
receipt_path = ROOT / f'test_results/v5e4-fp16-package-{LABEL}.json'
if archive_path.exists() or receipt_path.exists():
    raise FileExistsError('choose a fresh run label')
fixture = ROOT / 'test_results/native-cuda-megaminx-wide-20261114'
tpu = ROOT / 'test_results/v5e4-suite-ecd8fac3'
paths = sorted((ROOT / 'src/tpu_beam_search').glob('*.py')) + [
    ROOT / 'validation/compare_fp16_precise.py',
    ROOT / 'validation/compare_native_megaminx_scores.py',
    ROOT / 'validation/cpu_native_precision_drift.py',
    ROOT / 'validation/tpu_v5e4_fp16_search.py',
    ROOT / '.local/megaminx-native-20261114.tar.gz',
    ROOT / '.local/megaminx-native-20261114.tar.manifest.json',
    *(fixture / name for name in ('parents.bin', 'parents.json', 'parents.npz', 'report.json', 'scores.npz')),
    *(tpu / name for name in ('trained-megaminx-precision.json', 'trained-megaminx-precision.npz')),
]
assert len(paths) == len(set(paths)) and all(path.is_file() for path in paths)
digest = lambda path: sha256(path.read_bytes()).hexdigest()
assert digest(ROOT / '.local/megaminx-native-20261114.tar.gz') == '07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4'
hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(hashes.items())).encode()
with tarfile.open(archive_path, 'x:gz', compresslevel=1) as archive:
    for path in paths:
        archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    info = tarfile.TarInfo('SHA256SUMS')
    info.size = len(checksums)
    archive.addfile(info, BytesIO(checksums))
runner = ROOT / 'validation/tpu_v5e4_fp16_runner.sh'
receipt = {'status': 'packaged', 'archive_sha256': digest(archive_path),
           'runner_sha256': digest(runner), 'files': hashes}
with receipt_path.open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps({k: v for k, v in receipt.items() if k != 'files'}, indent=2))
