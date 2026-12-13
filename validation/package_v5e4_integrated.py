"""Freeze the complete current TPU source for an integrated collector run."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
LABEL = 'c4d90e71'
prior = json.loads((ROOT / 'test_results/v5e4-resident-e8c415a2/cloud-cleanup.json').read_text())
base = json.loads((ROOT / 'test_results/v5e4-resident-package-e8c415a2.json').read_text())
assert prior['status'] == 'resources_confirmed_absent' and prior['approved_series_usd'] == 30
paths = sorted((ROOT / 'src/tpu_beam_search').glob('*.py'))
paths += [ROOT / name for name in (
    'tests/test_beam_hash.py', 'validation/tpu_v5e4_fixed_depth.py',
    'validation/tpu_v5e4_fixed_resident.py', 'validation/tpu_v5e4_cli_resident.py')]
runner = ROOT / 'validation/tpu_v5e4_integrated_runner.sh'
archive = ROOT / f'.local/tpubeam-integrated-{LABEL}.tar.gz'
receipt = ROOT / f'test_results/v5e4-integrated-package-{LABEL}.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a fresh label')
digest = lambda path: sha256(path.read_bytes()).hexdigest()
files = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for path in paths:
        tar.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    info = tarfile.TarInfo('INTEGRATED-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'label': LABEL, 'archive_sha256': digest(archive),
    'archive_bytes': archive.stat().st_size, 'runner_sha256': digest(runner), 'files': files,
    'base_bucket': base['base_bucket'], 'base_object': base['base_object'],
    'base_generation': base['base_generation'], 'base_sha256': base['base_sha256'],
    'prior_tpu_only_estimate_usd': prior['series_tpu_only_estimate_usd']}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps({k: v for k, v in document.items() if k != 'files'}, indent=2))
