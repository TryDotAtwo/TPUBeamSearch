"""Freeze the production changes and same-VM reference search inputs."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
LABEL = 'b7e6c421'
base = json.loads((ROOT / 'test_results/v5e4-fp16-stage-03b9e6a7.json').read_text())
old = json.loads((ROOT / 'test_results/v5e4-fp16-package-03b9e6a7.json').read_text())
prior = json.loads((ROOT / 'test_results/v5e4-fp16-03b9e6a7/cloud-cleanup.json').read_text())
assert prior['status'] == 'resources_confirmed_absent' and prior['approved_series_usd'] == 30
paths = [ROOT / 'src/tpu_beam_search' / name for name in (
    'beam_search_api.py', 'beam_fixed_score_depth.py', 'stream1_fp16_precise.py',
    'stream1_fp16_bitround.py', 'fp16_rounding.py')]
runner = ROOT / 'validation/tpu_v5e4_architecture_runner.sh'
archive = ROOT / f'.local/tpubeam-architecture-{LABEL}.tar.gz'
receipt = ROOT / f'test_results/v5e4-architecture-package-{LABEL}.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a fresh label')
digest = lambda p: sha256(p.read_bytes()).hexdigest()
files = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for path in paths:
        tar.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    info = tarfile.TarInfo('ARCHITECTURE-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
prior_base = base['files']['tpubeam-fp16-precise.tar.gz']
assert prior_base['sha256'] == old['archive_sha256']
document = {'status': 'packaged', 'label': LABEL, 'archive_sha256': digest(archive),
    'archive_bytes': archive.stat().st_size, 'runner_sha256': digest(runner), 'files': files,
    'reference_search_sha256': old['files']['src/tpu_beam_search/beam_search_api.py'],
    'reference_depth_sha256': old['files']['src/tpu_beam_search/beam_fixed_score_depth.py'],
    'base_bucket': base['bucket'], 'base_object': base['prefix'] + 'tpubeam-fp16-precise.tar.gz',
    'base_generation': prior_base['generation'], 'base_sha256': prior_base['sha256'],
    'prior_tpu_only_estimate_usd': prior['series_tpu_spot_usd_upper_estimate']}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps({k: v for k, v in document.items() if k != 'files'}, indent=2))
