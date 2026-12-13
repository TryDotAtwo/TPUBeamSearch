"""Package checked CUDA fixtures and TPU source for a bounded physical run."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
LABEL = '7d74bf55'
DESTINATION = ROOT / f'.local/tpubeam-four-depths-{LABEL}.tar.gz'
RECEIPT = ROOT / f'test_results/v5e4-four-depths-package-{LABEL}.json'
fixture = ROOT / 'test_results/cuda-multidepth-four-ranks-20261115'
capture = json.loads((fixture / 'cuda-capture.json').read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


if DESTINATION.exists() or RECEIPT.exists():
    raise FileExistsError('refuse to overwrite existing source evidence')
for name, expected in capture['files_sha256'].items():
    assert digest(fixture / name) == expected, name
for name, expected in capture['source_sha256'].items():
    assert digest(ROOT / name) == expected, name
paths = sorted((ROOT / 'src/tpu_beam_search').glob('*.py')) + [
    ROOT / 'tests/test_beam_hash.py', ROOT / 'validation/tpu_v5e4_fixed_depth.py',
    ROOT / 'validation/tpu_v5e4_cuda_four_depths.py', fixture / 'cuda-capture.json',
    fixture / 'fixture.npz', fixture / 'depths.json']
assert len(paths) == len(set(paths))
hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(hashes.items())).encode('utf-8')
with tarfile.open(DESTINATION, 'x:gz') as archive:
    for path in paths:
        archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    info = tarfile.TarInfo('SHA256SUMS')
    info.size = len(checksums)
    archive.addfile(info, BytesIO(checksums))
runner = ROOT / 'validation/tpu_v5e4_four_depths_runner.sh'
receipt = {'status': 'packaged', 'scope': 'source and CUDA fixture snapshot; no physical TPU execution',
           'archive': str(DESTINATION.relative_to(ROOT)), 'archive_sha256': digest(DESTINATION),
           'runner': str(runner.relative_to(ROOT)), 'runner_sha256': digest(runner), 'files': hashes}
with RECEIPT.open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps({key: value for key, value in receipt.items() if key != 'files'}, indent=2))
