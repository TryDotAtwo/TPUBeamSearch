"""Freeze just the experimental overlay and its physical-TPU probe."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
names = ('src/tpu_beam_search/beam_search_api.py',
         'src/tpu_beam_search/beam_s4_s5_service.py',
         'src/tpu_beam_search/beam_ring_round.py',
         'src/tpu_beam_search/beam_ring_candidate.py',
         'src/tpu_beam_search/beam_ring_exchange.py',
         'src/tpu_beam_search/beam_remote_exchange.py',
         'src/tpu_beam_search/beam_collector_resident.py',
         'src/tpu_beam_search/beam_overlap_local_transport.py',
         'src/tpu_beam_search/beam_fixed_score_depth.py',
         'src/tpu_beam_search/beam_model_depth.py',
         'src/tpu_beam_search/cli.py',
         'validation/tpu_v5e4_histogram_ring.py',
         'validation/tpu_v5e4_integrated_overlap_benchmark.py',
         'validation/tpu_v5e4_integrated_overlap_compare.py',
         'validation/tpu_v5e4_integrated_overlap_runner.sh')
paths = [root / name for name in names]
archive = root / '.local/tpubeam-integrated-overlap-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-integrated-overlap-package-74ac03d1.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a new probe label')
digest = lambda path: sha256(path.read_bytes()).hexdigest()
files = {name: digest(path) for name, path in zip(names, paths, strict=True)}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for name, path in zip(names, paths, strict=True):
        tar.add(path, arcname=name, recursive=False)
    info = tarfile.TarInfo('INTEGRATED-OVERLAP-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'node': 'codex-flex-261116-74ac03d1',
            'archive_sha256': digest(archive), 'archive_bytes': archive.stat().st_size,
            'files': files}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
