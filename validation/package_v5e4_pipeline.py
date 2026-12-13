"""Freeze the optional pipelined-DMA overlay for the already allocated TPU."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
paths = [root / name for name in (
    'src/tpu_beam_search/beam_remote_exchange.py',
    'src/tpu_beam_search/beam_remote_exchange_tiled.py',
    'src/tpu_beam_search/beam_ring_exchange.py',
    'src/tpu_beam_search/beam_ring_round.py',
    'src/tpu_beam_search/beam_ring_candidate.py',
    'src/tpu_beam_search/beam_fixed_score_depth.py',
    'src/tpu_beam_search/beam_model_depth.py',
    'src/tpu_beam_search/beam_search_api.py',
    'src/tpu_beam_search/cli.py',
    'validation/tpu_v5e4_flex_transport.py',
    'validation/tpu_v5e4_flex_ring.py',
)]
runner = root / 'validation/tpu_v5e4_pipeline_runner.sh'
archive = root / '.local/tpubeam-pipeline-d3845e29.tar.gz'
receipt = root / 'test_results/v5e4-pipeline-package-d3845e29.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('pipeline package already exists')
digest = lambda path: sha256(path.read_bytes()).hexdigest()
files = {path.relative_to(root).as_posix(): digest(path) for path in paths}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for path in paths:
        tar.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    info = tarfile.TarInfo('PIPELINE-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
receipt.write_text(json.dumps({'archive_sha256': digest(archive),
    'runner_sha256': digest(runner), 'files': files}, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'archive_sha256': digest(archive), 'runner_sha256': digest(runner),
                  'bytes': archive.stat().st_size}, indent=2))
