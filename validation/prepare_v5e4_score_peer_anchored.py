"""Freeze the score producer with its predicate and group behind the DMA start."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
validation = root / 'validation'

def rename(content):
    return (content.replace('score-peer', 'score-peer-anchored')
                   .replace('score_peer', 'score_peer_anchored')
                   .replace('SCORE-PEER', 'SCORE-PEER-ANCHORED')
                   .replace('score peer', 'score peer anchored'))

for suffix in ('benchmark.py', 'pressure.py', 'compare.py', 'runner.sh'):
    src = validation / ('tpu_v5e4_score_peer_' + suffix)
    dst = validation / ('tpu_v5e4_score_peer_anchored_' + suffix)
    content = rename(src.read_text(encoding='utf-8'))
    if dst.exists():
        assert dst.read_text(encoding='utf-8') == content
    else:
        dst.write_text(content, encoding='utf-8', newline='\n')
for kind in ('stage', 'launch'):
    src = validation / (kind + '_v5e4_score_peer.py')
    dst = validation / (kind + '_v5e4_score_peer_anchored.py')
    content = rename(src.read_text(encoding='utf-8'))
    if kind == 'launch':
        # The source-frozen previous suite is much shorter than this bound;
        # all three existing resource cleanup deadlines remain unchanged.
        assert 'timedelta(minutes=30)' in content
        content = content.replace('timedelta(minutes=30)', 'timedelta(minutes=20)')
    if dst.exists():
        assert dst.read_text(encoding='utf-8') == content
    else:
        dst.write_text(content, encoding='utf-8', newline='\n')

names = [f'src/tpu_beam_search/{name}.py' for name in (
    'beam_ring_exchange', 'beam_split_peer_exchange_experimental', 'beam_ring_round',
    'beam_ring_candidate', 'beam_fixed_score_depth', 'beam_model_depth', 'beam_search_api', 'cli')]
names += [f'validation/tpu_v5e4_score_peer_anchored_{name}' for name in (
    'benchmark.py', 'pressure.py', 'compare.py', 'runner.sh')]
archive = root / '.local/tpubeam-score-peer-anchored-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-score-peer-anchored-package-74ac03d1.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a new suite label')
files = {name: sha256((root / name).read_bytes()).hexdigest() for name in names}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for name in names:
        tar.add(root / name, arcname=name, recursive=False)
    info = tarfile.TarInfo('SCORE-PEER-ANCHORED-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'node': 'codex-flex-261116-74ac03d1',
            'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
            'archive_bytes': archive.stat().st_size, 'files': files}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
