"""Freeze large correctness cases and a bounded-size TPU overlap trace."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
validation = root / 'validation'

def rename(content):
    return (content.replace('score-peer-anchored', 'score-peer-safe')
                   .replace('score_peer_anchored', 'score_peer_safe')
                   .replace('SCORE-PEER-ANCHORED', 'SCORE-PEER-SAFE')
                   .replace('score peer anchored', 'score peer safe'))

for suffix in ('benchmark.py', 'pressure.py', 'compare.py', 'runner.sh'):
    src = validation / ('tpu_v5e4_score_peer_anchored_' + suffix)
    dst = validation / ('tpu_v5e4_score_peer_safe_' + suffix)
    content = rename(src.read_text(encoding='utf-8'))
    if suffix == 'benchmark.py':
        needle = 'capacity, parent_batch, slots, inference_batch = 4096, 4, 4, 128'
        assert needle in content
        content = content.replace(needle, "capacity = 256 if os.environ.get('TPU_TEST_PROFILE_SHORT') == '1' else 4096\n"
                                         '        parent_batch, slots, inference_batch = 4, 4, 128')
        assert 'beam_width=16384' in content and '== 16384' in content
        content = content.replace('beam_width=16384', 'beam_width=capacity * 4')
        content = content.replace('== 16384', '== capacity * 4')
    if suffix == 'runner.sh':
        assert 'TPU_TEST_CAPTURE_TRACE=1' in content
        content = content.replace('TPU_TEST_CAPTURE_TRACE=1', 'TPU_TEST_CAPTURE_TRACE=0')
        needle = '  "$RESULTS/score-peer-safe-after.json" || exit 22\n'
        insert = (needle + 'export TPU_TEST_CAPTURE_TRACE=1 TPU_TEST_PROFILE_SHORT=1\n'
            'run_case score-peer-safe-trace 8m validation/tpu_v5e4_score_peer_safe_benchmark.py \\\n'
            '  "$RESULTS/score-peer-safe-trace.json" || exit 26\n'
            'export TPU_TEST_CAPTURE_TRACE=0 TPU_TEST_PROFILE_SHORT=0\n')
        assert needle in content
        content = content.replace(needle, insert)
    if dst.exists():
        assert dst.read_text(encoding='utf-8') == content
    else:
        dst.write_text(content, encoding='utf-8', newline='\n')
for kind in ('stage', 'launch'):
    src = validation / (kind + '_v5e4_score_peer_anchored.py')
    dst = validation / (kind + '_v5e4_score_peer_safe.py')
    content = rename(src.read_text(encoding='utf-8'))
    if dst.exists():
        assert dst.read_text(encoding='utf-8') == content
    else:
        dst.write_text(content, encoding='utf-8', newline='\n')

names = [f'src/tpu_beam_search/{name}.py' for name in (
    'beam_ring_exchange', 'beam_split_peer_exchange_experimental', 'beam_ring_round',
    'beam_ring_candidate', 'beam_fixed_score_depth', 'beam_model_depth', 'beam_search_api', 'cli')]
names += [f'validation/tpu_v5e4_score_peer_safe_{name}' for name in (
    'benchmark.py', 'pressure.py', 'compare.py', 'runner.sh')]
archive = root / '.local/tpubeam-score-peer-safe-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-score-peer-safe-package-74ac03d1.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a new suite label')
files = {name: sha256((root / name).read_bytes()).hexdigest() for name in names}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for name in names:
        tar.add(root / name, arcname=name, recursive=False)
    info = tarfile.TarInfo('SCORE-PEER-SAFE-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'node': 'codex-flex-261116-74ac03d1',
            'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
            'archive_bytes': archive.stat().st_size, 'files': files}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
