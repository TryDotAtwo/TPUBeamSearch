"""Freeze split-peer plus trained-S1 diagnostic on the existing four-v5e VM."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]

def rename(text):
    return (text.replace('split-peer', 'split-peer-s1')
                .replace('split_peer', 'split_peer_s1')
                .replace('SPLIT-PEER', 'SPLIT-PEER-S1')
                .replace('split peer', 'split peer s1'))

generated = []
for name in ('tpu_v5e4_split_peer_runner.sh', 'stage_v5e4_split_peer.py',
             'launch_v5e4_split_peer.py'):
    target = root / 'validation' / rename(name)
    if target.exists():
        raise FileExistsError(target)
    content = rename((root / 'validation' / name).read_text(encoding='utf-8'))
    if name.endswith('_runner.sh'):
        needle = 'export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"'
        assert content.count(needle) == 1
        content = content.replace(needle, needle + '\nexport LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"')
    target.write_text(content, encoding='utf-8', newline='\n')
    generated.append(target)

archive = root / '.local/tpubeam-split-peer-s1-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-split-peer-s1-package-74ac03d1.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a new probe label')
names = ('src/tpu_beam_search/beam_split_peer_exchange_experimental.py',
         'validation/tpu_v5e4_split_peer_s1_probe.py', 'validation/tpu_v5e4_split_peer_s1_runner.sh')
entries = {name: root / name for name in names}
digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in entries.items()}
checksums = ''.join(f'{digest}  {name}\n' for name, digest in sorted(digests.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for name, path in entries.items():
        tar.add(path, arcname=name, recursive=False)
    info = tarfile.TarInfo('SPLIT-PEER-S1-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'node': 'codex-flex-261116-74ac03d1',
            'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
            'archive_bytes': archive.stat().st_size, 'files': digests}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
