"""Freeze a donated-input variant of the isolated split-DMA diagnostic."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]

def rename(text):
    return (text.replace('split-dma-mxu', 'split-dma-mxu-donate')
                .replace('split_dma_mxu', 'split_dma_mxu_donate')
                .replace('SPLIT-DMA-MXU', 'SPLIT-DMA-MXU-DONATE')
                .replace('split dma mxu', 'split dma mxu donate'))

probe = root / 'validation/tpu_v5e4_split_dma_mxu_donate_probe.py'
if probe.exists():
    raise FileExistsError(probe)
source = rename((root / 'validation/tpu_v5e4_split_dma_mxu_probe.py').read_text(encoding='utf-8'))
changes = [
    ('out_specs=(part,) * 2, check_vma=False))',
     'out_specs=(part,) * 2, check_vma=False), donate_argnums=(0,))'),
    ("        report.update(runtime={'jax': jax.__version__",
     "        def fresh_placed():\n            x = jax.block_until_ready(jax.device_put(payload, sharding))\n            return (x, *placed[1:])\n\n        report.update(runtime={'jax': jax.__version__"),
    ('jax.device_get(jax.block_until_ready(executable(*placed)))',
     'jax.device_get(jax.block_until_ready(executable(*fresh_placed())))'),
    ('                for _ in range(7):\n                    began = time.perf_counter()\n                    jax.block_until_ready(executable(*placed))',
     '                for _ in range(7):\n                    fresh = fresh_placed()\n                    began = time.perf_counter()\n                    jax.block_until_ready(executable(*fresh))'),
    ('                    with jax.profiler.trace(profile, profiler_options=options):\n                        for _ in range(3):\n                            jax.block_until_ready(executable(*placed))',
     '                    profile_inputs = [fresh_placed() for _ in range(3)]\n                    with jax.profiler.trace(profile, profiler_options=options):\n                        for fresh in profile_inputs:\n                            jax.block_until_ready(executable(*fresh))'),
]
for old, new in changes:
    assert source.count(old) == 1, old
    source = source.replace(old, new)
probe.write_text(source, encoding='utf-8', newline='\n')

generated = []
for name in ('tpu_v5e4_split_dma_mxu_runner.sh', 'stage_v5e4_split_dma_mxu.py',
             'launch_v5e4_split_dma_mxu.py'):
    target = root / 'validation' / rename(name)
    if target.exists():
        raise FileExistsError(target)
    content = rename((root / 'validation' / name).read_text(encoding='utf-8'))
    target.write_text(content, encoding='utf-8', newline='\n')
    generated.append(target)

archive = root / '.local/tpubeam-split-dma-mxu-donate-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-split-dma-mxu-donate-package-74ac03d1.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a new probe label')
entries = {'validation/tpu_v5e4_split_dma_mxu_donate_probe.py': probe,
           'validation/tpu_v5e4_split_dma_mxu_donate_runner.sh': generated[0]}
digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in entries.items()}
checksums = ''.join(f'{digest}  {name}\n' for name, digest in sorted(digests.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for name, path in entries.items():
        tar.add(path, arcname=name, recursive=False)
    info = tarfile.TarInfo('SPLIT-DMA-MXU-DONATE-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'node': 'codex-flex-261116-74ac03d1',
            'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
            'archive_bytes': archive.stat().st_size, 'files': digests}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
