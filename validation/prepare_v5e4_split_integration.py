"""Freeze the opt-in S3 split transport and its physical four-chip suite."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
validation = root / 'validation'

def generated(source, target, substitutions, *, require_all=True):
    destination = validation / target
    content = (validation / source).read_text(encoding='utf-8')
    for old, new in substitutions:
        if require_all:
            assert old in content, (source, old)
        content = content.replace(old, new)
    if destination.exists():
        assert destination.read_text(encoding='utf-8') == content, destination
    else:
        destination.write_text(content, encoding='utf-8', newline='\n')

generated('tpu_v5e4_integrated_overlap_benchmark.py', 'tpu_v5e4_split_integration_benchmark.py', [
    ('TPU_TEST_OVERLAP_LOCAL', 'TPU_TEST_SPLIT_PEER'),
    ("'overlap_local_transport': overlap", "'split_peer_transport': overlap"),
    ('experimental_overlap_local_transport=overlap', 'experimental_split_peer_transport=overlap'),
])
generated('tpu_v5e4_histogram_ring.py', 'tpu_v5e4_split_integration_pressure.py', [
    ("experimental_overlap_local_transport=os.environ.get('TPU_TEST_OVERLAP_LOCAL')",
     "experimental_split_peer_transport=os.environ.get('TPU_TEST_SPLIT_PEER')"),
])
generated('tpu_v5e4_integrated_overlap_compare.py', 'tpu_v5e4_split_integration_compare.py', [
    ('integrated-overlap', 'split-integration'),
    ("'overlap_local_transport'", "'split_peer_transport'"),
    ("assert trained.pop('experimental_overlap_local_transport') is True",
     "assert trained.pop('experimental_overlap_local_transport') is False\n"
     "assert trained.pop('experimental_split_peer_transport') is True"),
])
generated('tpu_v5e4_integrated_overlap_runner.sh', 'tpu_v5e4_split_integration_runner.sh', [
    ('integrated-overlap', 'split-integration'),
    ('integrated_overlap', 'split_integration'),
    ('INTEGRATED-OVERLAP', 'SPLIT-INTEGRATION'),
    ('cp -a "$ROOT/work/."', 'cp -a "$ROOT/integrated-overlap-work/."'),
    ('TPU_TEST_OVERLAP_LOCAL', 'TPU_TEST_SPLIT_PEER'),
    ('validation/tpu_v5e4_histogram_ring.py', 'validation/tpu_v5e4_split_integration_pressure.py'),
    ('--experimental-overlap-local-transport', '--experimental-split-peer-transport'),
])
for source, target in [('stage_v5e4_split_peer_s1.py', 'stage_v5e4_split_integration.py'),
                       ('launch_v5e4_split_peer_s1.py', 'launch_v5e4_split_integration.py')]:
    generated(source, target, [('split-peer-s1', 'split-integration'),
                               ('split_peer_s1', 'split_integration'),
                               ('split peer s1', 'split integration')], require_all=False)

names = [f'src/tpu_beam_search/{name}.py' for name in (
    'beam_ring_exchange', 'beam_split_peer_exchange_experimental', 'beam_ring_round',
    'beam_ring_candidate', 'beam_fixed_score_depth', 'beam_model_depth', 'beam_search_api', 'cli')]
names += [f'validation/tpu_v5e4_split_integration_{name}' for name in (
    'benchmark.py', 'pressure.py', 'compare.py', 'runner.sh')]
archive = root / '.local/tpubeam-split-integration-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-split-integration-package-74ac03d1.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a new suite label')
files = {name: sha256((root / name).read_bytes()).hexdigest() for name in names}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for name in names:
        tar.add(root / name, arcname=name, recursive=False)
    info = tarfile.TarInfo('SPLIT-INTEGRATION-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'node': 'codex-flex-261116-74ac03d1',
            'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
            'archive_bytes': archive.stat().st_size, 'files': files}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
