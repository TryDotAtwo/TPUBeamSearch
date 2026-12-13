"""Freeze the S1 producer inside a split-peer S3 interval for v5e testing."""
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

trace = '''            if os.environ.get('TPU_TEST_CAPTURE_TRACE') == '1':
                profile = run_root / ('score-peer-profile-' + output.stem)
                options = jax.profiler.ProfileOptions()
                options.python_tracer_level = 0
                options.advanced_configuration = {'tpu_trace_mode': 'TRACE_COMPUTE_AND_SYNC',
                    'tpu_num_chips_to_profile_per_task': 4}
                with jax.profiler.trace(profile, profiler_options=options):
                    jax.block_until_ready(executable(*placed))
                archive_path = run_root / 'results' / ('score-peer-profile-' + output.stem + '.tar.gz')
                with tarfile.open(archive_path, 'x:gz') as archive:
                    for item in sorted(profile.rglob('*')):
                        if item.is_file():
                            archive.add(item, arcname=item.relative_to(profile).as_posix())
                report['runs'][label]['profile'] = {'sha256': sha256(archive_path.read_bytes()).hexdigest(),
                    'bytes': archive_path.stat().st_size}
                save()
'''
generated('tpu_v5e4_split_integration_benchmark.py', 'tpu_v5e4_score_peer_benchmark.py', [
    ('import statistics\n', 'import statistics\nimport tarfile\n'),
    ('TPU_TEST_SPLIT_PEER', 'TPU_TEST_SCORE_PEER'),
    ("'split_peer_transport': overlap", "'split_peer_score_overlap': overlap"),
    ('experimental_split_peer_transport=overlap,',
     'experimental_split_peer_transport=True, experimental_split_peer_score_overlap=overlap,'),
    ('experimental_prefetch_score_groups=False', 'experimental_prefetch_score_groups=True'),
    ("            save()\n        report['status'] = 'passed'",
     "            save()\n" + trace + "        report['status'] = 'passed'"),
])
generated('tpu_v5e4_split_integration_compare.py', 'tpu_v5e4_score_peer_compare.py', [
    ('split-integration', 'score-peer'),
    ("'split_peer_transport'", "'split_peer_score_overlap'"),
    ("assert trained.pop('experimental_split_peer_transport') is True",
     "assert trained.pop('experimental_split_peer_transport') is True\n"
     "assert trained.pop('experimental_split_peer_score_overlap') is True"),
])
generated('tpu_v5e4_split_integration_runner.sh', 'tpu_v5e4_score_peer_runner.sh', [
    ('split-integration', 'score-peer'),
    ('split_integration', 'score_peer'),
    ('SPLIT-INTEGRATION', 'SCORE-PEER'),
    ('cp -a "$ROOT/integrated-overlap-work/."', 'cp -a "$ROOT/split-integration-work/."'),
    ('TPU_TEST_SPLIT_PEER', 'TPU_TEST_SCORE_PEER'),
    ('validation/tpu_v5e4_score_peer_pressure.py', 'validation/tpu_v5e4_score_peer_pressure.py'),
    ('export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1',
     'export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1 TPU_TEST_CAPTURE_TRACE=1\n'
     'export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"'),
    ('--experimental-split-peer-transport --zobrist',
     '--experimental-split-peer-transport --experimental-split-peer-score-overlap --zobrist'),
])
for source, target in [('stage_v5e4_split_integration.py', 'stage_v5e4_score_peer.py'),
                       ('launch_v5e4_split_integration.py', 'launch_v5e4_score_peer.py')]:
    generated(source, target, [('split-integration', 'score-peer'),
                               ('split_integration', 'score_peer'),
                               ('split integration', 'score peer')], require_all=False)

names = [f'src/tpu_beam_search/{name}.py' for name in (
    'beam_ring_exchange', 'beam_split_peer_exchange_experimental', 'beam_ring_round',
    'beam_ring_candidate', 'beam_fixed_score_depth', 'beam_model_depth', 'beam_search_api', 'cli')]
names += [f'validation/tpu_v5e4_score_peer_{name}' for name in (
    'benchmark.py', 'pressure.py', 'compare.py', 'runner.sh')]
archive = root / '.local/tpubeam-score-peer-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-score-peer-package-74ac03d1.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a new suite label')
files = {name: sha256((root / name).read_bytes()).hexdigest() for name in names}
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for name in names:
        tar.add(root / name, arcname=name, recursive=False)
    info = tarfile.TarInfo('SCORE-PEER-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'node': 'codex-flex-261116-74ac03d1',
            'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
            'archive_bytes': archive.stat().st_size, 'files': files}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
