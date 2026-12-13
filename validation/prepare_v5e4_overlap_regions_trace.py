"""Build a profiling-only overlay, leaving the validated implementation untouched."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile


root = Path(__file__).resolve().parents[1]
original = root / 'src/tpu_beam_search/beam_overlap_local_transport.py'
profiled = root / '.local/overlap-regions-src/beam_overlap_local_transport.py'
profiled.parent.mkdir(parents=True, exist_ok=True)
if profiled.exists():
    raise FileExistsError(profiled)
source = original.read_text(encoding='utf-8')
before = '''            lax.fori_loop(0, capacity // 128, start_tile, jnp.int32(0))

            @pl.when(epoch == 0)
            def append_local():
                _resident_append_body(ai, bi, source, ci, admission, source_offsets, failure, ao, bo, co,
                    tile, first, second, plan_v, offsets_v, control_v, fatal_v, append_sem,
                    shards=shards, source_capacity=source_capacity)

            lax.fori_loop(0, capacity // 128, complete_tile, jnp.int32(0))
'''
after = '''            with jax.named_scope('beam_peer_start'):
                lax.fori_loop(0, capacity // 128, start_tile, jnp.int32(0))

            with jax.named_scope('beam_local_append'):
                @pl.when(epoch == 0)
                def append_local():
                    _resident_append_body(ai, bi, source, ci, admission, source_offsets, failure, ao, bo, co,
                        tile, first, second, plan_v, offsets_v, control_v, fatal_v, append_sem,
                        shards=shards, source_capacity=source_capacity)

            with jax.named_scope('beam_peer_wait'):
                lax.fori_loop(0, capacity // 128, complete_tile, jnp.int32(0))
'''
assert source.count(before) == 1
profiled.write_text(source.replace(before, after), encoding='utf-8', newline='\n')

def rename(text):
    return (text.replace('overlap-engine-trace', 'overlap-regions-trace')
                .replace('overlap_engine_trace', 'overlap_regions_trace')
                .replace('OVERLAP-ENGINE-TRACE', 'OVERLAP-REGIONS-TRACE')
                .replace('overlap engine trace', 'overlap regions trace'))

names = ('tpu_v5e4_overlap_engine_trace.py', 'tpu_v5e4_overlap_engine_trace_runner.sh',
         'stage_v5e4_overlap_engine_trace.py', 'launch_v5e4_overlap_engine_trace.py')
generated = []
for name in names:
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

archive = root / '.local/tpubeam-overlap-regions-trace-74ac03d1.tar.gz'
receipt = root / 'test_results/v5e4-overlap-regions-trace-package-74ac03d1.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a new probe label')
entries = {
    'src/tpu_beam_search/beam_overlap_local_transport.py': profiled,
    'validation/tpu_v5e4_overlap_regions_trace.py': generated[0],
    'validation/tpu_v5e4_overlap_regions_trace_runner.sh': generated[1],
}
digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in entries.items()}
checksums = ''.join(f'{digest}  {name}\n' for name, digest in sorted(digests.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
    for name, path in entries.items():
        tar.add(path, arcname=name, recursive=False)
    info = tarfile.TarInfo('OVERLAP-REGIONS-TRACE-SHA256SUMS')
    info.size = len(checksums)
    tar.addfile(info, BytesIO(checksums))
document = {'status': 'packaged', 'node': 'codex-flex-261116-74ac03d1',
            'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
            'archive_bytes': archive.stat().st_size,
            'unannotated_source_sha256': sha256(original.read_bytes()).hexdigest(),
            'files': digests}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps(document, indent=2))
