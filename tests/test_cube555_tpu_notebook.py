"""Exercise the shipped notebook's option consumer and cache compatibility."""

import hashlib
import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import sys
import tarfile
import tempfile
import urllib.request

import pytest

from notebooks import run_cube555_tpu_cache as cache_harness


NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/cube555_tpu_beam_q.ipynb'
CELLS = {cell['id']: ''.join(cell['source'])
         for cell in json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
         if cell['cell_type'] == 'code'}


def _configure(monkeypatch, tmp_path, **settings):
    import os
    from jax._src.lib import xla_client

    for name in os.environ:
        if name.startswith('TPUBS_'):
            monkeypatch.delenv(name)
    for key, value in {'WORK': str(tmp_path), **settings}.items():
        monkeypatch.setenv('TPUBS_' + key, str(value))
    cache = str(tmp_path / 'cache')
    if os.name == 'nt':
        cache = '\\\\?\\' + cache
    monkeypatch.setenv('JAX_COMPILATION_CACHE_DIR', cache)
    namespace = {}
    exec(compile(CELLS['cube555-1'], 'notebook-config', 'exec'), namespace)
    devices = [SimpleNamespace(
        id=rank, device_kind='test-v5e', coords=(rank, 0, 0), core_on_chip=0,
        process_index=0, client=SimpleNamespace(platform_version='test'),
        memory_stats=lambda: {'bytes_limit': 16 << 30}) for rank in range(8)]
    monkeypatch.setattr(xla_client, 'get_topology_for_devices',
                        lambda _: SimpleNamespace(fingerprint=lambda: 123))
    logger = logging.getLogger('jax._src.compiler')
    monkeypatch.setattr(logger, 'handlers', logger.handlers.copy())
    monkeypatch.setattr(logger, 'level', logger.level)
    monkeypatch.setattr(logger, 'propagate', logger.propagate)
    namespace.update(
        selected_devices=devices, snapshot_sha='source', ARTGOR_SHA='loader',
        CHECKPOINT_SHA='weights', PUZZLE_SHA='puzzle', runtime=('jax', 'libtpu'),
        installed=lambda _: 'test', attached=lambda _: None, tarfile=tarfile,
        sha256=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(),
        jax=SimpleNamespace(config=SimpleNamespace(update=lambda *_: None)))
    exec(compile(CELLS['cube555-cache'], 'notebook-cache', 'exec'), namespace)
    return namespace


def _legacy_archive(path, profile):
    # Format 1 predates both new execution options. The executable itself is a
    # placeholder: these tests exercise matching/dispatch, never XLA loading.
    profile = {key: value for key, value in profile.items()
               if key not in ('s3_peer_batch_size', 'packed_frontier_moves', 'owned_aot')}
    key = 'jit_test-' + 'a' * 64
    payload = json.dumps({'format': 1, 'profile': profile, 'keys': [key]}).encode()
    with tarfile.open(path, 'w:gz') as archive:
        for name, data in [('cache-profile.json', payload), (key + '-cache', b'test')]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def test_notebook_forwards_measured_execution_options_to_public_preparation(monkeypatch, tmp_path):
    other = _configure(monkeypatch, tmp_path / 'other', PROFILE='k100m')
    assert (other['BEAM'], other['SHARDS'], other['PARENTS_PER_RING']) == (100_000_000, 32, 256)
    stale = tmp_path / 'old-source.tar.gz'
    _legacy_archive(stale, dict(other['cache_profile'], source_sha256='old-source'))
    namespace = _configure(monkeypatch, tmp_path, PROFILE='k1m', CACHE_TAR=stale)
    assert namespace['cache_seed_state'] == 'profile_mismatch'
    assert namespace['cache_profile']['s3_peer_batch_size'] == 4
    assert namespace['cache_profile']['packed_frontier_moves'] is True

    class Prepared(Exception):
        pass

    def prepare(*args, **kwargs):
        assert kwargs['beam_width'] == 1_048_576
        assert kwargs['shard_count'] == 16 and kwargs['parents_per_slot'] == 512
        assert kwargs['rings_per_consume'] == 16 and kwargs['final_chunk_width'] == 4096
        assert kwargs['s3_peer_batch_size'] == 4
        assert kwargs['packed_frontier_moves'] is True
        assert kwargs['reuse_frontier'] is True
        raise Prepared

    monkeypatch.setitem(sys.modules, 'tpu_beam_search', SimpleNamespace(prepare_permutation_search=prepare))
    monkeypatch.setitem(sys.modules, 'benchmarks.beam_cube555_model_search_physical_gate', SimpleNamespace(
        _prepare_cube555_scorer=lambda *_, **__: (None, ()),
        load_competition_task=lambda *_, **__: None))
    monkeypatch.setitem(sys.modules, 'benchmarks.layernorm_quality', SimpleNamespace(
        load_puzzle=lambda *_, **__: SimpleNamespace(moves=None, solved=None)))
    namespace.update(payload=tmp_path, artgor=tmp_path, mesh=None,
                     NamedSharding=lambda *_: None, P=lambda: None)
    with pytest.raises(Prepared):
        exec(compile(CELLS['cube555-4'], 'notebook-search', 'exec'), namespace)


@pytest.mark.parametrize('dataset_upload', [False, True])
def test_shipped_notebook_zip_loads_current_public_api_before_downloading_model(
        monkeypatch, tmp_path, dataset_upload):
    # Exercise the actual Kaggle attachment resolution against an unrelated
    # extracted archive. Stop at the first network request, after loader validation.
    bundle = NOTEBOOK.with_name(cache_harness.INPUTS_NAME)
    (tmp_path / 'source.tar.gz').write_bytes(b'unrelated release')
    if dataset_upload:
        # Kaggle extracts archives recursively unless uploaded as opaque files.
        mount = tmp_path / 'project'
        mount.mkdir()
        (mount / (bundle.name + '.bin')).write_bytes(bundle.read_bytes())
        namespace = _configure(monkeypatch, tmp_path, INPUT=tmp_path)
    else:
        namespace = _configure(monkeypatch, tmp_path, INPUT=tmp_path, INPUTS_ZIP=bundle)
    extraction_dir = ('\\\\?\\' if sys.platform == 'win32' else '') + str(tmp_path)
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: extraction_dir)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    namespace['sys'] = sys

    class Download(Exception):
        pass

    def stop(*args):
        raise Download

    monkeypatch.setattr(urllib.request, 'urlretrieve', stop)
    with pytest.raises(Download):
        exec(compile(CELLS['cube555-3'], 'notebook-attachments', 'exec'), namespace)
    for module in ('beam_permutation_search.py', 'beam_owned_aot.py'):
        name = Path('src/tpu_beam_search') / module
        assert (namespace['source'] / name).read_text(encoding='utf-8') == (
            NOTEBOOK.parents[1] / name).read_text(encoding='utf-8')


def test_notebook_legacy_cache_uses_old_defaults_and_rejects_changed_options(monkeypatch, tmp_path):
    baseline = _configure(monkeypatch, tmp_path / 'baseline', BEAM=100_000_000,
                          PARENTS=256, SHARDS=32, FINAL_CHUNK=4096)
    archive = tmp_path / 'legacy.tar.gz'
    _legacy_archive(archive, baseline['cache_profile'])
    same = _configure(monkeypatch, tmp_path / 'same', CACHE_TAR=archive)
    assert same['cache_seed_state'] == 'loaded'
    assert same['cache_profile'] == baseline['cache_profile']
    assert same['BEAM'] == 100_000_000
    assert same['SHARDS'] == 32
    assert same['S3_PEER_BATCH_SIZE'] is None
    assert same['PACKED_FRONTIER_MOVES'] is False
    changed = _configure(monkeypatch, tmp_path / 'changed', CACHE_TAR=archive,
                         S3_PEER_BATCH_SIZE=4, PACKED_FRONTIER_MOVES=1)
    assert changed['cache_seed_state'] == 'profile_mismatch'
    assert not changed['expected_cache_keys']
    assert changed['BEAM'] == 1000
    assert changed['SHARDS'] is None
    assert changed['S3_PEER_BATCH_SIZE'] == 4
    assert changed['PACKED_FRONTIER_MOVES'] is True

    stale = tmp_path / 'old-source.tar.gz'
    _legacy_archive(stale, dict(baseline['cache_profile'], source_sha256='old-source'))
    fallback = _configure(monkeypatch, tmp_path / 'fallback', CACHE_TAR=stale)
    assert fallback['cache_seed_state'] == 'profile_mismatch'
    assert fallback['BEAM'] == 1000
    assert fallback['cache_profile']['geometry_overrides'] == dict.fromkeys(
        baseline['cache_profile']['geometry_overrides'])
    assert not fallback['expected_cache_keys']
    assert not list(fallback['cache_dir'].glob('*-cache'))
    with pytest.raises(RuntimeError, match='No compatible precompiled TPU cache'):
        _configure(monkeypatch, tmp_path / 'strict', CACHE_TAR=stale, REQUIRE_PRECOMPILED=1)


def test_notebook_rejects_packed_moves_without_packed_arena(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='Packed frontier moves require'):
        _configure(monkeypatch, tmp_path, PACKED_FRONTIER_MOVES=1, REUSE_FRONTIER=0)


def test_notebook_wraps_public_preparation_with_exact_optional_aot_profile(monkeypatch, tmp_path, capsys):
    from dataclasses import asdict
    import tpu_beam_search
    from tpu_beam_search.beam_owned_aot import _active_cache

    namespace = _configure(monkeypatch, tmp_path, OWNED_AOT=1, OWNED_AOT_WRITE=1,
                           PARENTS=256, RINGS=16, SHARDS=32, FINAL_CHUNK=4096,
                           S3_PEER_BATCH_SIZE=4, PACKED_FRONTIER_MOVES=1, REUSE_FRONTIER=1)
    namespace['cache_profile']['source_sha256'] = 'a' * 64
    namespace['jax'].tree = SimpleNamespace(leaves=lambda _: [])

    class Prepared(Exception):
        pass

    def prepare(*args, **kwargs):
        directory, profile, write = _active_cache.get()
        assert write is True
        assert directory.parent == namespace['cache_dir'] / 'owned-aot'
        assert len(directory.name) == 64
        assert profile['source_sha256'] == 'a' * 64
        assert profile['geometry']['parents_per_slot'] == kwargs['parents_per_slot'] == 256
        assert profile['geometry']['shard_count'] == kwargs['shard_count'] == 32
        assert profile['geometry']['rings_per_consume'] == kwargs['rings_per_consume'] == 16
        phases = profile['geometry']['device_memory_phases']
        assert phases and all(isinstance(pair, list) and len(pair) == 2 for pair in phases)
        assert profile['geometry']['estimated_device_peak_bytes_per_rank'] == max(
            size for _, size in phases)
        assert profile['public_prepare'] == {key: value for key, value in kwargs.items() if key != 'mesh'}
        assert profile['consumer_static_config']['period'] == 64
        assert kwargs['score_scale'] == 1024 and kwargs['score_max_q'] == 300.0
        assert kwargs['sparse_s2'] and kwargs['stop_on_found']
        assert kwargs['s3_peer_batch_size'] == 4 and kwargs['packed_frontier_moves']
        actual_geometry = namespace['aot_geometry']
        # A fresh JSON manifest contains lists; the public geometry retains
        # its tuple-of-phase-pairs ABI. Strict comparison must use JSON values.
        namespace['seed_manifest']['geometry'] = json.loads(json.dumps(asdict(actual_geometry)))

        def search(*args, **kwargs):
            assert namespace['geometry'] == profile['geometry']
            raise Prepared

        return SimpleNamespace(geometry=actual_geometry, search=search)

    monkeypatch.setattr(tpu_beam_search, 'prepare_permutation_search', prepare)
    monkeypatch.setitem(sys.modules, 'benchmarks.beam_cube555_model_search_physical_gate', SimpleNamespace(
        _prepare_cube555_scorer=lambda *_, **__: (None, ()),
        load_competition_task=lambda *_, **__: SimpleNamespace(initial_state=(0,))))
    monkeypatch.setitem(sys.modules, 'benchmarks.layernorm_quality', SimpleNamespace(
        load_puzzle=lambda *_, **__: SimpleNamespace(moves=None, solved=None)))
    namespace.update(payload=tmp_path, artgor=tmp_path, mesh=None, hashlib=hashlib,
                     REQUIRE_PRECOMPILED=True,
                     NamedSharding=lambda *_: None, P=lambda: None)
    with pytest.raises(Prepared):
        exec(compile(CELLS['cube555-4'], 'notebook-search-aot', 'exec'), namespace)
    assert _active_cache.get() is None
    output = capsys.readouterr().out
    assert 'Known buffers per chip' in output
    assert 'Source-phase peak estimate per chip' in output
    assert 'additional XLA scratch unknown' in output


def test_notebook_extracts_optional_aot_from_same_archive_and_preserves_legacy_optout(monkeypatch, tmp_path):
    baseline = _configure(monkeypatch, tmp_path / 'base', OWNED_AOT=1)
    key = 'jit_actual-' + 'a' * 64
    member = 'owned-aot/' + 'b' * 64 + '/consumer-block-owned-w16.pkl'
    manifest = dict(format=1, profile=baseline['cache_profile'], keys=[key],
                    owned_aot={'files': [member]})
    archive_path = tmp_path / 'aot-seed.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        for name, data in [('cache-profile.json', json.dumps(manifest).encode()),
                           (key + '-cache', b'backend'), (member, b'trusted-aot')]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    seeded = _configure(monkeypatch, tmp_path / 'seeded', CACHE_TAR=archive_path)
    assert seeded['OWNED_AOT'] is True
    assert seeded['expected_cache_keys'] == {key}
    assert (seeded['cache_dir'] / member).read_bytes() == b'trusted-aot'
    optout = _configure(monkeypatch, tmp_path / 'optout', CACHE_TAR=archive_path, OWNED_AOT=0)
    assert optout['cache_seed_state'] == 'profile_mismatch'
    assert optout['OWNED_AOT'] is False
    with monkeypatch.context() as different_python:
        different_python.setattr(sys, 'version_info', (3, 99, 0))
        fallback = _configure(different_python, tmp_path / 'python', CACHE_TAR=archive_path)
    assert fallback['cache_seed_state'] == 'profile_mismatch'
    assert not fallback['OWNED_AOT'] and not fallback['expected_cache_keys']


@pytest.mark.parametrize(('strict', 'miss_kind', 'error'), [
    (True, 'seeded', 'seeded executable missed'),
    (False, 'seeded', None),
    (True, 'unseeded', 'unseeded used program'),
    (False, 'unseeded', None),
    (True, None, None),
], ids=['strict-miss-then-hit', 'permissive-miss-then-hit',
        'strict-new-compilation', 'permissive-new-compilation', 'unused-seed'])
def test_notebook_result_guard_preserves_misses_and_unused_seed_scope(
        monkeypatch, tmp_path, strict, miss_kind, error):
    import numpy as np

    namespace = _configure(monkeypatch, tmp_path, ROW=0)
    seeded = 'jit_seed-' + 'a' * 64
    unused = 'jit_unused-' + 'b' * 64
    unseeded = 'jit_new-' + 'c' * 64
    namespace['expected_cache_keys'] = {seeded, unused} if miss_kind is None else {seeded}
    events = namespace['cache_events']

    def event(prefix, key):
        events.emit(logging.LogRecord('jax._src.compiler', logging.DEBUG, '', 0,
                                     prefix + ' %s with key %s', ('jit_test', key), None))

    if miss_kind:
        event('PERSISTENT COMPILATION CACHE MISS for',
              seeded if miss_kind == 'seeded' else unseeded)
    event('Persistent compilation cache hit for', seeded)
    if miss_kind == 'unseeded':
        event('Persistent compilation cache hit for', unseeded)
    for key in events.hits | events.misses:
        (namespace['cache_dir'] / (key + '-cache')).write_bytes(b'test')
    namespace.update(
        np=np, hashlib=hashlib, solutions=[], geometry={}, elapsed_s=0,
        owned_aot_info={'enabled': False, 'status': 'disabled'},
        REQUIRE_PRECOMPILED=strict, cache_seed_state='loaded',
        devices=namespace['selected_devices'],
        task=SimpleNamespace(initial_state=np.array([0], dtype=np.uint8)),
        result=SimpleNamespace(status='depth_limit', published=SimpleNamespace(
            depth=0, counts=(0,) * 8, history=SimpleNamespace(directory=None))))
    if error:
        with pytest.raises(RuntimeError, match=error):
            exec(compile(CELLS['cube555-5'], 'notebook-result', 'exec'), namespace)
    else:
        exec(compile(CELLS['cube555-5'], 'notebook-result', 'exec'), namespace)
    cache = json.loads((tmp_path / 'cube555-search.json').read_text())['cache']
    assert cache['seed_hits'] == [seeded]
    assert cache['seed_miss_keys'] == ([seeded] if miss_kind == 'seeded' else [])
    assert cache['unseeded_miss_keys'] == ([unseeded] if miss_kind == 'unseeded' else [])
    assert cache['unused_seed_keys'] == ([unused] if miss_kind is None else [])
    assert cache['missing_seed_hits'] == []


@pytest.mark.parametrize(('hits', 'misses', 'error'), [
    (['seeded'], ['seeded'], '1 seeded misses'),
    ([], [], '1 missing hits'),
    (['seeded'], ['new'], 'unseeded used programs'),
    (['seeded'], [], None),
], ids=['miss-then-hit', 'missing-required-hit', 'new-compilation', 'required-hit'])
def test_cache_harness_requires_exact_seed_replay(monkeypatch, tmp_path, hits, misses, error):
    if sys.platform == 'win32':
        tmp_path = Path('\\\\?\\' + str(tmp_path))
    keys = {'seeded': 'jit_seed-' + 'a' * 64, 'new': 'jit_new-' + 'b' * 64}
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    (cache_dir / (keys['seeded'] + '-cache')).write_bytes(b'test')
    common = dict(status='stop', published_counts=[1], geometry={}, exactly_replayed_paths=[],
                  elapsed_s_including_first_compile=0)
    base_cache = dict(directory=str(cache_dir), profile={}, keys=[keys['seeded']])
    prewarm = dict(common, cache=dict(base_cache))
    warm = dict(common, cache=dict(base_cache,
        seed_hits=[keys[key] for key in hits], miss_keys=[keys[key] for key in misses]))
    monkeypatch.setattr(cache_harness, 'execute_phase',
                        lambda *_, archive=None, **__: (prewarm if archive is None else warm, 0))
    args = SimpleNamespace(output=tmp_path / 'output', notebook=NOTEBOOK,
                           source_tar=tmp_path / 'source.tar.gz', artgor_source=tmp_path,
                           dataset=tmp_path, existing_cache=None)
    if error:
        with pytest.raises(ValueError, match=error):
            cache_harness.build_and_verify(args)
        assert not (args.output / 'cache-verification.json').exists()
    else:
        cache_harness.build_and_verify(args)
        assert json.loads((args.output / 'cache-verification.json').read_text())['required_keys'] == 1


@pytest.mark.parametrize('warm_status', ['loaded', 'jit_fallback_missing'])
def test_cache_harness_seeds_actual_backend_programs_after_owned_aot_export(monkeypatch, tmp_path, warm_status):
    if sys.platform == 'win32':
        tmp_path = Path('\\\\?\\' + str(tmp_path))
    key = 'jit_actual-' + 'a' * 64
    skipped_owned_key = 'jit_call_owned-' + 'b' * 64
    cache_dir = tmp_path / 'backend'
    aot_dir = tmp_path / 'owned'
    cache_dir.mkdir()
    aot_dir.mkdir()
    (cache_dir / (key + '-cache')).write_bytes(b'backend')
    aot_name = 'consumer-block-owned-w16.pkl'
    (aot_dir / aot_name).write_bytes(b'trusted-aot')
    common = dict(status='stop', published_counts=[1], geometry={}, exactly_replayed_paths=[],
                  elapsed_s_including_first_compile=0)
    aot = dict(enabled=True, status='written', directory=str(aot_dir),
               profile_key='c' * 64, files=[aot_name])
    base_cache = dict(directory=str(cache_dir), profile={'owned_aot': True},
                      keys=[key], owned_aot=dict(aot, status='loaded'))
    export = dict(common, cache=dict(base_cache, keys=[key, skipped_owned_key], owned_aot=aot))
    prewarm = dict(common, cache=dict(base_cache))
    warm = dict(common, cache=dict(base_cache, seed_hits=[key], miss_keys=[],
                                  owned_aot=dict(aot, status=warm_status)))
    with pytest.raises(ValueError, match='Owned consumer AOT was not loaded'):
        cache_harness.write_archive(tmp_path / 'export-is-not-the-seed.tar.gz', export)
    calls = []

    def execute(script, notebook, work, env, **kwargs):
        calls.append((work.name, env, kwargs))
        assert env['TPUBS_OWNED_AOT'] == '1'
        assert env['TPUBS_PROFILE'] == 'k100m'
        assert env['JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS'] == '0'
        assert Path(env['TPUBS_INPUTS_ZIP']) == NOTEBOOK.with_name(cache_harness.INPUTS_NAME)
        assert not env['TPUBS_SOURCE_TAR'] and not env['TPUBS_ARTGOR_SOURCE']
        assert Path(env['TPUBS_DATASET']) == work.parent / 'aot-export/payload'
        if work.name == 'aot-export':
            assert kwargs['owned_aot_write'] is True
            assert kwargs['existing_cache'] == cache_dir
            return export, 1
        if work.name == 'prewarm':
            assert kwargs['existing_cache'] == cache_dir
            assert kwargs['owned_aot_directory'] == aot_dir
            assert not kwargs.get('owned_aot_write', False)
            return prewarm, 2
        assert kwargs.get('existing_cache') is None
        assert kwargs['archive'].is_file()
        return warm, 3

    monkeypatch.setattr(cache_harness, 'execute_phase', execute)
    output = tmp_path / 'output'
    monkeypatch.setattr(sys, 'argv', [
        'run_cube555_tpu_cache.py', '--inputs-zip', str(NOTEBOOK.with_name(cache_harness.INPUTS_NAME)),
        '--profile', 'k100m', '--owned-aot', '--output', str(output), '--existing-cache', str(cache_dir)])
    if warm_status != 'loaded':
        with pytest.raises(ValueError, match='Owned consumer AOT was not loaded'):
            cache_harness.main()
        assert not (output / 'cache-verification.json').exists()
    else:
        cache_harness.main()
        receipt = json.loads((output / 'cache-verification.json').read_text())
        assert receipt['required_keys'] == 1
        assert receipt['owned_aot'] == {'enabled': True, 'warm_status': 'loaded'}
        assert [stage['mode'] for stage in receipt['seed_stages']] == [
            'owned_aot_export', 'backend_seed_with_owned_aot']
        with tarfile.open(output / cache_harness.CACHE_NAME) as archive:
            manifest = json.load(archive.extractfile('cache-profile.json'))
            assert manifest['keys'] == [key]  # The skipped backend lookup is not a cache hit.
            assert manifest['owned_aot']['backend_seed_stage'] == 'backend_seed_with_owned_aot'
            assert manifest['owned_aot']['files'] == ['owned-aot/' + 'c' * 64 + '/' + aot_name]
            assert skipped_owned_key + '-cache' not in archive.getnames()
            assert archive.extractfile(manifest['owned_aot']['files'][0]).read() == b'trusted-aot'
    assert [call[0] for call in calls] == ['aot-export', 'prewarm', 'warm']
