"""Exercise the shipped notebook's option consumer and cache compatibility."""

import hashlib
import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import sys
import tarfile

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
               if key not in ('s3_peer_batch_size', 'packed_frontier_moves')}
    key = 'jit_test-' + 'a' * 64
    payload = json.dumps({'format': 1, 'profile': profile, 'keys': [key]}).encode()
    with tarfile.open(path, 'w:gz') as archive:
        for name, data in [('cache-profile.json', payload), (key + '-cache', b'test')]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def test_notebook_forwards_measured_execution_options_to_public_preparation(monkeypatch, tmp_path):
    namespace = _configure(monkeypatch, tmp_path, S3_PEER_BATCH_SIZE=4,
                           PACKED_FRONTIER_MOVES=1, REUSE_FRONTIER=1)
    assert namespace['cache_profile']['s3_peer_batch_size'] == 4
    assert namespace['cache_profile']['packed_frontier_moves'] is True

    class Prepared(Exception):
        pass

    def prepare(*args, **kwargs):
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
