import numpy as np
import pytest
from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore


@pytest.mark.parametrize('storage', ['memory', 'disk'])
def test_late_rank_failure_does_not_publish_any_rank_then_retry_succeeds(storage, tmp_path):
    store = RankHistoryStore(world_size=3, directory=tmp_path if storage == 'disk' else None)
    a,b = HistoryEntry(0xffffffff00000001,7),HistoryEntry(4,0x10002)
    with pytest.raises(ValueError,match='duplicate'):
        store.append_all_rank_layer([[(0,a)],[],[(0,b),(0,b)]],target_counts=[1,0,2],depth=0)
    for rank in (0,2):
        with pytest.raises(IndexError):
            store.read_entry(rank,0,0)
    if store.directory is not None:
        assert not list(store.directory.iterdir())
    store.append_all_rank_layer([[(0,a)],[],[(1,b),(0,a)]],target_counts=[1,0,2],depth=0)
    assert store.read_entry(0,0,0) == a
    assert store.read_entry(2,0,0) == a
    assert store.read_entry(2,0,1) == b


def test_stale_depth_and_missing_rank_cannot_advance_history():
    store = RankHistoryStore(world_size=2)
    a = HistoryEntry(3,5)
    store.append_all_rank_layer([[(0,a)],[]],target_counts=[1,0],depth=0)
    with pytest.raises(ValueError,match='depth'):
        store.append_all_rank_layer([[],[]],target_counts=[0,0],depth=0)
    with pytest.raises(ValueError,match='rank'):
        store.append_all_rank_layer([[]],target_counts=[0],depth=1)
    store.append_all_rank_layer([[],[(0,a)]],target_counts=[0,1],depth=1)
    assert store.read_entry(0,0,0) == a
    assert store.read_entry(1,1,0) == a


def test_generator_failure_does_not_publish_earlier_valid_rank():
    store = RankHistoryStore(world_size=2)
    a = HistoryEntry(3,5)
    def failed_copy():
        yield 0,a
        raise RuntimeError('incomplete host transfer')
    with pytest.raises(RuntimeError,match='incomplete'):
        store.append_all_rank_layer([[(0,a)],failed_copy()],target_counts=[1,1],depth=0)
    with pytest.raises(IndexError):
        store.read_entry(0,0,0)


def test_history_zero_count_rejects_u32_max_index_and_one_count_accepts_zero(monkeypatch):
    from tpu_beam_search import beam_history

    store = RankHistoryStore(world_size=2)
    live = HistoryEntry(0, 0)
    store.append_all_rank_layer(
        [[], [(0, live)]], target_counts=[0, 1], depth=0)

    with pytest.raises(IndexError, match="history parent index out of range"):
        store.read_entry(0, 0, 0xFFFFFFFF)
    assert store.read_entry(1, 0, 0) == live

    def forbid_gather(*args):
        pytest.fail('invalid or empty query reached the history backing')

    monkeypatch.setattr(beam_history, '_gather_history_arrays', forbid_gather)
    parents, routes = store.read_many(0, 0, np.empty(0, np.uint64))
    assert (parents.shape, parents.dtype) == ((0,), np.uint64)
    assert (routes.shape, routes.dtype) == ((0,), np.uint32)
    for bad in (np.array([-1]), np.array([0, 2**64 - 1], np.uint64)):
        with pytest.raises(IndexError, match='history parent index out of range'):
            store.read_many(1, 0, bad)
    with pytest.raises(IndexError, match='history parent index out of range'):
        store.read_many(0, 0, [0])
    for bad in (np.array([[0]]), np.array([0.0]), np.array([True]), np.array(0)):
        with pytest.raises(ValueError, match='one-dimensional integers'):
            store.read_many(1, 0, bad)


@pytest.mark.parametrize('storage', ['memory', 'disk'])
def test_wire_layer_orders_targets_and_preserves_parent_high_word_and_route(storage, tmp_path):
    store = RankHistoryStore(world_size=2, directory=tmp_path if storage == 'disk' else None)
    high = (3 << 32) | 0xffffffff
    packed = (1 << 16) | (0xfe << 8) | 29
    records = np.array([
        [0xffffffff, 0, 7], [3, 0xffffffff, 0], [packed, 0xffffffff, 1],
        [1, 0xffffffff, 0], [1, 0, 1],
    ], dtype=np.uint32)
    empty = np.zeros((5, 0), np.uint32)
    staged = store.stage_all_rank_soa_layer(
        (records, empty), target_counts=(2, 0), depth=0,
        previous_counts=(8, high + 1), move_count=30)
    assert staged.read_entry(0, 0, 0) == HistoryEntry(7, 1)
    assert staged.read_entry(0, 0, 1) == HistoryEntry(high, packed)
    parents, routes = staged.read_many(0, 0, np.array([1, 0, 1], np.uint64))
    assert parents.dtype == np.uint64 and routes.dtype == np.uint32
    assert parents.flags.owndata and routes.flags.owndata
    np.testing.assert_array_equal(parents, [high, 7, high])
    np.testing.assert_array_equal(routes, [packed, 1, packed])
    parents[0], routes[0] = 0, 0
    assert staged.read_entry(0, 0, 1) == HistoryEntry(high, packed)
    with pytest.raises(IndexError, match='history layer out of range'):
        store.read_entry(0, 0, 0)
    with pytest.raises(ValueError, match='history parent exceeds previous logical frontier'):
        store.stage_all_rank_soa_layer(
            (records, empty), target_counts=(2, 0), depth=0,
            previous_counts=(8, high), move_count=30)


def test_checked_history_commit_defers_one_transfer_and_rejects_invalid_rank():
    import jax.numpy as jnp
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_publication

    store = RankHistoryStore(world_size=2)
    frontiers = (jnp.zeros((2, 10), jnp.uint8), jnp.zeros((2, 10), jnp.uint8))
    current = PublishedBeamDepth(0, frontiers, (1, 1), store)
    route = (1 << 16) | (17 << 8) | 2
    packed = (jnp.asarray([[0, 0], [0, 0], [route, 0]], jnp.uint32),
              jnp.zeros((3, 2), jnp.uint32))

    def publish(previous, invalid):
        return commit_final_publication(
            previous, frontier_by_rank=frontiers, history_by_rank=packed,
            target_counts=jnp.asarray([1, 1], jnp.uint32),
            common_error=jnp.zeros((2, 1, 128), jnp.uint32), completed_work=(),
            move_count=3, history_validation_error=jnp.asarray(invalid))

    with pytest.raises(ValueError, match='invalid completed device history'):
        publish(current, True)
    assert [len(layers) for layers in current.history._layers] == [0, 0]
    first = publish(current, False)
    assert first.history._layers[0][0]._records is packed[0]
    next_depth = publish(first, False)
    assert first.history._layers[0][0]._records is None
    assert next_depth.history._layers[0][1]._records is packed[0]
    next_depth.history.wait_for_transfers()
    assert next_depth.history._layers[0][1]._records is None
    assert next_depth.history.read_entry(0, 0, 0) == HistoryEntry(0, route)
    assert next_depth.history.read_entry(0, 1, 0) == HistoryEntry(0, route)


def test_disk_history_retains_wide_and_compact_layers_and_replays_cross_rank(tmp_path, monkeypatch):
    import jax.numpy as jnp
    from tpu_beam_search import beam_history
    from tpu_beam_search.beam_solution import replay_move_sequence

    monkeypatch.setattr(beam_history, '_DISK_CHUNK_ROWS', 2)
    high_parent = (1 << 63) | (1 << 32) | 7
    wide = (
        jnp.asarray([[0, 5, 7], [0, 0, high_parent >> 32], [4, 5, 0x10106]], jnp.uint32),
        jnp.asarray([[0], [0], [0x100]], jnp.uint32),
    )
    compact = (
        beam_history.pack_final_history_word(
            jnp.array([[0]], jnp.uint32), jnp.array([[0x10001]], jnp.uint32), world_size=2),
        jnp.zeros((1, 1), jnp.uint32),
    )
    observed = []

    def forbid_resolve(*args):
        pytest.fail('sparse history read attempted to resolve a full layer')

    for location in (None, tmp_path):
        root = RankHistoryStore(world_size=2, directory=location)
        first = root._stage_checked_device_layer(wide, target_counts=(3, 1), depth=0)
        storage_type = (beam_history._PackedDeviceHistory if location is None
                        else beam_history._DiskHistoryLayer)
        with monkeypatch.context() as patch:
            patch.setattr(storage_type, 'resolve', forbid_resolve)
            parents, routes = first.read_many(0, 0, [2, 0, 2])
            np.testing.assert_array_equal(parents, np.array([high_parent, 0, high_parent], np.uint64))
            np.testing.assert_array_equal(routes, [0x10106, 4, 0x10106])
            assert parents.flags.owndata and routes.flags.owndata
            if location is None:
                pending = first._layers[0][0]
                assert pending._records is None and pending._host is None
                assert pending._words.shape == (3, 3)
        last = first._stage_checked_device_layer(compact, target_counts=(1, 0), depth=1,
                                                 previous_counts=(3, 1), move_count=32)
        assert root.directory == first.directory == last.directory
        unpack = beam_history.unpack_final_history_word

        def unpack_selected(words, *, world_size):
            assert words.shape == (3,)
            return unpack(words, world_size=world_size)

        with monkeypatch.context() as patch:
            patch.setattr(storage_type, 'resolve', forbid_resolve)
            patch.setattr(beam_history, 'unpack_final_history_word', unpack_selected)
            parents, routes = last.read_many(0, 1, [0, 0, 0])
            np.testing.assert_array_equal(parents, [0, 0, 0])
            np.testing.assert_array_equal(routes, [0x10001] * 3)
            assert parents.flags.owndata and routes.flags.owndata
        if location is not None:
            assert not list(root.directory.glob('layer-*/*.wide'))
        assert last.read_entry(0, 0, 2) == HistoryEntry(high_parent, 0x10106)
        assert last.read_entry(0, 1, 0) == HistoryEntry(0, 0x10001)
        path = beam_history.reconstruct_history(
            HistoryEntry(0, 2), depth=3, world_size=2, move_count=3, read_entry=last.read_entry)
        generators = np.array([[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], np.int32)
        start = np.arange(4, dtype=np.uint8)
        goal = np.array([1, 2, 3, 0], np.uint8)
        assert path.moves == (0, 1, 2)
        assert replay_move_sequence(start, generators, path.moves, goal).reached_goal
        observed.append(path)
        if location is not None:
            assert RankHistoryStore(world_size=2, directory=location).directory != root.directory
            assert sorted(p.stat().st_size for p in root.directory.glob('layer-*/rank-*')) == [4, 12, 36]
            parents, routes = last._layers[0][0]
            assert isinstance(parents, np.memmap) and isinstance(routes, np.memmap)
            assert int(np.frombuffer(parents, dtype=np.uint64)[2]) == high_parent
            compact_parents, compact_routes = last._layers[0][1]
            assert isinstance(compact_parents, np.memmap) and isinstance(compact_routes, np.memmap)
            np.testing.assert_array_equal(compact_parents, [0])
            np.testing.assert_array_equal(compact_routes, [0x10001])
            del parents, routes, compact_parents, compact_routes
            saved_layers = tuple(root.directory.glob('layer-*/rank-*'))
            del root, first, last
            assert saved_layers and all(layer.is_file() for layer in saved_layers)
    assert observed[0] == observed[1]


@pytest.mark.parametrize('parent_bits, expected_bytes', [
    (26, bytes.fromhex('ff ff ff 7f 3f 04 00 00 04 05')),
    (27, bytes.fromhex('ff ff ff ff 3f 04 00 00 08 05')),
])
def test_five_byte_disk_history_boundary_and_wide_fallback(
        parent_bits, expected_bytes, tmp_path, monkeypatch):
    import jax.numpy as jnp
    from tpu_beam_search import beam_history

    limit = 1 << parent_bits
    maximal_route = (7 << 16) | (7 << 8) | 31
    previous = (6, 0, 0, 0, 0, 0, 0, limit)
    store = RankHistoryStore(world_size=8, directory=tmp_path)
    valid = jnp.array([[limit - 1, 4], [0, 0], [maximal_route, 0x501]], jnp.uint32)
    empty = jnp.zeros((3, 0), jnp.uint32)
    records, counts = (valid, *(empty,) * 7), (2, *(0,) * 7)
    monkeypatch.setattr(beam_history, '_DISK_CHUNK_ROWS', 1)

    for metadata in (
        {'previous_counts': previous}, {'move_count': 32},
        {'previous_counts': previous[:-1], 'move_count': 32},
        {'previous_counts': (*previous[:-1], 1 << 64), 'move_count': 32},
        {'previous_counts': previous, 'move_count': 257},
    ):
        with pytest.raises(ValueError):
            store._stage_checked_device_layer(records, target_counts=counts, depth=0, **metadata)
    assert not list(store.directory.iterdir())

    accepted = store._stage_checked_device_layer(
        records, target_counts=counts, depth=0, previous_counts=previous, move_count=32)
    rank_file, = store.directory.glob('layer-*/rank-*')
    assert rank_file.read_bytes() == expected_bytes
    assert rank_file.stat().st_size == 5 * counts[0]
    assert accepted._layers[0][0]._packed_parent_bits == parent_bits

    memory = RankHistoryStore(world_size=8, packed_ram=True)._stage_checked_device_layer(
        records, target_counts=counts, depth=0, previous_counts=previous, move_count=32)
    assert memory._layers[0][0]._data.tobytes() == expected_bytes
    assert memory.same_published_links(accepted)
    assert memory.ordered_link_digest(1, counts) == accepted.ordered_link_digest(1, counts)

    def forbid_resolve(*args):
        pytest.fail('sparse five-byte read expanded the full disk layer')

    with monkeypatch.context() as patch:
        patch.setattr(beam_history._DiskHistoryLayer, 'resolve', forbid_resolve)
        patch.setattr(beam_history._PackedMemoryLayer, 'resolve', forbid_resolve)
        assert memory.read_entry(0, 0, 0) == HistoryEntry(limit - 1, maximal_route)
        np.testing.assert_array_equal(memory.read_many(0, 0, [1, 0, 1])[0], [4, limit - 1, 4])
        assert accepted.read_entry(0, 0, 0) == HistoryEntry(limit - 1, maximal_route)
        parents, routes = accepted.read_many(0, 0, [1, 0, 1])
        np.testing.assert_array_equal(parents, [4, limit - 1, 4])
        np.testing.assert_array_equal(routes, [0x501, maximal_route, 0x501])
        assert parents.dtype == np.uint64 and routes.dtype == np.uint32
        assert parents.flags.owndata and routes.flags.owndata
    assert not rank_file.with_suffix('.wide').exists()

    # Rank 0 has already written valid data when rank 7's record is checked.
    for row in ((0, 1, maximal_route), (limit, 0, maximal_route),
                (0, 0, 8 << 16), (0, 0, 8 << 8), (0, 0, 32), (6, 0, 0)):
        invalid = jnp.array(row, jnp.uint32)[:, None]
        with pytest.raises(ValueError, match='invalid packed disk history record'):
            accepted._stage_checked_device_layer(
                (*records[:-1], invalid), target_counts=(*counts[:-1], 1), depth=1,
                previous_counts=previous, move_count=32)
        with pytest.raises(ValueError, match='invalid packed RAM history record'):
            memory._stage_checked_device_layer(
                (*records[:-1], invalid), target_counts=(*counts[:-1], 1), depth=1,
                previous_counts=previous, move_count=32)
        assert memory.same_published_links(accepted)
        assert list(store.directory.glob('layer-*/rank-*')) == [rank_file]
        assert rank_file.read_bytes() == expected_bytes

    parents, routes = accepted._layers[0][0].resolve()
    np.testing.assert_array_equal(parents, [limit - 1, 4])
    np.testing.assert_array_equal(routes, [maximal_route, 0x501])
    assert rank_file.with_suffix('.wide').stat().st_size == 24

    if parent_bits == 26:
        # A later 27-bit layer must not change the old layer's decoder or bytes.
        extended = accepted._stage_checked_device_layer(
            (jnp.array([[limit + 1], [0], [maximal_route]], jnp.uint32), *records[1:]),
            target_counts=(1, *counts[1:]), depth=1,
            previous_counts=(*previous[:-1], limit + 2), move_count=32)
        assert extended._layers[0][1]._packed_parent_bits == 27
        assert extended._layers[0][1]._path.read_bytes() == bytes.fromhex('01 00 00 fc 3f')
        assert extended.read_entry(0, 1, 0) == HistoryEntry(limit + 1, maximal_route)
        assert extended.read_entry(0, 0, 0) == HistoryEntry(limit - 1, maximal_route)
        assert extended._layers[0][0]._packed_parent_bits == 26
        assert rank_file.read_bytes() == expected_bytes

    for bounds, moves, row in (
        ((*previous[:-1], (1 << 27) + 1), 32, (1 << 27, 0, maximal_route)),
        (previous, 33, (4, 0, 32)),
    ):
        wide = accepted._stage_checked_device_layer(
            (jnp.array(row, jnp.uint32)[:, None], *records[1:]),
            target_counts=(1, *counts[1:]), depth=1,
            previous_counts=bounds, move_count=moves)
        assert wide._layers[0][1]._path.stat().st_size == 12
        assert wide.read_entry(0, 1, 0) == HistoryEntry(row[0], row[2])
    assert not beam_history.packed_disk_history_allowed(9, 32, 1)


@pytest.mark.parametrize('storage', ['wide', 'packed37'])
def test_disk_history_late_enospc_keeps_the_accepted_depth(storage, tmp_path, monkeypatch):
    import errno
    import jax.numpy as jnp
    from tpu_beam_search import beam_history

    records = (jnp.zeros((3, 1), jnp.uint32), jnp.zeros((3, 1), jnp.uint32))
    store = RankHistoryStore(world_size=2, directory=tmp_path)
    accepted = store._stage_checked_device_layer(records, target_counts=(1, 1), depth=0)
    metadata = {'previous_counts': (1, 1), 'move_count': 1} if storage == 'packed37' else {}
    files = set(accepted.directory.glob('layer-*/rank-*'))
    calls = 0
    fsync = beam_history.os.fsync

    def fail_late(fd):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(errno.ENOSPC, 'disk full')
        fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(beam_history.os, 'fsync', fail_late)
        with pytest.raises(OSError, match='disk full'):
            accepted._stage_checked_device_layer(records, target_counts=(1, 1), depth=1, **metadata)
    assert calls == 2
    assert set(accepted.directory.glob('layer-*/rank-*')) == files
    for rank in range(2):
        assert accepted.read_entry(rank, 0, 0) == HistoryEntry(0, 0)
        with pytest.raises(IndexError, match='history layer out of range'):
            accepted.read_entry(rank, 1, 0)
    retry = accepted._stage_checked_device_layer(records, target_counts=(1, 1), depth=1, **metadata)
    assert retry.read_entry(1, 1, 0) == HistoryEntry(0, 0)
