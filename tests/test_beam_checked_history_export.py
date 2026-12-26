import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from tpu_beam_search.beam_checked_history_export import make_sharded_checked_history_export
from tpu_beam_search.beam_history import (
    compact_final_history_allowed,
    pack_final_history_word,
    unpack_final_history_word,
)


@pytest.fixture(scope='module')
def history_fixture():
    devices = jax.devices('cpu')[:4]
    mesh = Mesh(np.asarray(devices), ('core',))
    ranks = mesh.size
    history = np.full((ranks, 2, 5, 128), 0xDEADBEEF, dtype=np.uint32)
    history[:, :, 4, :] = 0
    counts = np.zeros((ranks,), dtype=np.uint32)
    counts[0], counts[-1] = 1, 256
    bounds = np.array([[0x80000000 + rank, 0x80000000 + rank]
                       for rank in range(ranks)], dtype=np.uint32)
    expected = np.full((ranks, 3, 256), 0xDEADBEEF, dtype=np.uint32)
    for rank, count in enumerate(counts):
        for value in range(count):
            source = (rank + value + 1) % ranks
            route = (source << 16) | (0xAB << 8) | (value % 30)
            lo, hi = map(int, bounds[source])
            parent = (lo - 1, hi) if value % 2 == 0 else (0xFFFFFFFF - value, hi - 1)
            words = (*parent, route)
            history[rank, value // 128, :, value % 128] = (*words, value, 1)
            expected[rank, :, value] = words
    return mesh, make_sharded_checked_history_export(mesh, move_count=30), history, counts, bounds, expected


def test_checked_history_projects_raw_parent_and_route_words_in_target_order(history_fixture):
    mesh, export, history, counts, bounds, expected = history_fixture
    compact, invalid = export(history, counts, bounds)
    assert compact.sharding.is_equivalent_to(NamedSharding(mesh, P('core')), 3)
    assert compact.dtype == np.uint32
    assert np.asarray(compact).tobytes() == expected.tobytes()
    assert invalid.shape == () and invalid.dtype == np.bool_
    assert invalid.is_fully_replicated and not bool(invalid)


@pytest.mark.parametrize('fault', ('parent', 'target', 'missing', 'bad_valid', 'source',
                                  'move', 'live_tail', 'over_capacity', 'over_capacity_empty'))
def test_last_rank_history_fault_sets_the_replicated_flag(history_fixture, fault):
    mesh, export, history, counts, bounds, _ = history_fixture
    history, counts = history.copy(), counts.copy()
    late = history[-1, 1, :, 1]
    if fault == 'parent':
        late[:2] = bounds[int(late[2]) >> 16]
    elif fault == 'target':
        late[3] = 0
    elif fault == 'missing':
        late[4] = 0
    elif fault == 'bad_valid':
        late[4] = 2
    elif fault == 'source':
        late[2] = mesh.size << 16
    elif fault == 'move':
        late[2] = (int(late[2]) & ~255) | 30
    elif fault == 'live_tail':
        counts[-1] = 255
    elif fault == 'over_capacity':
        counts[-1] = 257
    elif fault == 'over_capacity_empty':
        counts[-1] = np.iinfo(np.uint32).max
        history[-1, :, 4, :] = 0

    _, invalid = export(history, counts, bounds)
    assert invalid.is_fully_replicated
    assert len(invalid.addressable_shards) == mesh.size
    assert all(bool(shard.data) for shard in invalid.addressable_shards)


def test_compact_history_static_limits_are_inclusive_for_capacity():
    assert compact_final_history_allowed(4, 30, 1048576)
    assert compact_final_history_allowed(4, 32, 1 << 22)
    assert not compact_final_history_allowed(5, 32, 1 << 22)
    assert not compact_final_history_allowed(4, 33, 1 << 22)
    assert not compact_final_history_allowed(4, 32, (1 << 22) + 1)
    assert not compact_final_history_allowed(4, 32, (1 << 31) - 1)
    route = (3 << 16) | (3 << 8) | 31
    word = pack_final_history_word(np.uint32((1 << 22) - 1), np.uint32(route))
    assert word == 0xffffffff
    assert unpack_final_history_word(int(word)) == ((1 << 22) - 1, route)


def test_compact_checked_export_preserves_words_and_rejects_late_rank_errors():
    devices = jax.devices('cpu')[:3]
    if len(devices) < 3:
        pytest.skip('requires three CPU devices for cross-rank validation')
    mesh = Mesh(np.asarray(devices), ('core',))
    export = make_sharded_checked_history_export(mesh, move_count=30)
    history = np.zeros((3, 2, 1, 128), np.uint32)
    counts = np.array([1, 0, 130], np.uint32)
    bounds = np.array([[1, 0], [1 << 22, 0], [0, 0]], np.uint32)
    history[0, 0, 0, 0] = 0x80000000  # live zero parent, source, owner, and move
    history[2, :, 0, :] = 0x80000000
    history[2, 1, 0, 2:] = 0
    history[2, 1, 0, 1] = 0xB77FFFFF  # source 1, owner 2, move 29, parent 2^22-1
    packed, invalid = export(history, counts, bounds)
    assert packed.shape == (3, 1, 256)
    np.testing.assert_array_equal(packed, history.reshape(3, 1, 256))
    assert invalid.is_fully_replicated and not bool(invalid)

    for word in (0x377FFFFF, 0xD77FFFFF, 0xBF7FFFFF, 0xB7BFFFFF):
        changed = history.copy()
        changed[2, 1, 0, 1] = word  # missing live, empty source, owner or move out of range
        _, invalid = export(changed, counts, bounds)
        assert all(bool(shard.data) for shard in invalid.addressable_shards), hex(word)
    changed = history.copy()
    changed[2, 1, 0, 2] = 1  # padding must be zero even if its validity bit is unset
    _, invalid = export(changed, counts, bounds)
    assert bool(invalid)
    _, invalid = export(history, counts, bounds - np.array([[0, 0], [1, 0], [0, 0]], np.uint32))
    assert bool(invalid)  # parent == previous live count


def test_eight_rank_compact_history_preserves_owner_source_and_max_parent():
    import jax.numpy as jnp
    from jax import lax

    from tpu_beam_search.beam_final_history_consumer import make_final_history_consumer
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore, reconstruct_history

    devices = jax.devices('cpu')[:8]
    if len(devices) < 8:
        pytest.skip('requires eight CPU devices for cross-rank history')
    mesh = Mesh(np.asarray(devices), ('core',))
    parent_limit = 1 << 20
    assert compact_final_history_allowed(8, 30, parent_limit)
    assert not compact_final_history_allowed(8, 30, parent_limit + 1)
    assert not compact_final_history_allowed(9, 30, parent_limit)
    consume = make_final_history_consumer(mesh, move_count=30, interpret=True)
    export = make_sharded_checked_history_export(mesh, move_count=30)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P('core'), P()), out_specs=(P('core'), P('core')),
                   check_vma=False)
    def write_history(records, target_counts):
        local_count = target_counts[lax.axis_index('core')]
        marks = jnp.zeros((1, 128), jnp.uint32)
        coverage = jnp.zeros((2, 128), jnp.uint32)
        history, _, _, common = consume(
            jnp.zeros((1, 1, 128), jnp.uint32), marks, coverage, records[0],
            coverage.at[0, 0].set(local_count), local_count[None], marks)
        return history[None], common[None]

    records = np.zeros((8, 5, 128), np.uint32)
    route = (7 << 16) | (6 << 8) | 29
    records[7, :, 0] = [parent_limit - 1, 0, route, 0, 1]
    target_counts = np.array([0] * 7 + [1], np.uint32)
    previous_bounds = np.zeros((8, 2), np.uint32)
    previous_bounds[7, 0] = parent_limit
    history, common = write_history(records, target_counts)
    assert not np.asarray(common).any()
    packed, invalid = export(history, target_counts, previous_bounds)
    assert not bool(invalid)
    expected = np.zeros((8, 1, 128), np.uint32)
    expected[7, 0, 0] = 0xFDDFFFFF
    np.testing.assert_array_equal(packed, expected)

    store = RankHistoryStore(world_size=8)._stage_checked_device_layer(
        tuple(s.data[0] for s in packed.addressable_shards),
        target_counts=tuple(map(int, target_counts)), depth=0)
    assert store.read_entry(7, 0, 0) == HistoryEntry(parent_limit - 1, route)
    path = reconstruct_history(HistoryEntry(0, (7 << 16) | 13), depth=2, world_size=8,
                               move_count=30, read_entry=store.read_entry)
    assert path.moves == (29, 13) and path.parent_indices == (parent_limit - 1, 0)
    parents, routes = store._layers[7][0].resolve()
    assert list(parents) == [parent_limit - 1] and list(routes) == [route]

    previous_bounds[7, 0] = parent_limit - 1
    assert bool(export(history, target_counts, previous_bounds)[1])
    records[7, 0, 0] = parent_limit
    rejected, common = write_history(records, target_counts)
    assert np.asarray(common)[:, 0, 0].tolist() == [1] * 8
    assert not np.asarray(rejected).any()


def test_compact_history_matches_wire_layout_at_all_move_and_rank_boundaries():
    # The wire contract includes zero-valued fields and a full-width parent.
    for ranks, bits, rank_bits in ((4, 22, 2), (8, 20, 3)):
        source, owner, move, parent = np.indices((ranks, ranks, 32, 3), dtype=np.uint32)
        parent = np.asarray([0, 1, (1 << bits) - 1], dtype=np.uint32)[parent]
        route = (source << 16) | (owner << 8) | move
        expected = (np.uint32(0x80000000) | source << (31 - rank_bits)
                    | owner << (bits + 5) | move << bits | parent)
        words = jax.jit(pack_final_history_word, static_argnames=("world_size",))(
            parent, route, world_size=ranks)
        np.testing.assert_array_equal(words, expected)
        p, r = unpack_final_history_word(np.asarray(words), world_size=ranks)
        np.testing.assert_array_equal(p, parent)
        np.testing.assert_array_equal(r, route)
