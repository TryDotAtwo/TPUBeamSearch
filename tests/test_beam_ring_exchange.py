"""Whole-ring S3 routing and collective refusal with multi-tile packets."""
from itertools import islice
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from test_beam_hash import oracle as hash_distribution


def test_ring_exchange_rejects_unsupported_transport_geometry():
    from tpu_beam_search.beam_ring_exchange import make_ring_stream3_collect_call
    with pytest.raises(ValueError, match='capacity'):
        make_ring_stream3_collect_call(SimpleNamespace(size=2), parent_batch=128,
            move_count=1, slot_count=64, padded_slot_capacity=128)
    with pytest.raises(ValueError, match='receive'):
        make_ring_stream3_collect_call(SimpleNamespace(size=8), parent_batch=128,
            move_count=1, slot_count=32, padded_slot_capacity=128)
    with pytest.raises(ValueError, match='options'):
        make_ring_stream3_collect_call(SimpleNamespace(size=2), parent_batch=128,
            move_count=1, slot_count=2, padded_slot_capacity=128,
            experimental_overlap_local_transport=True)
    for options in (
        dict(experimental_split_peer_transport=True),
        dict(experimental_split_peer_transport=True, experimental_tiled_transport=True,
             interpret=True),
    ):
        with pytest.raises(ValueError, match='options'):
            make_ring_stream3_collect_call(SimpleNamespace(size=2), parent_batch=128,
                move_count=1, slot_count=2, padded_slot_capacity=128, **options)
    with pytest.raises(ValueError, match='pre-collect work requires'):
        make_ring_stream3_collect_call(SimpleNamespace(size=2), parent_batch=128,
            move_count=1, slot_count=2, padded_slot_capacity=128,
            pre_collect_fn=lambda *args: args)


@pytest.mark.parametrize(('tiled_transport', 'overlap_local', 'dma_mode'),
                         [(False, False, 'on_wait'), (True, False, 'on_wait'),
                          (True, True, 'on_wait'), (True, True, 'eager')])
def test_two_rank_whole_ring_transports_more_than_one_tile_and_rejects_overflow(
        tiled_transport, overlap_local, dma_mode, capsys):
    from tpu_beam_search.beam_ring_exchange import make_ring_stream3_collect_call

    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    collect = make_ring_stream3_collect_call(mesh, parent_batch=128, move_count=1,
        slot_count=2, padded_slot_capacity=128, recv_slot_capacity=150,
        interpret=pltpu.InterpretParams(detect_races=True, dma_execution_mode=dma_mode),
        experimental_tiled_transport=tiled_transport,
        experimental_overlap_local_transport=overlap_local)

    def local(*args):
        return tuple(x[None] for x in collect(*(arg[0] for arg in args)))

    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 8,
                                 out_specs=(part,) * 4, check_vma=False))
    a = np.full((2, 1, 8, 512), 0xabcddcba, np.uint32)
    b = np.full_like(a, 0x12344321)
    controls = np.zeros((2, 1, 8, 128), np.uint32)
    slots = np.zeros((2, 2, 8, 128), np.uint32)
    slots[:, :, 6] = 0xffffffff
    keys = list(islice((k for k in range(1, 4096)
                if hash_distribution(k, 0, 0x243f6a8885a308d3) % 2 == 1), 176))
    slots[0, 0, 0] = keys[:128]
    slots[0, 1, 0, :48] = keys[128:176]
    slots[0, :, 6] = 4
    slots[0, 0, 4] = np.arange(128, dtype=np.uint32)
    slots[0, 1, 4] = 128 + np.arange(128, dtype=np.uint32)
    slots[0, :, 7] = 17
    # A lower-score repeat in a later slot wins across the entire ring.
    slots[0, 1, 0, 0] = slots[0, 0, 0, 5]
    slots[0, 1, 6, 0] = 2
    # Rank one appends local records while receiving rank zero's multi-tile
    # packet; exercise both work streams on the same destination rank.
    local_keys = list(islice((k for k in range(4096, 8192)
                      if hash_distribution(k, 0, 0x243f6a8885a308d3) % 2 == 1), 12))
    slots[1, 0, 0, :12] = local_keys
    slots[1, 0, 4, :12] = np.arange(12, dtype=np.uint32)
    slots[1, 0, 6, :12] = 4
    slots[1, 0, 7, :12] = 17
    parent_counts = np.zeros((2, 1, 128), np.uint32)
    parent_counts[0, 0, :2] = [128, 23]  # 151 candidates, 150 unique
    parent_counts[1, 0, 0] = 12
    slot_errors = np.zeros_like(parent_counts)
    threshold = np.full((2, 1), 5, np.uint32)
    neutral = np.zeros((2, 8, 256), np.uint32)
    neutral[:, 6] = 0xffffffff

    def run(counts, errors=slot_errors):
        return jax.device_get(call(a, b, controls, slots, counts, errors, threshold, neutral))

    aa, bb, cc, fatal = run(parent_counts)
    assert not fatal.any()
    assert cc[0, 0, 2, 0] == 0 and cc[1, 0, 2, 0] == 162
    expected = np.concatenate((slots[0, 0, :, :128], slots[0, 1, :, :23]), axis=1).T
    expected = sorted(expected, key=lambda row: (int(row[0]), int(row[6])))
    unique = {}
    for row in expected:
        unique.setdefault(int(row[0]), row.copy())
    expected = np.stack(list(unique.values())).T
    expected[7] |= np.uint32(1 << 8)  # source rank 0, destination rank 1
    local = slots[1, 0, :, :12].copy()
    local = local[:, np.argsort(local[0])]
    local[7] = (local[7] & 255) | np.uint32((1 << 16) | (1 << 8))
    np.testing.assert_array_equal(aa[1, 0, :, :12], local)
    np.testing.assert_array_equal(aa[1, 0, :, 12:162], expected)
    np.testing.assert_array_equal(aa[0], a[0])
    np.testing.assert_array_equal(bb, b)

    too_many = parent_counts.copy()
    too_many[0, 0, 1] = 48
    malformed = parent_counts.copy()
    malformed[0, 0, 1] = np.uint32(0xffffffff)
    failed_slot = slot_errors.copy()
    failed_slot[0, 0, 1] = 1
    for counts, errors in ((too_many, slot_errors), (malformed, slot_errors),
                           (parent_counts, failed_slot)):
        aa, bb, cc, fatal = run(counts, errors)
        np.testing.assert_array_equal(aa, a)
        np.testing.assert_array_equal(bb, b)
        np.testing.assert_array_equal(fatal[:, 0, 0], [1, 1])
        np.testing.assert_array_equal(cc[:, 0, 7, 0], [1, 1])
    assert 'RACE DETECTED' not in capsys.readouterr().out


@pytest.mark.parametrize('mode', ['baseline', 'overlap_local', 'split_peer'])
def test_ring_exchange_abstractly_lowers_for_four_v5e_ranks(mode):
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_ring_exchange import make_ring_stream3_collect_call

    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    collect = make_ring_stream3_collect_call(mesh, parent_batch=128, move_count=1,
        slot_count=2, padded_slot_capacity=128, recv_slot_capacity=512,
        experimental_tiled_transport=mode != 'baseline',
        experimental_overlap_local_transport=mode == 'overlap_local',
        experimental_split_peer_transport=mode == 'split_peer')

    def local(*args):
        return tuple(x[None] for x in collect(*(arg[0] for arg in args)))

    shapes = ((1, 8, 1024), (1, 8, 1024), (1, 8, 128), (2, 8, 128),
              (1, 128), (1, 128), (1,), (8, 256))
    with jax.sharding.use_abstract_mesh(mesh):
        args = tuple(jax.ShapeDtypeStruct((4, *shape), jnp.uint32,
                     sharding=NamedSharding(mesh, part)) for shape in shapes)
        call = jax.shard_map(local, mesh=mesh, in_specs=(part,) * 8,
                             out_specs=(part,) * 4, check_vma=False)
        ir = jax.jit(call).trace(*args).lower(lowering_platforms=('tpu',)).as_text()
    assert 'beam_stream3_wire_slots_tiled' in ir and 'beam_ring_prepare' in ir
    if mode == 'overlap_local':
        assert 'beam_overlap_local_append_with_peer_dma' in ir
    if mode == 'split_peer':
        assert ir.count('beam_split_peer_start') >= 3
        assert ir.count('beam_split_peer_done') >= 3


@pytest.mark.parametrize('overlap_local', [False, True])
def test_ring_split_peer_with_work_abstractly_lowers_for_four_v5e_ranks(overlap_local):
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_ring_exchange import make_ring_stream3_collect_call

    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    collect = make_ring_stream3_collect_call(mesh, parent_batch=128, move_count=1,
        slot_count=2, padded_slot_capacity=128, recv_slot_capacity=512,
        experimental_tiled_transport=True, experimental_split_peer_transport=True,
        experimental_overlap_local_transport=overlap_local)

    def local(*args):
        values = [arg[0] for arg in args]
        result = collect(*values[:8], work_fn=lambda x: x + jnp.uint32(1), work_value=values[8])
        return tuple(x[None] for x in result)

    shapes = ((1, 8, 1024), (1, 8, 1024), (1, 8, 128), (2, 8, 128),
              (1, 128), (1, 128), (1,), (8, 256), (1, 128))
    with jax.sharding.use_abstract_mesh(mesh):
        args = tuple(jax.ShapeDtypeStruct((4, *shape), jnp.uint32,
                     sharding=NamedSharding(mesh, part)) for shape in shapes)
        call = jax.shard_map(local, mesh=mesh, in_specs=(part,) * 9,
                             out_specs=(part,) * 5, check_vma=False)
        ir = jax.jit(call).trace(*args).lower(lowering_platforms=('tpu',)).as_text()
    assert 'beam_split_peer_start' in ir and 'beam_split_peer_done' in ir
    assert 'optimization_barrier' in ir
    if overlap_local:
        # Both operations must survive in the same lowered graph. This does
        # not claim actual physical overlap or a correct runtime result.
        assert 'beam_collector' in ir


def test_ring_split_peer_pre_collect_hook_abstractly_lowers_for_four_v5e_ranks():
    """The optional resident service hook executes inside the live peer window."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_ring_exchange import make_ring_stream3_collect_call

    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    hook_calls = []

    def pre_collect(a, b, controls, value):
        hook_calls.append(True)
        return a + jnp.uint32(1), b, controls, value + jnp.uint32(1)

    collect = make_ring_stream3_collect_call(mesh, parent_batch=128, move_count=1,
        slot_count=2, padded_slot_capacity=128, recv_slot_capacity=512,
        experimental_tiled_transport=True, experimental_split_peer_transport=True,
        experimental_overlap_local_transport=True, pre_collect_fn=pre_collect)

    def local(*args):
        result = collect(*[arg[0] for arg in args[:8]], pre_collect_value=args[8])
        return tuple(x[None] for x in result)

    shapes = ((1, 8, 1024), (1, 8, 1024), (1, 8, 128), (2, 8, 128),
              (1, 128), (1, 128), (1,), (8, 256), (1, 128))
    with jax.sharding.use_abstract_mesh(mesh):
        args = tuple(jax.ShapeDtypeStruct((4, *shape), jnp.uint32,
                     sharding=NamedSharding(mesh, part)) for shape in shapes)
        call = jax.shard_map(local, mesh=mesh, in_specs=(part,) * 9,
                             out_specs=(part,) * 5, check_vma=False)
        ir = jax.jit(call).trace(*args).lower(lowering_platforms=('tpu',)).as_text()
    assert hook_calls
    assert 'beam_split_peer_start' in ir and 'beam_split_peer_done' in ir
    assert 'beam_collector' in ir and ir.count('stablehlo.add') >= 2
