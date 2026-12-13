import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from types import SimpleNamespace
from tpu_beam_search import beam_remote_exchange as module


def test_stream3_exchange_collector_preserves_all_resident_outputs():
    assert hasattr(module,'make_stream3_collect_call')
    fn = module.make_stream3_collect_call(SimpleNamespace(size=8))
    shapes = ((3,8,512),(3,8,512),(3,8,128),(8,128),(1,128),(1,),(1,),(8,128))
    traced = jax.make_jaxpr(fn,axis_env=[('core',8)])(
        *(jax.ShapeDtypeStruct(s,jnp.uint32) for s in shapes))
    assert tuple(x.shape for x in traced.out_avals) == (
        (3,8,512),(3,8,512),(3,8,128),(1,128))


@pytest.mark.parametrize('limit', [-1, True, 2**32])
def test_stream3_receive_limit_requires_a_uint32_capacity(limit):
    with pytest.raises(ValueError, match='recv_slot_capacity'):
        module.make_stream3_collect_call(SimpleNamespace(size=2), recv_slot_capacity=limit)


def test_stream3_multirank_requires_explicit_tpu_interpreter():
    with pytest.raises(ValueError, match='InterpretParams'):
        module.make_stream3_collect_call(SimpleNamespace(size=2), interpret=True)


@pytest.mark.parametrize('resident', [False, True])
def test_two_rank_stream3_admits_empty_sender_and_rejects_whole_invalid_round(resident):
    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    stream3 = module.make_stream3_collect_call(mesh, recv_slot_capacity=2,
        experimental_resident_collector=resident,
        interpret=pltpu.InterpretParams(detect_races=True))

    def local(*inputs):
        return tuple(x[None] for x in stream3(*(part[0] for part in inputs)))

    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 8,
                                 out_specs=(part,) * 4, check_vma=False))
    a = np.full((2, 1, 8, 128), 0xabadcafe, np.uint32)
    b = np.full_like(a, 0xfeedface)
    ctrl = np.zeros((2, 1, 8, 128), np.uint32)
    words = np.zeros((2, 8, 128), np.uint32)
    words[:, 6, :] = 0xffffffff
    # Original Hash128 owner modulo two: hash 1 -> 0; hashes 3, 4 and 6 -> 1.
    words[0, 0, :4] = [1, 3, 4, 6]
    words[0, 4:8, :4] = [[20, 21, 22, 23], [10, 11, 12, 13],
                           [5, 4, 3, 2], [7, 8, 9, 10]]
    payload = np.broadcast_to(np.arange(128, dtype=np.uint32), (2, 1, 128))
    threshold = np.full((2, 1), 5, np.uint32)
    neutral = np.zeros_like(words)
    neutral[:, 6, :] = 0xffffffff

    def run(sender_count, controls=ctrl, cutoff=threshold):
        counts = np.array([[sender_count], [0]], np.uint32)
        return jax.device_get(call(a, b, controls, words, payload, counts, cutoff, neutral))

    # Rank 1 sends nothing. Its two incoming records exactly fill the recv slot.
    aa, bb, updated, fatal = run(3)
    expected_a = a.copy()
    expected_a[0, 0, :, 0] = words[0, :, 0]
    expected_a[1, 0, :, :2] = words[0, :, 1:3]
    expected_a[1, 0, 7, :2] |= 1 << 8
    expected_control = ctrl.copy()
    expected_control[:, 0, 2, 0] = [1, 2]
    np.testing.assert_array_equal(aa, expected_a)
    np.testing.assert_array_equal(bb, b)
    np.testing.assert_array_equal(updated, expected_control)
    assert not fatal.any()

    # Three incoming records exceed the slot. A malformed source count cannot
    # silently collapse to the available 128 candidates, even when filtering.
    for sender_count in (4, 129, 0xffffffff):
        aa, bb, updated, fatal = run(sender_count, cutoff=threshold if sender_count == 4
                                     else np.zeros_like(threshold))
        np.testing.assert_array_equal(aa, a)
        np.testing.assert_array_equal(bb, b)
        rejected = ctrl.copy()
        rejected[:, 0, 7, 0] = 1
        np.testing.assert_array_equal(updated, rejected)
        np.testing.assert_array_equal(fatal[:, 0, 0], [1, 1])

    # A prior local collector failure still enters and completes all peer DMAs.
    prior = ctrl.copy()
    prior[1, 0, 7, 0] = 1
    aa, bb, updated, fatal = run(3, prior)
    np.testing.assert_array_equal(aa[0], expected_a[0])
    np.testing.assert_array_equal(aa[1], a[1])
    np.testing.assert_array_equal(bb, b)
    np.testing.assert_array_equal(fatal[:, 0, 0], [0, 1])


@pytest.mark.parametrize('resident', [False, True])
def test_stream3_full_path_lowers_for_eight_v5e_ranks(resident):
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    mesh = AbstractMesh((8,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    stream3 = module.make_stream3_collect_call(mesh, recv_slot_capacity=256,
        experimental_resident_collector=resident)

    def local(*inputs):
        return tuple(x[None] for x in stream3(*(x[0] for x in inputs)))

    shapes = ((3, 8, 512), (3, 8, 512), (3, 8, 128), (8, 128),
              (1, 128), (1,), (1,), (8, 128))
    with jax.sharding.use_abstract_mesh(mesh):
        call = jax.shard_map(local, mesh=mesh, in_specs=(part,) * 8,
                             out_specs=(part,) * 4, check_vma=False)
        args = tuple(jax.ShapeDtypeStruct((8, *shape), jnp.uint32,
                     sharding=NamedSharding(mesh, part)) for shape in shapes)
        ir = jax.jit(call).trace(*args).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir
