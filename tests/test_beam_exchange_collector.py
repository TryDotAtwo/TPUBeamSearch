import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from types import SimpleNamespace
from tpu_beam_search import beam_remote_exchange as module


def test_exchange_collector_connects_snapshot_abi_to_resident_shapes():
    assert hasattr(module,'make_exchange_collect_call')
    fn = module.make_exchange_collect_call(SimpleNamespace(size=8),capacity=128)
    shapes = ((3,8,512),(3,8,512),(3,8,128),(7,8,128),(7,128),(8,128))
    traced = jax.make_jaxpr(fn,axis_env=[('core',8)])(
        *(jax.ShapeDtypeStruct(s,jnp.uint32) for s in shapes))
    assert tuple(x.shape for x in traced.out_avals) == (
        (3,8,512),(3,8,512),(3,8,128),(1,128))


@pytest.mark.parametrize('peers,limit,failed', [
    ([0, 0], 0, False), ([70, 80], 150, False), ([80, 80], 150, True),
    ([0xffffffff, 1], 0xffffffff, True), ([129, 0], 0xffffffff, True)])
def test_aggregate_receive_preflight_checks_each_peer_and_sum_without_wrap(peers, limit, failed):
    counts = np.zeros((2, 128), np.uint32)
    counts[:, 0] = peers
    error = module._pallas_receive_error(jnp.asarray(counts), jnp.zeros((1,), jnp.uint32),
        capacity=128, recv_slot_capacity=limit, interpret=True)
    expected = np.zeros((1, 128), np.uint32)
    expected[0, 0] = failed
    np.testing.assert_array_equal(error, expected)


def test_three_rank_exchange_rejects_two_valid_senders_over_receivers_total_slot():
    devices = jax.devices('cpu')
    if len(devices) < 3:
        pytest.skip('set JAX_NUM_CPU_DEVICES=3 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:3]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    exchange = module.make_exchange_collect_call(mesh, recv_slot_capacity=1,
        interpret=pltpu.InterpretParams(detect_races=True))

    def local(*inputs):
        return tuple(x[None] for x in exchange(*(x[0] for x in inputs)))

    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 6,
                                 out_specs=(part,) * 4, check_vma=False))
    a = np.full((3, 1, 8, 128), 17, np.uint32)
    b = np.full_like(a, 40)
    ctrl = np.zeros_like(a)
    wire = np.zeros((3, 2, 8, 128), np.uint32)
    wire[0, 1, :, 0] = [7, 0, 0, 0, 5, 1, 2, 2 << 8]
    wire[1, 0, :, 0] = [8, 0, 0, 0, 6, 1, 3, (1 << 16) | (2 << 8)]
    counts = np.zeros((3, 2, 128), np.uint32)
    counts[0, 1, 0] = 1
    neutral = np.zeros((3, 8, 128), np.uint32)
    neutral[:, 6, :] = 0xffffffff

    # A single sender fills the last receiver's slot exactly.
    aa, bb, updated, error = jax.device_get(call(a, b, ctrl, wire, counts, neutral))
    accepted = a.copy()
    accepted[2, 0, :, 0] = wire[0, 1, :, 0]
    expected_control = ctrl.copy()
    expected_control[2, 0, 2, 0] = 1
    np.testing.assert_array_equal(aa, accepted)
    np.testing.assert_array_equal(bb, b)
    np.testing.assert_array_equal(updated, expected_control)
    assert not error.any()

    # Two individually legal packets exceed the aggregate. A forged count
    # also fails even though adding UINT_MAX and one would wrap to zero.
    for second_count in (1, 0xffffffff):
        counts[1, 0, 0] = second_count
        aa, bb, updated, error = jax.device_get(call(a, b, ctrl, wire, counts, neutral))
        rejected = ctrl.copy()
        rejected[:, 0, 7, 0] = 1
        np.testing.assert_array_equal(aa, a)
        np.testing.assert_array_equal(bb, b)
        np.testing.assert_array_equal(updated, rejected)
        np.testing.assert_array_equal(error[:, 0, 0], [1, 1, 1])
