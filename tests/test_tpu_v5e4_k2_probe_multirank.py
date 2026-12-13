"""K2 scan semantics on four simulated CPU ranks, not physical TPUs."""
import jax
import numpy as np
import pytest

from validation.tpu_v5e4_k2_probe import fixture, run_mode


@pytest.mark.parametrize('mode', ['k2_loop_tiled_r3', 'k1_k2_loop_tiled_r3'])
def test_four_cpu_ranks_keep_independent_k2_results(mode):
    devices = jax.devices('cpu')
    if len(devices) < 4:
        pytest.skip('set JAX_NUM_CPU_DEVICES=4 before importing JAX')
    inputs, expected = fixture(mode)
    ranked = [np.broadcast_to(x, (4, *x.shape)).copy() for x in inputs]
    want = [np.broadcast_to(x, (4, *x.shape)).copy() for x in expected]
    for rank in range(4):
        order = np.roll(np.arange(16), rank * 3)
        ranked[0][rank] = inputs[0][order]
        for target, baseline in zip(want, expected, strict=True):
            target[rank, :, :32] = baseline[:, :32].reshape(baseline.shape[0], 16, 2)[:, order, :].reshape(
                baseline.shape[0], 32)
    mesh = jax.sharding.Mesh(np.asarray(devices[:4]), ('core',))
    part = jax.sharding.PartitionSpec('core')

    def local(*xs):
        return tuple(y[None] for y in run_mode(mode, tuple(x[0] for x in xs), interpret=True))

    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * len(inputs),
                                 out_specs=(part,) * len(expected), check_vma=False))
    actual = jax.device_get(call(*ranked))
    for got, expected_output in zip(actual, want, strict=True):
        np.testing.assert_array_equal(got, expected_output)
