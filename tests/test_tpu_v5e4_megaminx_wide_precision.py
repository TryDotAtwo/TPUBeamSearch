"""Exercise the physical precision probe's rank and candidate order locally."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights
from validation import tpu_v5e4_megaminx_wide_precision as probe


def test_four_rank_precision_probe_preserves_parent_and_move_order(monkeypatch):
    devices = jax.devices('cpu')
    if len(devices) < 4:
        pytest.skip('run with four CPU devices to exercise rank sharding')
    arch = Stream1Architecture(STATE_LEN=2, STATE_STORAGE_LEN=4, NUM_CLASSES=3,
                              HIDDEN1=2, HIDDEN2=2, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    monkeypatch.setattr(probe, 'ARCH', arch)
    monkeypatch.setattr(probe, 'TILES', dict(bm=2, bk_input=2, bn_input=2, bk_hidden=2,
        bn_hidden=2, bk_residual=2, bn_residual=2, bk_output=2, bn_output=2))
    weights = Stream1Weights(
        DenseWeights(jnp.asarray([[1, 0], [2, 0], [3, 0], [0, 4], [0, 5], [0, 6]], jnp.bfloat16),
                     jnp.zeros(2, jnp.bfloat16)),
        DenseWeights(jnp.eye(2, dtype=jnp.bfloat16), jnp.zeros(2, jnp.bfloat16)), (),
        DenseWeights(jnp.asarray([[2, 1], [1, 3]], jnp.bfloat16), jnp.zeros(2, jnp.bfloat16)))
    parents = np.array([[[0, 0, 0, 0], [1, 2, 0, 0]], [[2, 1, 0, 0], [1, 1, 0, 0]],
                        [[2, 2, 0, 0], [0, 1, 0, 0]], [[1, 0, 0, 0], [2, 0, 0, 0]]], np.uint8)
    mesh = Mesh(np.asarray(devices[:4]), ('core',))
    partitioned, replicated = NamedSharding(mesh, PartitionSpec('core')), NamedSharding(mesh, PartitionSpec())
    call = probe.build_call(mesh, weights, interpret=True)
    logits, keys = call(jax.device_put(parents, partitioned),
                        jax.tree.map(lambda x: jax.device_put(x, replicated), weights))
    first, second = parents[:, :, 0].astype(np.int32) + 1, parents[:, :, 1].astype(np.int32) + 4
    expected = np.stack((2 * first + second, first + 3 * second), axis=-1)
    np.testing.assert_array_equal(np.asarray(logits), expected.astype(np.float32))
    np.testing.assert_array_equal(np.asarray(keys), expected.astype(np.uint32) * 1024)
