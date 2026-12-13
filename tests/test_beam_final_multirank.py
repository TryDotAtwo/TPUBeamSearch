"""Remote semaphores and DMA interpreted on three logical CPU devices."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tpu_beam_search.beam_final_selection import make_final_selection_call


def test_three_rank_selection_with_empty_rank_ties_and_common_failure():
    devices = jax.devices('cpu')
    if len(devices) < 3:
        pytest.skip('set JAX_NUM_CPU_DEVICES=3 to run the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:3]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    mode = pltpu.InterpretParams(detect_races=True)
    select = make_final_selection_call(mesh, interpret=mode, return_threshold=True)

    def local(*inputs):
        return tuple(x[None] for x in select(*(value[0] for value in inputs)))

    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 6,
                                 out_specs=(part,) * 5, check_vma=False))
    a = np.zeros((3, 1, 8, 128), np.uint32)
    b = np.zeros_like(a)
    controls = np.zeros((3, 1, 8, 128), np.uint32)
    # Each nonempty producer repeats its best hash in B with a lower parent.
    for rank, keys, scores in ((0, [9, 1, 3], [2, 1, 2]), (2, [6, 5, 4], [2, 2, 1])):
        a[rank, 0, 0, :3] = keys
        a[rank, 0, 4, :3] = [19, 11, 13]
        a[rank, 0, 6, :3] = scores
        best = scores.index(1)
        b[rank, 0, :, 0] = a[rank, 0, :, best]
        b[rank, 0, 4, 0] = 0
        controls[rank, 0, :2, 0] = [3, 1]
    beam = np.zeros((3, 2, 128), np.uint32)
    beam[:, 0, 0] = 5
    prior = np.zeros((3, 1, 128), np.uint32)
    inputs = (a, b, controls, np.zeros((3, 1), np.uint32), beam, prior)
    packed, keep, error, counts, cutoff = map(np.asarray, call(*map(jnp.asarray, inputs)))
    np.testing.assert_array_equal(cutoff[:, 0], [2, 2, 2])
    np.testing.assert_array_equal(keep[:, 0, 0], [5, 5, 5])
    assert not error.any()
    np.testing.assert_array_equal(counts[:, :, :3], np.tile([[[1, 0, 1], [2, 0, 2]]], (3, 1, 1)))
    ordered = sorted((int(row[8]), int(row[0]), int(row[4]))
                     for rank in packed for row in rank.T if row[10])
    assert ordered == [(0, 1, 0), (1, 4, 0), (2, 3, 13), (3, 9, 19), (4, 5, 11)]
    assert not packed[1].any()

    # Even an empty producer's failure invalidates every other rank's output.
    controls[1, 0, 4, 0] = 1
    packed, _, error, _, _ = map(np.asarray, call(*map(jnp.asarray, inputs)))
    np.testing.assert_array_equal(error[:, 0, 0], [1, 1, 1])
    assert not packed.any()
