"""Compare the experimental grouped DMA against the current materializer."""
import numpy as np
import jax.numpy as jnp
import pytest
from jax.experimental.pallas import tpu as pltpu

from tpu_beam_search.beam_final_materialize import pallas_materialize_final
from validation.tpu_v5e4_final_dma_grouped import pallas_grouped_final_dma


@pytest.mark.parametrize('count,corruption', [(0, None), (9, None), (128, None),
                                              (9, 'logical_parent'), (9, 'parent_high'),
                                              (0, 'bad_parent_count')])
def test_grouped_final_dma_matches_existing_wire_and_validation(count, corruption):
    parents = np.arange(5 * 128, dtype=np.uint32).reshape(5, 128).astype(np.uint8)
    generators = np.stack((np.arange(128), np.arange(127, -1, -1))).astype(np.int32)
    requests = np.zeros((4, 128), np.uint32)
    requests[0] = np.arange(128) % 5
    requests[2] = np.arange(128)
    requests[3] = (np.arange(128) % 2) << 16
    parent_count = 5
    if corruption == 'logical_parent':
        parent_count = 1
    if corruption == 'parent_high':
        requests[1, 4] = 1
    if corruption == 'bad_parent_count':
        parent_count = 6
    args = tuple(map(jnp.asarray, (parents, generators, requests,
        np.array([count], np.uint32), np.array([128], np.uint32))))
    options = dict(state_len=120, parent_count=jnp.array([parent_count], jnp.uint32),
                   interpret=pltpu.InterpretParams(detect_races=True))
    expected = pallas_materialize_final(*args, **options)
    actual = pallas_grouped_final_dma(*args, group_size=8, **options)
    for left, right in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(left, right)
    if corruption is None:
        wire = np.asarray(actual[0])
        for index in range(count):
            expected_child = parents[requests[0, index], generators[requests[3, index] >> 16]]
            np.testing.assert_array_equal(wire[index, :120], expected_child[:120])
        assert not wire[count:].any()
    else:
        assert int(actual[1][0, 0]) > 0
        assert not np.asarray(actual[0]).any()
