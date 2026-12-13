"""Cross-rank failure must discard provisional resident collector writes."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from beam_pressure_fixture import empty_round_inputs, map_stream_round


def test_one_rank_error_discards_other_rank_resident_append(monkeypatch):
    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))

    def injected_collector(mesh, *, interpret, recv_slot_capacity, experimental_resident_collector):
        from tpu_beam_search.beam_collector import pallas_collect
        assert experimental_resident_collector

        def collect(a, b, controls, words, payload, count, threshold, neutral):
            del payload, threshold, neutral
            padded_count = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(count[0])
            a, b, controls, error = pallas_collect(
                a, b, words, controls, padded_count, interpret=interpret,
                experimental_resident=True)
            rank_failed = (jax.lax.axis_index('core') == 1).astype(jnp.uint32)
            return a, b, controls, error.at[0, 0].max(rank_failed)
        return collect

    monkeypatch.setattr('tpu_beam_search.beam_runner.make_stream3_collect_call', injected_collector)
    call = map_stream_round(mesh, pltpu.InterpretParams(detect_races=True), batch=1, receive=2,
                            experimental_resident_collector=True)
    args = empty_round_inputs(2, beam_size=4, prior=256, initialized=1)
    state, words, _, counts, *_ = args
    words[:, 0, 0] = [11, 22]
    words[:, 6, 0] = 1
    counts[:, 0] = 1
    before_a, before_b = state.a.copy(), state.b.copy()
    result, error, jobs = jax.device_get(call(*args))
    np.testing.assert_array_equal(error[:, 0, 0], [1, 1])
    np.testing.assert_array_equal(result.a, before_a)
    np.testing.assert_array_equal(result.b, before_b)
    np.testing.assert_array_equal(result.controls[:, 0, 7, 0], [1, 1])
    assert not jobs.any()
