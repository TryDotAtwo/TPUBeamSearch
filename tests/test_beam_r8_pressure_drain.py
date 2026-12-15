"""S4 pressure drains on the single-host P512 Cube555 profile."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu

from tpu_beam_search import beam_stream3_preflight as pf
from tpu_beam_search.beam_runner import StreamRoundState
from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan
from tpu_beam_search.beam_types import pack_candidates


def test_request2_bounded_siblings_match_general_drain_and_reject_invalid_controls():
    plan = make_stream3_capacity_plan(
        rank_count=8, shard_count=16, bank_capacity=131072, resident_reserve=8192,
        candidate_capacity=16384, max_live_candidates=512 * 30)
    assert pf._is_r8_pressure_plan(plan)
    assert not pf._is_r8_pressure_plan(replace(
        plan, max_live_candidates=448 * 30, receive_capacity=7 * 448 * 30))

    cap = plan.bank_capacity
    # Both dirty siblings have repeated hashes. Equal scores exercise parent64
    # and route order separately. Threshold 3 later removes the two 4s.
    a = pack_candidates([4, 7, 4, 7, 11], [9, 6, 2**32, 6, 1],
                        [4, 3, 1, 3, 12], [1, 7, 4, 2, 5], capacity=cap)
    b = pack_candidates([4, 4, 17], [7, 5, 2], [4, 4, 4], [3, 4, 5], capacity=cap)
    neutral = jnp.zeros((16, 8, cap), jnp.uint32).at[:, 6, :].set(0xffffffff)
    control = jnp.zeros((16, 8, 128), jnp.uint32)
    control = control.at[0, :4, 0].set(jnp.array([2, 1, 3, 2], jnp.uint32))
    hist0 = jnp.zeros((32, cap + 128), jnp.uint32)
    hist1 = hist0.at[1, 0].set(4).at[1, cap].set(1)
    hist0 = hist0.at[0, :2].set(jnp.array([3, 4], jnp.uint32)).at[0, cap].set(2)
    tile = jnp.zeros((1, 128), jnp.uint32)
    threshold = jnp.zeros((2, 128), jnp.uint32)
    state = StreamRoundState(
        neutral.at[0].set(a), neutral.at[0].set(b), control, hist0, hist1,
        tile.at[0, 1].set(1), jnp.zeros((4, 128), jnp.uint32),
        threshold, threshold, tile)
    for row, value in ((0, 32766), (1, 0xffffffff), (4, 1), (6, 2), (7, 1)):
        bad = state._replace(controls=control.at[0, row, 0].set(value))
        assert not pf._bounded_drain_fits(bad, mode='dirty')
    assert not pf._bounded_drain_fits(state, mode='clean')
    assert not pf._bounded_drain_fits(
        state._replace(epoch=state.epoch.at[0, 0].set(0xfffffffe)), mode='dirty')

    # The other fifteen shards are empty, so the serial oracle needs only
    # shard 0. Its bank and histogram pitch and both physical slots are real.
    def shard0(value):
        return value._replace(
            a=value.a[:1], b=value.b[:1], controls=value.controls[:1],
            hist_a=value.hist_a[:2], hist_b=value.hist_b[:2])

    reference = shard0(state)
    options = dict(bins=128, clean_ready_threshold=129872, dirty_trigger=8192,
                   canonical_bank_tail=True, compact_histograms=True,
                   interpret=pltpu.InterpretParams(detect_races=True))
    with jax.disable_jit():
        for mode, limit in (('dirty', 7), ('clean', 3)):
            cutoff = jnp.array([limit], jnp.uint32)
            assert pf._bounded_drain_fits(state, mode=mode)
            reference, expected_error = pf._drain_pair_buffers(
                reference, cutoff, mode=mode, **options)
            state, error = pf._drain_r8_pressure(state, cutoff, mode=mode, **options)
            np.testing.assert_array_equal(error, expected_error)
            assert not int(error[0, 0])
            for actual, expected in zip(shard0(state), reference, strict=True):
                np.testing.assert_array_equal(actual, expected)
    assert int(state.epoch[0, 0]) == 4
    np.testing.assert_array_equal(state.controls[0, :4, 0], [2, 0, 0, 0])
    np.testing.assert_array_equal(state.a[0, 5:8, :2], [[1, 0], [1, 3], [4, 2]])
    assert not np.any(state.controls[1:])
