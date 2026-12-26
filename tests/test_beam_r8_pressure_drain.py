"""S4 pressure drains with exact fallback at the ordinal and reservation bounds."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu

from tpu_beam_search import beam_stream3_preflight as pf
from tpu_beam_search.beam_runner import StreamRoundState
from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan
from tpu_beam_search.beam_types import pack_candidates


def test_request2_bounded_siblings_match_general_drain_and_reject_invalid_controls(monkeypatch):
    historic = make_stream3_capacity_plan(
        rank_count=8, shard_count=16, bank_capacity=131072, resident_reserve=8192,
        candidate_capacity=16384, max_live_candidates=512 * 30)
    assert pf._bounded_pressure_plan(historic, 129872)
    assert pf._bounded_pressure_plan(replace(
        historic, max_live_candidates=448 * 30, receive_capacity=7 * 448 * 30), 129872)

    # An unaligned receive cap leaves exactly 32767 rows of headroom.
    # The next smaller cap grants credit even at the ordinal limit.
    plan = make_stream3_capacity_plan(
        rank_count=4, shard_count=3, bank_capacity=65536, resident_reserve=4096,
        candidate_capacity=16384, max_live_candidates=12288, receive_capacity=20481)
    assert plan.free_after_reservation == 32767
    assert pf._bounded_pressure_plan(plan, 60000)
    assert not pf._bounded_pressure_plan(plan, 32768)
    assert not pf._bounded_pressure_plan(replace(plan, receive_capacity=20480), 60000)
    assert not pf._bounded_pressure_plan(replace(plan, rank_count=9), 60000)

    cap = plan.bank_capacity
    # Both dirty siblings have repeated hashes. Equal scores exercise parent64
    # and route order separately. Threshold 3 later removes the two 4s.
    a = pack_candidates([4, 7, 4, 7, 11], [9, 6, 2**32, 6, 1],
                        [4, 3, 1, 3, 12], [1, 7, 4, 2, 5], capacity=cap)
    b = pack_candidates([4, 4, 17], [7, 5, 2], [4, 4, 4], [3, 4, 5], capacity=cap)
    neutral = jnp.zeros((plan.shard_count, 8, cap), jnp.uint32).at[:, 6, :].set(0xffffffff)
    control = jnp.zeros((plan.shard_count, 8, 128), jnp.uint32)
    control = control.at[0, :4, 0].set(jnp.array([2, 1, 3, 2], jnp.uint32))
    hist0 = jnp.zeros((2 * plan.shard_count, cap + 128), jnp.uint32)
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
    exact = state._replace(controls=control.at[0, 0, 0].set(32765))
    assert pf._bounded_drain_fits(exact, mode='dirty')
    assert not pf._bounded_drain_fits(state, mode='clean')
    assert not pf._bounded_drain_fits(
        state._replace(epoch=state.epoch.at[0, 0].set(0xfffffffe)), mode='dirty')

    # The remaining shards are empty, so the serial oracle needs only
    # shard 0. Its bank and histogram pitch and both physical slots are real.
    def shard0(value):
        return value._replace(
            a=value.a[:1], b=value.b[:1], controls=value.controls[:1],
            hist_a=value.hist_a[:2], hist_b=value.hist_b[:2])

    reference = shard0(state)
    monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_DRAIN', raising=False)
    baseline = pf._pressure_drains(True)
    assert baseline == (pf._drain_bounded_pressure,) * 2
    monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_DRAIN', '1')
    assert pf._pressure_drains(False) == (pf._drain_pair_buffers,) * 2
    optimized = pf._pressure_drains(True)
    options = dict(bins=128, clean_ready_threshold=60000, dirty_trigger=1024,
                   canonical_bank_tail=True, compact_histograms=True,
                   interpret=pltpu.InterpretParams(detect_races=True))
    with jax.disable_jit():
        for i, (mode, limit) in enumerate((('dirty', 7), ('clean', 3))):
            cutoff = jnp.array([limit], jnp.uint32)
            assert pf._bounded_drain_fits(state, mode=mode)
            reference, expected_error = pf._drain_pair_buffers(
                reference, cutoff, mode=mode, **options)
            ordinary, prior_error = baseline[i](state, cutoff, mode=mode, **options)
            state, error = optimized[i](state, cutoff, mode=mode, **options)
            np.testing.assert_array_equal(error, prior_error)
            for actual, expected in zip(state, ordinary, strict=True):
                np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(error, expected_error)
            assert not int(error[0, 0])
            for actual, expected in zip(shard0(state), reference, strict=True):
                np.testing.assert_array_equal(actual, expected)
    assert int(state.epoch[0, 0]) == 4
    np.testing.assert_array_equal(state.controls[0, :4, 0], [2, 0, 0, 0])
    np.testing.assert_array_equal(state.a[0, 5:8, :2], [[1, 0], [1, 3], [4, 2]])
    assert not np.any(state.controls[1:])


def test_certified_clean_compacts_overlapping_bands_and_preserves_histogram_versions():
    # The wider branch spans sixteen 1024-record bands plus an unaligned
    # tail. Rejecting one record near the start makes every later full tile
    # straddle two output tiles. Both histogram versions contain stale data.
    cap, count = 32768, 16384 + 139
    tile = jnp.zeros((1, 128), jnp.uint32)
    neutral = np.zeros((1, 8, cap), np.uint32)
    neutral[:, 6] = 0xffffffff
    rows = neutral.copy()
    index = np.arange(count, dtype=np.uint32)
    rows[0, :, :count] = np.stack((index, index + 1, index + 2, index + 3,
        index + 7, index % 2, index % 3, index % 30))
    rows[0, 6, [1, 1025, count - 2]] = 4
    keep = np.flatnonzero(rows[0, 6, :count] <= 2)
    expected = neutral.copy()
    expected[0, :, :keep.size] = rows[0][:, keep]
    histogram = np.full((2, cap + 128), 55, np.uint32)
    expected_hist = histogram.copy()
    # Active version for B flips from one to zero. Only the 128-rounded
    # output prefix and count tile may be replaced.
    expected_hist[1, :keep.size] = np.sort(expected[0, 6, :keep.size])
    expected_hist[1, keep.size:(keep.size + 127) // 128 * 128] = 0xffffffff
    expected_hist[1, cap:] = 0
    expected_hist[1, cap] = keep.size
    controls = jnp.zeros((1, 8, 128), jnp.uint32).at[0, 1, 0].set(count)
    controls = controls.at[0, 6, 0].set(1)
    state = StreamRoundState(jnp.asarray(neutral), jnp.asarray(rows), controls,
        jnp.asarray(histogram), jnp.full_like(histogram, 33), tile.at[0, 1].set(1),
        jnp.zeros((4, 128), jnp.uint32), tile.repeat(2, axis=0), tile.repeat(2, axis=0), tile)
    assert pf._bounded_drain_fits(state, mode='clean')
    updated, error = pf._drain_live_siblings(
        state, jnp.asarray([2], jnp.uint32), mode='clean', bins=128,
        certified_clean=True, interpret=pltpu.InterpretParams(detect_races=True))
    np.testing.assert_array_equal(error, tile)
    np.testing.assert_array_equal(updated.a, neutral)
    np.testing.assert_array_equal(updated.b, expected)
    np.testing.assert_array_equal(updated.hist_a, expected_hist)
    np.testing.assert_array_equal(updated.hist_b, state.hist_b)
    np.testing.assert_array_equal(updated.hist_active, tile)
    np.testing.assert_array_equal(updated.controls[0, :, 0], [0, keep.size, 0, 0, 0, 0, 0, 0])
    assert int(updated.epoch[0, 0]) == 1
