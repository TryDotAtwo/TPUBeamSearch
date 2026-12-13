from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np


def _empty_stream_state(*, bank_capacity):
    from tpu_beam_search.beam_runner import StreamRoundState

    a = jnp.zeros((1, 8, bank_capacity), dtype=jnp.uint32)
    b = jnp.zeros_like(a)
    a = a.at[:, 6, :].set(jnp.uint32(0xFFFFFFFF))
    b = b.at[:, 6, :].set(jnp.uint32(0xFFFFFFFF))
    controls = np.zeros((1, 8, 128), dtype=np.uint32)
    controls[0, 0, 0] = 1
    controls[0, 1, 0] = 1
    hist = jnp.zeros((2, 128), dtype=jnp.uint32)
    return StreamRoundState(
        a, b, jnp.asarray(controls), hist, hist,
        jnp.zeros((1, 128), dtype=jnp.uint32),
        jnp.zeros((4, 128), dtype=jnp.uint32),
        jnp.zeros((2, 128), dtype=jnp.uint32),
        jnp.zeros((2, 128), dtype=jnp.uint32),
        jnp.zeros((1, 128), dtype=jnp.uint32),
    )


def test_common_stop_drains_empty_epoch_without_reserving_full_live_bound():
    from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call

    # Both banks each hold one resident record, so the full local round bound
    # does not fit. This forces the request-2 branch if terminal_stop is lost.
    state = _empty_stream_state(bank_capacity=256)
    preflight = make_stream3_preflight_call(
        SimpleNamespace(size=1),
        bins=8,
        candidate_capacity=256,
        receive_capacity=0,
        max_live_candidates=256,
        bank_capacity=256,
        resident_reserve=0,
        clean_ready_threshold=240,
        dirty_trigger=64,
        interpret=True,
    )
    beam = jnp.zeros((2, 128), dtype=jnp.uint32).at[0, 0].set(100)
    terminal_stop = jnp.ones((1, 128), dtype=jnp.uint32)

    updated, admitted, error = preflight(state, beam, terminal_stop)

    assert int(admitted) == 0
    assert int(error[0, 0]) == 0
    np.testing.assert_array_equal(updated.controls[0, :2, 0], [1, 1])
    assert int(updated.controls[0, 7, 0]) == 0


def test_rank_with_no_local_candidates_can_accept_nonempty_peer_group():
    from tpu_beam_search.beam_collector import pallas_collect_segments

    capacity = 256
    a = np.zeros((1, 8, capacity), dtype=np.uint32)
    b = np.zeros_like(a)
    a[:, 6, :] = b[:, 6, :] = np.uint32(0xFFFFFFFF)
    controls = np.zeros((1, 8, 128), dtype=np.uint32)
    segment = np.zeros((1, 8, 128), dtype=np.uint32)
    segment[0, 0, :3] = [11, 12, 13]
    segment[0, 6, :3] = [2, 3, 4]
    counts = np.zeros((1, 128), dtype=np.uint32)
    counts[0, 0] = 3

    got_a, got_b, got_controls, error = pallas_collect_segments(
        jnp.asarray(a), jnp.asarray(b), jnp.asarray(segment),
        jnp.asarray(counts), jnp.asarray(controls),
        max_total_count=3, interpret=True,
    )

    assert int(error[0, 0]) == 0
    assert int(got_controls[0, 2, 0] + got_controls[0, 3, 0]) == 3
    live = int(got_controls[0, 0, 0] + got_controls[0, 2, 0])
    if live:
        np.testing.assert_array_equal(got_a[0, :, :3].T[:, 0], [11, 12, 13])
    else:
        np.testing.assert_array_equal(got_b[0, :, :3].T[:, 0], [11, 12, 13])


def test_round_terminal_stop_admits_zero_without_false_request2_overflow():
    from tpu_beam_search.beam_runner import make_stream_round_call

    state = _empty_stream_state(bank_capacity=256)
    # There is eligible S4 work, but the earlier ring has already stopped.
    # Claiming this job would trip the S4 completed-job counter guard.
    state = state._replace(
        a=state.a.at[0, 0, 1].set(17).at[0, 6, 1].set(3),
        controls=state.controls.at[0, 2, 0].set(1),
        epoch=state.epoch.at[0, 0].set(0xffffffff),
    )
    round_call = make_stream_round_call(
        SimpleNamespace(size=1),
        bins=8,
        period=1,
        clean_ready_threshold=240,
        dirty_trigger=1,
        candidate_capacity=256,
        receive_capacity=0,
        max_live_candidates=256,
        bank_capacity=256,
        interpret=True,
    )
    words = jnp.zeros((8, 256), dtype=jnp.uint32).at[6].set(0xFFFFFFFF)
    payload = jnp.zeros((1, 256), dtype=jnp.uint32)
    count = jnp.asarray([1], dtype=jnp.uint32)
    beam = jnp.zeros((2, 128), dtype=jnp.uint32).at[0, 0].set(100)
    force = jnp.zeros((1,), dtype=jnp.uint32)
    neutral = jnp.zeros((8, 256), dtype=jnp.uint32).at[6].set(0xFFFFFFFF)
    terminal_stop = jnp.ones((1, 128), dtype=jnp.uint32)

    updated, error, jobs = round_call(
        state, words, payload, count, beam, force, neutral,
        terminal_stop=terminal_stop,
    )

    assert int(error[0, 0]) == 0
    for actual, expected in zip(updated, state, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert not np.asarray(jobs).any()
