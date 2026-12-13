from functools import partial
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_final_resident import pallas_final_resident_view
from tpu_beam_search.beam_types import pack_candidates, unpack_candidates


_view = jax.jit(partial(pallas_final_resident_view, interpret=True))


def resident():
    a = np.zeros((2, 8, 128), np.uint32)
    b = np.zeros_like(a)
    a[:, 6], b[:, 6] = 0xffffffff, 0xffffffff
    a[:, 0, 0], b[:, 0, 0] = [7, 9], [7, 11]
    a[:, 4, 0], b[:, 4, 0] = [10, 30], [20, 40]
    a[:, 6, 0], b[:, 6, 0] = 5, 5
    ctl = np.zeros((2, 8, 128), np.uint32)
    ctl[:, :2, 0] = 1
    return tuple(map(jnp.asarray, (a, b, ctl, np.zeros((1, 128), np.uint32))))


def test_cross_bank_duplicate_and_hash_order_determine_physical_prefixes():
    meta, clean, error = _view(*resident())
    assert int(error[0, 0]) == 0
    np.testing.assert_array_equal(clean[0, :4], [1, 0, 2, 0])
    assert not np.asarray(clean[0, 4:]).any()
    np.testing.assert_array_equal(meta[0, [0, 4], 0], [7, 10])
    np.testing.assert_array_equal(meta[2, 0, :2], [9, 11])
    np.testing.assert_array_equal(meta[2, 4, :2], [30, 40])


@pytest.mark.skipif(not os.environ.get('TPU_BEAM_LARGE_FINAL'),
                    reason='set TPU_BEAM_LARGE_FINAL=1 for the 32K-record union')
def test_two_full_16384_banks_keep_all_24576_winners():
    from types import SimpleNamespace
    from tpu_beam_search.beam_final_threshold import make_final_threshold_call

    capacity = 16384
    a = np.zeros((1, 8, capacity), np.uint32)
    b = np.zeros_like(a)
    a[0, 0] = np.arange(capacity, dtype=np.uint32)[::-1]
    b[0, 0] = a[0, 0] + capacity // 2
    a[0, 4], a[0, 6], b[0, 6] = 0xffffffff, 2, 1
    controls = np.zeros((1, 8, 128), np.uint32)
    controls[0, :2, 0] = capacity
    meta, clean, error = _view(jnp.asarray(a), jnp.asarray(b), jnp.asarray(controls),
                               jnp.zeros((1, 128), jnp.uint32))
    assert int(error[0, 0]) == 0
    np.testing.assert_array_equal(clean[0, :2], [capacity, capacity // 2])
    n = capacity + capacity // 2
    rows = np.asarray(meta).transpose(1, 0, 2).reshape(8, 2 * capacity)
    np.testing.assert_array_equal(rows[0, :n], np.arange(n, dtype=np.uint32))
    assert np.all(rows[6, :capacity // 2] == 2) and np.all(rows[6, capacity // 2:n] == 1)
    assert np.all(rows[4, :capacity // 2] == 0xffffffff) and not rows[4, capacity // 2:n].any()
    assert np.all(rows[6, n:] == 0xffffffff)
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(capacity + 1)
    cutoff = make_final_threshold_call(SimpleNamespace(size=1), interpret=True)(meta[:, 6, :], clean, beam)
    assert int(cutoff[0]) == 2


def test_full_hash_parent_route_order_invalid_score_and_tail_across_bank_capacity():
    # 384 is tile-aligned, but neither C nor 2*C is a power of two.
    capacity = 384
    u32max = 0xffffffff
    rows_a = [(i + 100, i, 4, 1) for i in range(capacity - 12)]
    rows_b = [(i + 200, i + 4, i % 9, 2) for i in range(capacity - 10)]
    # Exercise all 4 hash words, unsigned parent high/low and route tie breakers.
    # Keep a real all-ones hash and remove a real UINT32_MAX score.
    rows_a += [(1 << 96, 3, 5, 1), (1 << 64, 5 << 32, 5, 0),
               (1 << 32, (3 << 32) + 9, 5, 0), (1, 2, 7, u32max),
               ((1 << 128) - 1, 0, 1, 3), (0, 0, u32max, 0)]
    rows_b += [(1 << 96, 22, 4, 2), (1 << 64, (4 << 32) + u32max, 5, 10),
               (1 << 32, (3 << 32) + 2, 5, 90), (1, 2, 7, 0x80000001),
               (1, 2, 7, 0x7fffffff)]
    rng = np.random.default_rng(2947)
    rng.shuffle(rows_a)
    rng.shuffle(rows_b)
    # Poison every unused slot with a plausible, better-scored candidate.
    banks = []
    for rows in (rows_a, rows_b):
        words = pack_candidates(*zip(*rows), capacity=capacity)
        words[:, len(rows):] = 0
        banks.append(jnp.asarray(words[None, :, :]))
    ctl = np.zeros((1, 8, 128), np.uint32)
    ctl[0, :2, 0] = len(rows_a), len(rows_b)
    meta, clean, error = _view(*banks, jnp.asarray(ctl), jnp.zeros((1, 128), jnp.uint32))
    expected = {}
    for key, parent, score, route in rows_a + rows_b:
        if score != u32max:
            winner = score, parent, route
            expected[key] = min(expected.get(key, winner), winner)
    assert int(error[0, 0]) == 0 and len(expected) > capacity
    np.testing.assert_array_equal(clean[0, :2], [capacity, len(expected) - capacity])
    observed = []
    for physical in range(2):
        count = int(clean[0, physical])
        observed.extend(zip(*unpack_candidates(np.asarray(meta[physical]), count=count)))
        assert (np.asarray(meta[physical, 6, count:]) == u32max).all()
    assert observed == [(key, parent, score, route)
                        for key, (score, parent, route) in sorted(expected.items())]


@pytest.mark.parametrize('row,value', [(0, 129), (1, 0xffffffff), (2, 1), (3, 2),
                                       (4, 1), (5, 5), (7, 1), (None, 1)])
def test_failed_resident_state_rejects_all_shards(row, value):
    a, b, controls, prior = resident()
    if row is None:
        prior = prior.at[0, 0].set(value)
    else:
        controls = controls.at[1, row, 0].set(value)
    _, clean, error = _view(a, b, controls, prior)
    assert not np.asarray(clean).any() and int(error[0, 0]) == 1
