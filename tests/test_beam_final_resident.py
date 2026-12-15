import jax
import jax.numpy as jnp
import numpy as np
import pytest


def resident(capacity=128):
    a = np.zeros((2,8,capacity),np.uint32)
    b = np.zeros_like(a)
    a[:,6],b[:,6] = 0xffffffff,0xffffffff
    # Same hash in A0 and B0; distinct parent history must survive final view.
    a[:,0,0], b[:,0,0] = [7,9], [7,11]
    a[:,4,0], b[:,4,0] = [10,30], [20,40]
    a[:,6,0], b[:,6,0] = 5,5
    ctl = np.zeros((2,8,128),np.uint32)
    ctl[:,:2,0] = 1
    return tuple(map(jnp.asarray,(a,b,ctl,np.zeros((1,128),np.uint32))))


def test_logical_sibling_union_deduplicates_and_keeps_cuda_winner_order():
    from tpu_beam_search.beam_final_resident import pallas_final_resident_view
    meta,clean,error = pallas_final_resident_view(*resident(),interpret=True)
    np.testing.assert_array_equal(np.asarray(clean)[0,:4],[1,0,2,0])
    # Hash 7 is present in both banks. Equal scores keep the lower full
    # parent index, and the distinct hash 9/11 records remain in shard order.
    np.testing.assert_array_equal(np.asarray(meta)[0,0,:1],[7])
    np.testing.assert_array_equal(np.asarray(meta)[2,0,:2],[9,11])
    np.testing.assert_array_equal(np.asarray(meta)[0,4,0],[10])
    np.testing.assert_array_equal(np.asarray(meta)[2,4,:2],[30,40])
    assert int(error[0,0]) == 0


def test_logical_sibling_union_with_small_prefixes_in_large_banks():
    from tpu_beam_search.beam_final_resident import pallas_final_resident_view
    meta,clean,error = pallas_final_resident_view(*resident(512),interpret=True)
    np.testing.assert_array_equal(np.asarray(clean)[0,:4],[1,0,2,0])
    np.testing.assert_array_equal(np.asarray(meta)[0,0,:1],[7])
    np.testing.assert_array_equal(np.asarray(meta)[2,0,:2],[9,11])
    assert int(error[0,0]) == 0


@pytest.mark.parametrize('delivery_only', [False, True])
def test_logical_sibling_union_preserves_records_at_span_and_bank_boundaries(delivery_only):
    from tpu_beam_search.beam_final_resident import pallas_final_resident_view

    def records(ids):
        ids = np.asarray(ids, dtype=np.uint32)
        values = np.vstack((ids, ids + 7, ids + 11, ids + 13, ids + 17,
                            np.full_like(ids, 2), np.full_like(ids, 5), ids + 23))
        return values

    capacity = 256
    a = np.broadcast_to(records([402]), (4, 8, capacity)).copy()
    b = np.broadcast_to(records([403]), (4, 8, capacity)).copy()
    controls = np.zeros((4, 8, 128), np.uint32)
    a[0, :, :128] = records(np.arange(128))
    a[0, 6, 0] = 0
    a[0, 6, 128:] = 0  # Live key zero must be counted only in the prefix.
    b[1, :, :129] = records(np.arange(129))
    a[2] = records(np.arange(capacity))
    b[2, :, :6] = records([0, 1, 2, 256, 257, 258])
    b[2, 6, 0] = 4
    b[2, 4:6, 1] = [0xffffffff, 1]
    b[2, 7, 2] = 3
    b[2, 6, 4:6] = [0xfffffffe, 0xffffffff]
    controls[:, :2, 0] = [[128, 0], [0, 129], [capacity, 6], [0, 0]]
    expected = np.zeros((8, 8, capacity), np.uint32)
    expected[:, 6] = 0xffffffff
    expected[0, :, :128] = a[0, :, :128]
    expected[2, :, :129] = b[1, :, :129]
    expected[4] = a[2]
    expected[4, :, :3] = b[2, :, :3]
    expected[5, :, :2] = b[2, :, 3:5]
    clean_counts = np.zeros((1, 128), np.uint32)
    clean_counts[0, :6] = [128, 0, 129, 0, capacity, 2]

    meta, clean, error, histogram = pallas_final_resident_view(
        *map(jnp.asarray, (a, b, controls, np.zeros((1, 128), np.uint32))),
        histogram_bins=6, delivery_only=delivery_only, interpret=True)
    np.testing.assert_array_equal(meta, expected[:, 4:] if delivery_only else expected)
    np.testing.assert_array_equal(clean, clean_counts)
    assert not np.asarray(error).any()
    expected_bins = np.zeros((2, 128), np.uint32)
    expected_bins[0, [0, 4, 5]] = [1, 1, 512]
    np.testing.assert_array_equal(histogram, expected_bins)


def test_logical_union_resolves_full_winner_keys_for_split_hash_pairs():
    from tpu_beam_search.beam_final_resident import pallas_final_resident_view

    capacity, shards = 256, 4
    maximum = np.uint32(0xffffffff)
    a = np.zeros((shards, 8, capacity), np.uint32)
    b = np.zeros_like(a)
    a[:, 0, :129] = np.arange(129, dtype=np.uint32)
    a[:, 6, :129] = 5
    b[:, 0, 0] = 127
    b[:, :4, 1] = maximum  # Live maximum hash at the end of a mixed tile.
    b[:, 6, :2] = 5

    # A precedes B for equal hashes in the co-rank. The full-key winners
    # are nevertheless in B, at lane 128. Each pair differs at a distinct
    # tie-break field in order: score, parent high, parent low, route.
    a[:, 4:, 127] = [[1, 1, maximum, 1], [1, 0x80000000, 5, 1],
                     [maximum, 0, 5, 1], [1, 0, 5, maximum]]
    b[:, 4:, 0] = [[maximum, maximum, 5, maximum], [maximum, 0x7fffffff, 5, maximum],
                   [0x80000000, 0, 5, maximum], [1, 0, 5, 0x80000000]]
    # The second tile has live entries from both banks and a large tail.
    controls = np.zeros((shards, 8, 128), np.uint32)
    controls[:, :2, 0] = [129, 2]
    expected = np.zeros((2 * shards, 8, capacity), np.uint32)
    expected[:, 6] = maximum
    expected[0::2, :, :129] = a[:, :, :129]
    expected[0::2, :, 127] = b[:, :, 0]
    expected[0::2, :, 129] = b[:, :, 1]

    meta, clean, error = pallas_final_resident_view(
        *map(jnp.asarray, (a, b, controls, np.zeros((1, 128), np.uint32))), interpret=True)
    np.testing.assert_array_equal(meta, expected)
    np.testing.assert_array_equal(clean[0, :2 * shards], [130, 0] * shards)
    assert not np.asarray(error).any()


@pytest.mark.parametrize('extra_dirty,projected', [(0, False), (1, False), (0, True), (1, True)])
def test_dirty_final_union_preserves_winners_at_native_sort_limit(extra_dirty, projected):
    from tpu_beam_search.beam_external_sort import NATIVE_WINNER_SORT_LIMIT
    from tpu_beam_search.beam_final_resident import pallas_final_resident_view

    capacity = 32768 if projected else NATIVE_WINNER_SORT_LIMIT
    clean_a = capacity - 5
    a = np.zeros((1, 8, capacity), np.uint32)
    b = np.zeros_like(a)
    a[0, 0, :clean_a] = np.arange(clean_a)
    a[0, 6, :clean_a] = 99
    # Two dirty A records are out of hash order. The first wins by unsigned
    # route against clean A; the second loses to dirty B by full parent ID.
    a[0, 4:, 2] = [0xffffffff, 0x80000000, 5, 0x80000001]
    a[0, :, clean_a] = [2, 0, 0, 0, 0xffffffff, 0x80000000, 5, 0x7fffffff]
    a[0, :, clean_a + 1] = [1, 0, 0, 0, 25, 1, 5, 0]
    b[0, :, :4] = [
        [0, 3, 1, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
        [12, 31, 17, 0], [0, 0, 1, 0], [4, 5, 5, 6], [0, 0, 0, 0],
    ]
    controls = np.zeros((1, 8, 128), np.uint32)
    controls[0, :4, 0] = [clean_a, 2, 2, 1 + extra_dirty]
    records, counts, errors, histogram = pallas_final_resident_view(
        jnp.asarray(a), jnp.asarray(b), jnp.asarray(controls),
        jnp.zeros((1, 128), jnp.uint32), prior_cutoff=jnp.array([5], jnp.uint32),
        histogram_bins=8, include_dirty=True, delivery_only=projected, interpret=True)

    expected = np.stack((b[0, :, 0], b[0, :, 2], a[0, :, clean_a], b[0, :, 1]), axis=1)
    np.testing.assert_array_equal(records[0, :, :4], expected[4:] if projected else expected)
    np.testing.assert_array_equal(counts[0, :2], [4, 0])
    expected_bins = np.zeros((2, 128), np.uint32)
    expected_bins[0, 4:6] = [1, 3]
    np.testing.assert_array_equal(histogram, expected_bins)
    assert not np.asarray(errors).any()


@pytest.mark.parametrize('ordered', [True, False])
def test_frozen_union_merges_ordered_banks_without_sorting(monkeypatch, ordered):
    from tpu_beam_search import beam_ab_union
    from tpu_beam_search.beam_final_resident import pallas_final_resident_view

    calls = []
    sort = beam_ab_union.pallas_external_stream4_dedup

    def record_executed_sort(words, count, cutoff, **kwargs):
        jax.debug.callback(lambda _: calls.append(words.shape[1]), count)
        return sort(words, count, cutoff, **kwargs)

    monkeypatch.setattr(beam_ab_union, 'pallas_external_stream4_dedup', record_executed_sort)
    largest = 0xffffffff
    left = np.array([[2, 0, 0, 0, 3, 5, 7, 9],
                     [3, 0, 0, 0, 4, 5, 7, 9],
                     [largest, largest, largest, largest, 7, 4, 7, 9]], np.uint32)
    right = np.array([[1, 0, 0, 0, 2, 6, 8, 3],
                      [2, 0, 0, 0, largest, 4, 7, 12],
                      [4, 0, 0, 0, 4, 6, 3, 3],
                      [largest, largest, largest, largest, 7, 4, 7, 6]], np.uint32)
    capacity = 128
    a = np.full((1, 8, capacity), 41, np.uint32)
    b = np.full_like(a, 42)
    a[0, :, :len(left)] = (left if ordered else left[[1, 0, 2]]).T
    b[0, :, :len(right)] = right.T
    controls = np.zeros((1, 8, 128), np.uint32)
    controls[0, :2, 0] = [len(left), len(right)]

    meta, clean, error = pallas_final_resident_view(
        *map(jnp.asarray, (a, b, controls, np.zeros((1, 128), np.uint32))), interpret=True)
    winners = np.stack((right[0], right[1], left[1], right[2], right[3]))
    expected = np.zeros((2, 8, capacity), np.uint32)
    expected[:, 6] = largest
    expected[0, :, :len(winners)] = winners.T
    np.testing.assert_array_equal(meta, expected)
    np.testing.assert_array_equal(clean[0, :2], [len(winners), 0])
    assert not np.asarray(error).any()
    jax.effects_barrier()
    assert calls == ([] if ordered else [128])


@pytest.mark.parametrize('fault',['dirty','busy','fatal','count','prior'])
def test_unfrozen_or_failed_resident_state_cannot_enter_final_selection(fault):
    from tpu_beam_search.beam_final_resident import pallas_final_resident_view
    a,b,c,error = resident()
    if fault == 'dirty': c = c.at[1,3,0].set(1)
    if fault == 'busy': c = c.at[1,5,0].set(1)
    if fault == 'fatal': c = c.at[1,7,0].set(1)
    if fault == 'count': c = c.at[1,1,0].set(129)
    if fault == 'prior': error = error.at[0,0].set(1)
    meta,clean,error,histogram = pallas_final_resident_view(
        a,b,c,error,histogram_bins=16,interpret=True)
    assert not np.asarray(clean).any() and int(error[0,0]) == 1
    assert np.all(np.asarray(meta)[:, 6] == 0xffffffff)
    assert not np.asarray(meta)[:, [0, 1, 2, 3, 4, 5, 7]].any()
    assert not np.asarray(histogram).any()


def test_compact_final_provenance_distinguishes_max_inline_and_wide_winners():
    from tpu_beam_search.beam_final_locators import (
        compact_final_locators, read_selected_provenance,
    )

    maximum = (1 << 19) - 1
    a = np.zeros((2, 8, 128), np.uint32)
    b = np.zeros_like(a)
    a[0, :, 0] = [7, 0, 0, 0, maximum, 0, 4, 0x303ff]
    a[1, :, 0] = [9, 0, 0, 0, 1, 3, 4, 0xff00ff00]
    b[1, :, 0] = [9, 0, 0, 0, 2, 2, 4, 0xff00ff01]
    controls = np.zeros((2, 8, 128), np.uint32)
    controls[:, 0, 0] = 1
    controls[1, 3, 0] = 1
    a, b, controls = map(jnp.asarray, (a, b, controls))
    error = jnp.zeros((1, 128), jnp.uint32)
    meta, counts, error, histogram = compact_final_locators(
        a, b, controls, error, jnp.array([4], jnp.uint32), bins=8)
    np.testing.assert_array_equal(counts[0, :2], [1, 1])
    np.testing.assert_array_equal(histogram[:, 4], [2, 0])
    np.testing.assert_array_equal(meta[:, 1, 0], [0x7fffffff, 0x80000180])

    packed = jnp.stack((meta[:, 1, 0], jnp.array([19, 20], jnp.uint32),
                        jnp.array([1, 1], jnp.uint32), jnp.array([1, 1], jnp.uint32)))
    restored, status = read_selected_provenance(packed, a, b, controls, error)
    np.testing.assert_array_equal(restored, [[maximum, 2], [0, 2], [0x303ff, 0xff00ff01],
                                            [19, 20], [1, 1], [1, 1]])
    assert int(status[0, 0]) == 0

    restored, status = read_selected_provenance(packed.at[0, 1].add(1), a, b, controls, error)
    assert int(status[0, 0]) == 1
    assert not np.asarray(restored).any()
