import numpy as np
import jax
import jax.numpy as jnp
import pytest


@pytest.mark.parametrize(('cutoff', 'winners'), [
    (7, [0, *range(2, 126), 127, *range(129, 255), 256, 258]),
    (6, []),
    (9, list(range(259))),
], ids=['holes-across-tiles', 'none', 'all'])
def test_s4_clean_filter_uses_ordered_tiles_and_returns_exact_records_and_neutral_tail(
        monkeypatch, cutoff, winners):
    from jax.experimental.pallas import tpu as pltpu
    from tpu_beam_search import beam_s4_merge
    from tpu_beam_search.beam_s4_commit import make_s4_winner_selector

    width, clean_count = 512, 259
    words = np.full((8, width), 0xd3adbeaf, np.uint32)
    lanes = np.arange(clean_count, dtype=np.uint32)
    words[:4, :clean_count] = np.array([[0], [0x10002], [0x20003], [0x30004]], np.uint32)
    words[0, :clean_count] = lanes + 1
    words[4, :clean_count] = lanes ^ np.uint32(0xa5a50000)
    words[5, :clean_count] = lanes + np.uint32(0x80000000)
    words[7, :clean_count] = (lanes << 16) | np.uint32(0x207)
    words[6, :clean_count] = 7
    words[6, [1, 126, 128, 255, 257]] = 9
    words[6, clean_count:] = 0  # Poison beyond live must never pass the filter.

    interpretation = pltpu.InterpretParams(detect_races=True)
    executions = []
    compact = beam_s4_merge._compact_sorted_tiles

    def observe(records, keep, *, interpret=False):
        assert interpret is interpretation
        packed, count = compact(records, keep, interpret=interpret)
        jax.debug.callback(lambda _: executions.append(records.shape), count[0, 0, 0])
        return packed, count

    monkeypatch.setattr(beam_s4_merge, '_compact_sorted_tiles', observe)
    select = make_s4_winner_selector(interpret=interpretation)
    actual, count = select(
        jnp.asarray(words), jnp.asarray([clean_count], jnp.uint32),
        jnp.uint32(clean_count), jnp.asarray([cutoff], jnp.uint32), dirty_width=128)

    # The five excluded source ordinals are given above; remaining records
    # retain their original order, including across both 128-column edges.
    expected = np.zeros_like(words)
    expected[6] = np.uint32(0xffffffff)
    expected[:, :len(winners)] = words[:, winners]
    expected_count = np.zeros((1, 128), np.uint32)
    expected_count[0, 0] = len(winners)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(count, expected_count)
    jax.effects_barrier()
    assert executions == [(1, 8, width)]


@pytest.mark.parametrize('case', ['ordinal', 'hash-inversion', 'wide-parent'])
def test_native_single_sort_deduplicates_across_unaligned_clean_prefix(monkeypatch, case):
    from tpu_beam_search import beam_s4_commit as s4
    from tpu_beam_search import beam_s4_merge as merge

    width, clean, dirty, limit = 32768, 16900, 8205, 12
    total = clean + dirty
    words = np.zeros((8, width), np.uint32)
    lanes = np.arange(total, dtype=np.uint32)
    # Duplicates within the tail and across the seam. In the collision
    # case, the score order of some groups inverts the full hash order.
    hashes = np.where(lanes < clean, lanes, 15000 + lanes % 5000)
    words[3, :total] = hashes // 4
    if case != 'hash-inversion':
        words[2, :total] = (hashes % 4) << 30
    words[0, :total] = hashes % 4
    words[4, :total] = 131071 - lanes
    words[6, :total] = lanes % 17
    words[7, :total] = ((lanes % 8) << 16) | (7 << 8) | (lanes % 30)
    if case == 'wide-parent':
        words[5, 1] = 1
    words[6, total:] = 0  # Unwritten tail must not enter the sort.

    live = np.flatnonzero(words[6, :total] <= limit)
    order = live[np.lexsort(tuple(words[i, live] for i in (7, 4, 5, 6, 0, 1, 2, 3)))]
    winners = order[np.r_[True, np.any(words[:4, order[1:]] != words[:4, order[:-1]], axis=0)]]
    expected = np.zeros_like(words)
    expected[6] = np.uint32(0xffffffff)
    expected[:, :len(winners)] = words[:, winners]
    native = merge._sort_s4_ordinals
    observed = []

    def observe(rows, live):
        result, fallback = native(rows, live)
        observed.append((rows.shape, bool(fallback)))
        return result, fallback

    monkeypatch.setattr(merge, '_sort_s4_ordinals', observe)
    prepare = s4.make_s4_record_preparer(
        bins=32, compact_histograms=True, interpret=False, native_merge_32k=True)
    with jax.disable_jit():
        actual, histogram, count = prepare(
            jnp.asarray(words), jnp.asarray([total], jnp.uint32), jnp.uint32(clean),
            jnp.asarray([limit], jnp.uint32), dirty_width=16384)
    assert observed == [((8, 32768), case != 'ordinal')]
    assert int(count[0, 0]) == int(histogram[0, width]) == len(winners)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(histogram[0, :width], np.sort(expected[6]))


def test_single_16k_ordinal_sort_keeps_last_lane_and_excludes_padding():
    from tpu_beam_search.beam_s4_merge import sort_s4_batch

    width = 16384
    words = np.zeros((1, 8, width), np.uint32)
    words[:, 6] = 42
    words[0, 6, [2, 5, -1]] = [1, 2, 1]
    words[0, 3, [2, 5, -1]] = [7, 1, 7]
    words[0, 4, [2, 5, -1]] = [131071, 6, 5]
    records, counts = sort_s4_batch(jnp.asarray(words), jnp.array([0], jnp.uint32),
        jnp.array([width], jnp.uint32), jnp.array([2], jnp.uint32),
        eight_rank_routes=True, ordinal_sort=True)
    assert int(counts[0, 0, 0]) == 2
    np.testing.assert_array_equal(records[0, :, :2], words[0][:, [5, -1]])
    assert np.all(np.asarray(records[0, 6, 2:]) == 0xffffffff)


def test_reserved_s4_job_dedups_clean_dirty_and_publishes_matching_histogram():
    from tpu_beam_search import beam_s4_commit as module
    assert hasattr(module,'pallas_run_reserved_s4')
    words = np.zeros((8,128),np.uint32)
    words[0,:4] = [1,2,1,3]
    words[6,:4] = [7,5,3,8]
    words[4,:4] = [10,20,30,40]
    hist_a,hist_b = np.full((1,128),11,np.uint32),np.full((1,128),22,np.uint32)
    c = np.zeros((4,128),np.uint32)
    c[:,0] = (2,2,1,1)
    actual = module.pallas_run_reserved_s4(*map(jnp.asarray,(words,hist_a,hist_b,c)),
        jnp.array([7],jnp.uint32),bins=128,interpret=True)
    want = np.zeros_like(words)
    want[6] = np.uint32(0xffffffff)
    want[:,:2] = words[:,[2,1]]
    hist = np.zeros_like(hist_a)
    hist[0,3],hist[0,5] = 1,1
    c[:,0] = (2,0,0,0)
    for got,expected in zip(actual,(want,hist,hist_b,c)):
        np.testing.assert_array_equal(got,expected)

    # Simulate the next reservation; the data and histogram arrays are the
    # returned versions, not stale pre-alias inputs. No device scheduler claim.
    again_control = np.asarray(actual[3]).copy()
    again_control[2,0] = 1
    again = module.pallas_run_reserved_s4(*actual[:3],jnp.asarray(again_control),
        jnp.array([0],jnp.uint32),bins=128,interpret=True)
    empty = np.zeros_like(want)
    empty[6] = np.uint32(0xffffffff)
    again_control[:,0] = (0,0,0,1)
    for got,expected in zip(again,(empty,hist,np.zeros_like(hist),again_control)):
        np.testing.assert_array_equal(got,expected)


@pytest.mark.parametrize('live,canonical_bank_tail', [(128, False), (129, False), (129, True)])
def test_reserved_s4_job_crosses_sort_span_without_losing_dirty_winner(live, canonical_bank_tail):
    from tpu_beam_search.beam_s4_commit import pallas_run_reserved_s4

    words = np.full((8, 512), 73, np.uint32)
    words[6, :] = 0  # Poisoned tail would otherwise beat live scores.
    words[0, :129] = np.arange(129, dtype=np.uint32)
    words[4, :129] = np.arange(1000, 1129, dtype=np.uint32)
    words[6, :129] = 5
    words[6, 127] = 6
    words[0, 128], words[6, 128] = 1, 2
    if canonical_bank_tail:
        words[:, live:] = 0
        words[6, live:] = np.uint32(0xffffffff)
    histogram = np.full((1, 128), 99, np.uint32)
    control = np.zeros((4, 128), np.uint32)
    control[:, 0] = [127, live - 127, 1, 0]

    result = pallas_run_reserved_s4(
        *map(jnp.asarray, (words, histogram, histogram, control)),
        jnp.asarray([5], jnp.uint32), bins=128, canonical_bank_tail=canonical_bank_tail,
        interpret=True)

    previous_winner = 1 if live == 128 else 128
    expected = np.zeros_like(words)
    expected[6, :] = np.uint32(0xffffffff)
    expected[:, :127] = words[:, [0, previous_winner, *range(2, 127)]]
    expected_histogram = np.zeros_like(histogram)
    expected_histogram[0, 2] = int(live == 129)
    expected_histogram[0, 5] = 127 - expected_histogram[0, 2]
    control[:, 0] = [127, 0, 0, 1]
    for got, want in zip(result, (expected, histogram, expected_histogram, control), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize('ordered,expected_sort_span', [(True, 128), (False, 256)])
def test_s4_sorts_only_dirty_when_clean_has_canonical_hash_order(
        monkeypatch, ordered, expected_sort_span):
    from tpu_beam_search import beam_external_sort
    from tpu_beam_search.beam_s4_commit import pallas_run_reserved_s4

    clean_count = 249
    words = np.zeros((8, 512), np.uint32)
    words[6] = 0xffffffff
    words[0, :clean_count] = 2 * np.arange(clean_count) + 2
    words[3, 125:clean_count] = 1
    words[4:8, :clean_count] = np.array([[10], [1], [6], [30]], np.uint32)
    words[:4, clean_count - 1] = 0xffffffff
    # Equal hashes exercise score, both parent words and unsigned route ties.
    dirty = words[:, [0, 0, 1, 2, 0, 0, clean_count - 1]]
    dirty[0, [0, 1, 4, 5]] = [1, 3, 3, 5]
    dirty[4:, 1] = [3, 2, 7, 0]
    dirty[4:, 2] = [100, 0, 6, 40]
    dirty[4:, 3] = [9, 1, 6, 50]
    dirty[4:, 4] = [20, 1, 7, 0]
    dirty[6, 5] = 8
    dirty[7, 6] = 29
    words[:, clean_count:256] = dirty
    if not ordered:
        words[:, [22, 23]] = words[:, [23, 22]]

    def hash_key(record):
        return tuple(record[i] for i in (3, 2, 1, 0))

    def winner_key(record):
        return tuple(record[i] for i in (6, 5, 4, 7))

    selected = {}
    for record in words[:, :256].T:
        key = hash_key(record)
        if record[6] <= 7 and (key not in selected or winner_key(record) < winner_key(selected[key])):
            selected[key] = record
    expected = np.zeros_like(words)
    expected[6] = 0xffffffff
    expected[:, :len(selected)] = np.stack([selected[h] for h in sorted(selected)], axis=1)
    expected_scores = np.sort(expected[6, :len(selected)])

    actual_sort_spans = []
    original = beam_external_sort.pallas_external_stream4_dedup

    def record_executed_sort(words, count, cutoff, **kwargs):
        jax.debug.callback(lambda _: actual_sort_spans.append(words.shape[1]), count)
        return original(words, count, cutoff, **kwargs)

    monkeypatch.setattr(beam_external_sort, 'pallas_external_stream4_dedup', record_executed_sort)
    histogram = np.full((1, 512 + 128), 99, np.uint32)
    control = np.zeros((4, 128), np.uint32)
    control[:, 0] = [clean_count, 7, 1, 0]
    records, ha, hb, done = pallas_run_reserved_s4(
        *map(jnp.asarray, (words, histogram, histogram, control)),
        jnp.asarray([7], jnp.uint32), bins=16, canonical_bank_tail=True,
        compact_histograms=True, interpret=True)
    np.testing.assert_array_equal(records, expected)
    np.testing.assert_array_equal(ha, histogram)
    np.testing.assert_array_equal(hb[0, :len(selected)], expected_scores)
    assert int(hb[0, 512]) == len(selected)
    np.testing.assert_array_equal(done[:, 0], [len(selected), 0, 0, 1])
    jax.effects_barrier()
    assert actual_sort_spans == [expected_sort_span]
