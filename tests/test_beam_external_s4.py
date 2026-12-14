import os
import subprocess
import pytest
import jax
import jax.numpy as jnp
import numpy as np


def test_external_s4_uses_parent_high_low_route_not_payload_and_keeps_all_unique():
    from tpu_beam_search import beam_external_sort as module
    assert hasattr(module,'pallas_external_stream4_dedup')
    w = np.zeros((8,256),np.uint32)
    w[0] = np.arange(256,dtype=np.uint32)
    w[6] = 7
    w[0,128:132] = 1
    w[4,1],w[5,1] = 0,2
    w[4,128],w[5,128] = 100,1
    w[4,129],w[5,129],w[7,129] = 99,1,10
    w[4,130],w[5,130],w[7,130] = 99,1,9
    w[6,131] = 8
    keep = [0,130,*range(2,128),*range(132,256)]
    expected = np.zeros_like(w)
    expected[6] = np.uint32(0xffffffff)
    expected[:,:252] = w[:,keep]
    actual,count = module.pallas_external_stream4_dedup(jnp.asarray(w),
        jnp.array([256],jnp.uint32),jnp.array([7],jnp.uint32),interpret=True)
    np.testing.assert_array_equal(actual,expected)
    assert int(count[0,0]) == 252


def test_external_s4_keeps_all_ones_record_ahead_of_masked_padding():
    from tpu_beam_search.beam_external_sort import pallas_external_stream4_dedup

    maximum = np.uint32(0xffffffff)
    words = np.full((8, 256), maximum, np.uint32)
    # A masked record and a record beyond the count would both win on score.
    words[6, [14, 255]] = 0
    mask = np.zeros((1, 256), np.uint32)
    mask[0, [12, 160, 255]] = 1

    for limit, expected_count in ((255, 1), (12, 0)):
        actual, count = pallas_external_stream4_dedup(
            jnp.asarray(words), jnp.array([limit], jnp.uint32),
            jnp.array([maximum], jnp.uint32), valid_mask=jnp.asarray(mask), interpret=True)
        oracle = np.zeros_like(words)
        oracle[6] = maximum
        oracle[:, :expected_count] = maximum
        np.testing.assert_array_equal(actual, oracle)
        counts = np.zeros((1, 128), np.uint32)
        counts[0, 0] = expected_count
        np.testing.assert_array_equal(count, counts)


def test_native_s4_packs_provenance_with_exact_batch_fallback():
    from tpu_beam_search.beam_external_sort import (
        pallas_external_stream4_dedup, pallas_external_stream4_dedup_batch,
    )

    width = 8192
    counts = np.array([319, 177, 0, width - 1], np.uint32)
    maximum = np.uint32(0xffffffff)
    rng = np.random.default_rng(70301)
    records = rng.integers(0, 2**32, (len(counts), 8, width), dtype=np.uint32)
    records[:, 4] %= 1 << 20
    records[:, 5] = 0
    records[:, 7] &= 0x303ff
    records[:, :4, 0] = records[:, :4, 1]
    records[:, 4, :2] = 0, 1
    records[:, 6, :2] = 3
    records[:, 7, :2] = 0, 0x20000
    records[:, :4, 4] = records[:, :4, 5]
    records[:, 4, 4:6] = 439
    records[:, 6, 4:6] = 35
    records[:, 7, 4:6] = 0x10000, 0x003ff  # source rank outranks owner and action
    records[:, :4, 6] = records[:, :4, 7]
    records[:, 4, 6:8] = 439
    records[:, 6, 6:8] = 35
    records[:, 7, 6:8] = 0x10300, 0x101ff  # owner outranks action
    records[0, :4, 3] = maximum  # legal sentinel-shaped hash
    records[0, 4:, 3] = (2**20 - 1, 0, maximum, 0x303ff)
    records[:, 5, -1] = maximum  # invalid lanes cannot disable packing

    def oracle(data, limits, masks):
        out = np.zeros_like(data)
        out[:, 6] = maximum
        counts_out = np.zeros((len(limits), 1, 128), np.uint32)
        for job, (words, count, mask) in enumerate(zip(data, limits, masks, strict=True)):
            live = np.flatnonzero((np.arange(width) < count) & mask)
            ordered = live[np.lexsort(tuple(words[p, live] for p in (7, 4, 5, 6, 0, 1, 2, 3)))]
            first = np.concatenate(([True], np.any(words[:4, ordered[1:]] !=
                                                   words[:4, ordered[:-1]], axis=0)))
            winners = ordered[first[:ordered.size]]
            out[job, :, :winners.size] = words[:, winners]
            counts_out[job, 0, 0] = winners.size
        return out, counts_out

    threshold = jnp.array([maximum], jnp.uint32)
    masks = np.ones((len(counts), width), dtype=bool)
    run = jax.jit(pallas_external_stream4_dedup_batch)
    for plane, value in ((5, 0), (5, 1), (4, 2**20), (7, 1 << 18)):
        data = records.copy()
        data[1, plane, 0] = value  # one job may force a common exact-sort branch
        actual = run(data, counts, threshold)
        expected = oracle(data, counts, masks)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, want)

    masks[1, 0] = False
    data[1, 5, 0] = maximum
    result, result_count = pallas_external_stream4_dedup(data[1], counts[1:2], threshold,
        valid_mask=masks[1:2].astype(np.uint32))
    expected, expected_count = oracle(data, counts, masks)
    np.testing.assert_array_equal(result, expected[1])
    np.testing.assert_array_equal(result_count, expected_count[1])


def test_native_single_s4_eight_rank_routes_and_high_hash_collisions():
    from tpu_beam_search.beam_s4_merge import sort_s4_batch

    width = 16384
    max_word = np.uint32(0xffffffff)
    words = np.zeros((8, width), np.uint32)
    words[3] = np.arange(width, dtype=np.uint32)
    words[6] = 17
    words[7] = 0x07071f
    words[4] = (1 << 21) - 1
    words[:4, :4] = 0
    words[7, :4] = [0x070000, 0x06071f, 0x06061f, 0x060600]
    words[:4, 4] = max_word
    words[6, 4] = max_word
    words[5, -1] = 1  # poison outside the count
    count = width - 1

    @jax.jit
    def run(rows, cutoff):
        return sort_s4_batch(rows[None], jnp.array([0], jnp.uint32),
                             jnp.array([count], jnp.uint32), cutoff,
                             eight_rank_routes=True)

    for case in ('packed', 'collision', 'high_parent', 'wide_route', 'wide_parent'):
        data = words.copy()
        if case == 'collision':
            # Only the low hash differs. The short sort must retry on all four words.
            data[3, 5] = 0
            data[0, 5] = 1
            data[6, 5] = 0
        elif case == 'high_parent':
            data[5, 3] = 1
        elif case == 'wide_route':
            data[7, 3] = 0x080000
        elif case == 'wide_parent':
            data[4, 3] = 1 << 21
        cutoff = max_word if case == 'packed' else np.uint32(17)
        live = np.flatnonzero(data[6, :count] <= cutoff)
        order = live[np.lexsort(tuple(data[p, live] for p in (7, 4, 5, 6, 0, 1, 2, 3)))]
        winners = order[np.r_[True, np.any(data[:4, order[1:]] != data[:4, order[:-1]], axis=0)]]
        expected = np.zeros_like(data)
        expected[6] = max_word
        expected[:, :winners.size] = data[:, winners]
        out, sizes = run(data, jnp.array([cutoff], jnp.uint32))
        np.testing.assert_array_equal(out[0], expected, err_msg=case)
        assert int(sizes[0, 0, 0]) == winners.size


@pytest.mark.parametrize('direct_reconstruction', [False, True], ids=['ordinal', 'direct'])
def test_external_s4_wide_comparator_keeps_exact_winners_and_falls_back(
        monkeypatch, direct_reconstruction):
    from tpu_beam_search import beam_external_sort as module
    from tpu_beam_search.beam_s4_commit import make_s4_record_preparer

    width = 16384
    maximum = np.uint32(0xffffffff)
    packed_limit = (1 << 26) - 1
    words = np.full((8, width), maximum, np.uint32)
    words[6] = 0
    words[:, :11] = 0
    words[0, :8] = [1, 1, 2, 2, 3, 3, 3, 3]
    words[4, :4] = [(1 << 25) + (1 << 21), (1 << 25) + (1 << 21) - 1,
                   (1 << 26) - 1, 0]
    words[6, :8] = [7, 7, 10, 11, 12, 12, 12, 12]
    words[7, 4:8] = [0x06071f, 0x070000, 0x06061f, 0x060600]
    words[:4, 8] = maximum
    words[4:, 8] = [packed_limit, 0, packed_limit, 0x07071f]
    words[:, 10] = words[:, 7]
    mask = np.ones((1, width), np.uint32)
    mask[0, 11] = 0  # Poison outside either admission gate cannot force fallback.

    planes_seen = []
    sort = module.pallas_external_bitonic_sort

    def observe_sort(keys, **options):
        jax.debug.callback(lambda planes: planes_seen.append(int(planes)), keys.shape[0])
        return sort(keys, **options)

    monkeypatch.setattr(module, 'pallas_external_bitonic_sort', observe_sort)

    @jax.jit
    def dedup(records, count, cutoff):
        return module.pallas_external_stream4_dedup(
            records, count, cutoff, valid_mask=jnp.asarray(mask),
            interpret=True, pack_wide_provenance=True,
            direct_packed_reconstruction=direct_reconstruction)

    boundary_score = words.copy()
    boundary_score[6, 8] = packed_limit + 1
    wide_parent = words.copy()
    wide_parent[5, :2] = [1, 2]
    wide_score = words.copy()
    wide_score[6, 8] = maximum
    packed_planes = 6 if direct_reconstruction else 7
    cases = (
        (words, 12, maximum, packed_planes),
        (boundary_score, 12, maximum, 7),
        (boundary_score, 12, packed_limit, packed_planes),
        (wide_parent, 12, maximum, 9),
        (wide_score, 12, maximum, 9),
        (words, 0, maximum, None),
    )
    expected_planes = []
    for data, live_count, cutoff, planes in cases:
        ordered = sorted(
            (tuple(data[3::-1, lane]), tuple(data[[6, 5, 4, 7], lane]), lane)
            for lane in range(live_count) if mask[0, lane] and data[6, lane] <= cutoff)
        first_by_hash = {}
        for hash_words, _, lane in ordered:
            first_by_hash.setdefault(hash_words, lane)
        winners = list(first_by_hash.values())
        expected = np.zeros_like(data)
        expected[6] = maximum
        expected[:, :len(winners)] = data[:, winners]
        expected_count = np.zeros((1, 128), np.uint32)
        expected_count[0, 0] = len(winners)
        actual, count = dedup(data, jnp.array([live_count], jnp.uint32),
                              jnp.array([cutoff], jnp.uint32))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(count, expected_count)
        if planes is not None:
            expected_planes.append(planes)

        if not direct_reconstruction and data is words and live_count == 12:
            # Cover the ordinary factory, which previously disabled packing
            # at 16K even when its caller supplied pack_wide_provenance=True.
            prepare = make_s4_record_preparer(
                bins=1 << 27, compact_histograms=True, interpret=True,
                pack_wide_provenance=True)
            # Resident input is a contiguous live prefix, unlike the direct
            # transport fixture: exclude its masked poison at lane 11 by count.
            prepared, histogram, prepared_count = prepare(
                jnp.asarray(data), jnp.array([live_count - 1], jnp.uint32),
                jnp.uint32(0), jnp.array([cutoff], jnp.uint32), dirty_width=8192)
            np.testing.assert_array_equal(prepared, expected)
            np.testing.assert_array_equal(prepared_count, expected_count)
            scores = np.full((1, width + 128), maximum, np.uint32)
            scores[0, :len(winners)] = np.sort(expected[6, :len(winners)])
            scores[0, width:] = 0
            scores[0, width] = len(winners)
            np.testing.assert_array_equal(histogram, scores)
            expected_planes.append(7)

    jax.effects_barrier()
    assert planes_seen == expected_planes


@pytest.mark.skipif(not os.environ.get('BEAM_SOURCE_ORACLE'),reason='source CPU oracle not configured')
@pytest.mark.parametrize('valid,threshold',[(0,0xffffffff),(251,5)])
def test_external_s4_matches_original_cpp_with_poisoned_tail(valid,threshold):
    from tpu_beam_search.beam_external_sort import pallas_external_stream4_dedup
    rng = np.random.default_rng(71421)
    w = rng.integers(0,2**32,(8,256),dtype=np.uint32)
    w[:4] = 0
    w[0] = rng.integers(0,35,256,dtype=np.uint32)
    w[3] = np.uint32(0x80000000)
    w[6] = rng.integers(0,8,256,dtype=np.uint32)
    raw = subprocess.run([os.environ['BEAM_SOURCE_ORACLE'],'dedup'],
        input=' '.join(map(str,[valid,threshold,*w[:,:valid].T.ravel()])),
        capture_output=True,text=True,check=True,timeout=30)
    records = np.asarray([list(map(int,line.split())) for line in raw.stdout.splitlines()],
                         np.uint32).reshape(-1,8)
    want = np.zeros_like(w)
    want[6] = np.uint32(0xffffffff)
    want[:,:len(records)] = records.T
    actual,count = pallas_external_stream4_dedup(jnp.asarray(w),jnp.array([valid],jnp.uint32),
        jnp.array([threshold],jnp.uint32),interpret=True)
    np.testing.assert_array_equal(actual,want)
    assert int(count[0,0]) == len(records)
