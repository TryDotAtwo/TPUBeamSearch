import importlib.util
import json
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import pytest


def test_committed_histogram_snapshot_selects_active_and_preserves_uint64_carry():
    assert importlib.util.find_spec('tpu_beam_search.beam_histogram_snapshot') is not None
    from tpu_beam_search.beam_histogram_snapshot import pallas_sum_committed_histograms
    a,b = np.zeros((8,256),np.uint32),np.zeros((8,256),np.uint32)
    active = np.zeros((1,128),np.uint32)
    active[0,:8] = [0,1,0,1,0,1,0,1]
    for rank in range(8):
        chosen,other = (a,b) if rank%2 == 0 else (b,a)
        chosen[rank,0] = 0xffffffff
        chosen[rank,128] = rank+1
        other[rank] = 12345
    result = pallas_sum_committed_histograms(*map(jnp.asarray,(a,b,active)),interpret=True)
    expected = np.zeros((2,256),np.uint32)
    expected[:,0] = (0xfffffff8,7)
    expected[0,128] = 36
    np.testing.assert_array_equal(result,expected)


@pytest.mark.parametrize("physical", [2, 6, 128])
def test_conservative_histogram_matches_cumulative_union_across_tiles(physical):
    from tpu_beam_search.beam_histogram_snapshot import pallas_conservative_union_histogram

    rng = np.random.default_rng(1079)
    a = rng.integers(0, 1 << 32, (physical, 384), dtype=np.uint32)
    b = rng.integers(0, 1 << 32, a.shape, dtype=np.uint32)
    versions = rng.integers(0, 4, (1, 128), dtype=np.uint32)
    selected = np.where((versions[0, :physical, None] & 1) == 0, a, b)
    cdf = np.cumsum(selected, axis=1, dtype=np.uint64)
    lower = np.maximum(cdf[::2], cdf[1::2]).sum(axis=0, dtype=np.uint64)
    expected = np.diff(lower, prepend=np.uint64(0))
    actual = np.asarray(pallas_conservative_union_histogram(
        *map(jnp.asarray, (a, b, versions)), interpret=True))
    np.testing.assert_array_equal(actual[0], expected.astype(np.uint32))
    np.testing.assert_array_equal(actual[1], expected >> np.uint64(32))


def test_conservative_histogram_requires_complete_physical_pairs():
    from tpu_beam_search.beam_histogram_snapshot import pallas_conservative_union_histogram

    hist = jnp.zeros((3, 128), jnp.uint32)
    with pytest.raises(ValueError):
        pallas_conservative_union_histogram(hist, hist, hist[:1])


def test_s5_histogram_and_cutoff_replay_native_cuda_bank_pairs():
    from tpu_beam_search.beam_histogram_snapshot import pallas_conservative_union_histogram
    from tpu_beam_search.beam_threshold import pallas_periodic_threshold

    fixture = Path(__file__).parent / "fixtures" / "cuda_logical_union" / "one_rank.json"
    captured = json.loads(fixture.read_text(encoding="utf-8"))
    bins = captured["score_bin_count"]
    width = (bins + 127) // 128 * 128
    versions = jnp.zeros((1, 128), jnp.uint32).at[0, 1].set(1)
    prior = jnp.zeros((2, 128), jnp.uint32)
    for case in captured["cases"]:
        native = case["cuda"]
        # CUDA captured these rows after each physical bank's own cleanup.
        # Select publication 0 for A and 1 for B and poison the other two.
        a = np.zeros((2, width), np.uint32)
        b = np.zeros_like(a)
        a[1, 0] = b[0, 0] = 0xffffffff
        for bank, hist in ((native["a"], a[0]), (native["b"], b[1])):
            for row in bank:
                if row[6] < bins:
                    hist[row[6]] += 1
        counted = pallas_conservative_union_histogram(
            jnp.asarray(a), jnp.asarray(b), versions, interpret=True)
        expected = np.zeros((2, width), np.uint32)
        for score, count in native["online_hist"]:
            expected[0, score] = count
        np.testing.assert_array_equal(counted, expected, err_msg=case["name"])
        beam = prior.at[0, 0].set(case["beam"])
        cutoff = pallas_periodic_threshold(counted, beam, prior, bins=bins, interpret=True)
        np.testing.assert_array_equal(cutoff[:, 0],
            [native["online_threshold"], native["online_initialized"]], err_msg=case["name"])
