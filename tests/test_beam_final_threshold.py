from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_final_threshold import (
    FINAL_SCORE_BINS, make_final_threshold_call, pallas_final_bucket_choice)


def test_exact_radix_order_statistic_with_dirty_holes_and_uint64_beams():
    live = [[127, 16384, 307200, 0, 128, 16383, 307201, 0xffffffff],
            [], [129, 307199, 16385, 128, 0, 0x80000000]]
    scores = np.zeros((3, 256), np.uint32)
    counts = np.zeros((1, 128), np.uint32)
    for shard, values in enumerate(live):
        scores[shard, :len(values)] = values
        counts[0, shard] = len(values)
    valid = sorted(score for shard in live for score in shard if score < FINAL_SCORE_BINS)
    find_cutoff = jax.jit(make_final_threshold_call(SimpleNamespace(size=1), interpret=True))
    for k in (*range(len(valid) + 2), 1 << 32, (1 << 64) - 1):
        beam = np.zeros((2, 128), np.uint32)
        beam[:, 0] = k & 0xffffffff, k >> 32
        cutoff = find_cutoff(jnp.asarray(scores), jnp.asarray(counts), jnp.asarray(beam))
        expected = 0 if k == 0 else valid[k - 1] if k <= len(valid) else 0xffffffff
        assert int(cutoff[0]) == expected


def test_bucket_counts_cross_uint32_boundary_before_refining_next_digit():
    counts = np.zeros((2, 128), np.uint32)
    counts[0, [0, 1, 2]] = [0xffffffff, 7, 20]
    counts[1, 2] = 1
    beam = np.zeros((2, 128), np.uint32)
    beam[:, 0] = 1, 1
    prefix, remaining = pallas_final_bucket_choice(
        jnp.asarray(counts), jnp.array([0], jnp.uint32), jnp.asarray(beam),
        shift=7, interpret=True)
    assert int(prefix[0]) == 128
    np.testing.assert_array_equal(remaining[:, 0], [2, 0])
