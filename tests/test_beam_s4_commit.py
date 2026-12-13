import importlib.util
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu


def test_large_s4_spans_preserve_legacy_choices_and_bound_dirty_sort():
    from tpu_beam_search.beam_s4_commit import (
        s4_batch_merge_widths, s4_sort_widths, switch_s4_sort_width,
    )

    def historical(capacity):
        span = min(capacity, 32768)
        return tuple(dict.fromkeys((*(max(128, span // divisor)
                                      for divisor in (32, 8, 4, 2, 1)), capacity)))

    for exponent in range(7, 21):
        capacity = 1 << exponent
        assert s4_sort_widths(capacity) == historical(capacity)
        expected_batch = tuple(width for width in historical(capacity)
                               if width <= min(16384, capacity // 2))[-2:]
        assert s4_batch_merge_widths(capacity) == expected_batch

    def branch(width, dirty_width):
        return lambda: jnp.asarray((width, dirty_width), jnp.uint32)

    # The real selector traces only scalar-pair branches, not resident arrays.
    for capacity, cases in (
        (1 << 20, ((32769, (1 << 20, 32768)),)),
        (1 << 21, (((1 << 20), (1 << 20, 32768)),
                   ((1 << 20) + 1, (1 << 21, 32768)))),
        (1 << 23, (((1 << 20), (1 << 20, 32768)),
                   ((1 << 20) + 1, (1 << 21, 32768)),
                   ((1 << 21) + 1, (1 << 22, 32768)),
                   ((1 << 22) + 1, (1 << 23, 32768)))),
    ):
        select = jax.jit(lambda count: switch_s4_sort_width(capacity, count, branch))
        for count, expected in cases:
            np.testing.assert_array_equal(select(jnp.asarray([count], jnp.uint32)), expected)
        assert s4_batch_merge_widths(capacity) == (8192, 16384)


def test_s4_commit_writes_records_and_inactive_hist_before_releasing_control():
    assert importlib.util.find_spec('tpu_beam_search.beam_s4_commit') is not None
    from tpu_beam_search.beam_s4_commit import pallas_commit_s4
    # Cover a full DMA window plus an aligned tail for both output planes.
    records_width, hist_width = 1024 + 128, 4096 + 128
    resident = np.full((8,records_width),99,np.uint32)
    records = np.arange(8*records_width,dtype=np.uint32).reshape(8,records_width)
    a = np.full((1,hist_width),11,np.uint32)
    b = np.full((1,hist_width),22,np.uint32)
    histogram = np.arange(hist_width,dtype=np.uint32)[None]
    ctrl = np.zeros((4,128),np.uint32)
    ctrl[:,0] = (128,32,1,0)
    count = np.zeros((1,128),np.uint32)
    count[0,0] = 120
    actual = pallas_commit_s4(*map(jnp.asarray,(resident,a,b,ctrl,records,histogram,count)),
        interpret=pltpu.InterpretParams(detect_races=True))
    ctrl[:,0] = (120,0,0,1)
    for got,want in zip(actual,(records,a,histogram,ctrl)):
        np.testing.assert_array_equal(got,want)


def test_bounded_s4_commit_clears_retired_records_through_the_partial_tile():
    from tpu_beam_search.beam_s4_commit import pallas_commit_s4

    expected = np.zeros((8, 2048), np.uint32)
    expected[6, :] = np.uint32(0xffffffff)
    expected[:, :5] = np.arange(8 * 5, dtype=np.uint32).reshape(8, 5) + 20
    resident = expected.copy()
    resident[:, :1025] = 55
    inactive = np.full((1, 128), 13, np.uint32)
    active = np.full((1, 128), 25, np.uint32)
    histogram = np.arange(128, dtype=np.uint32)[None]
    ctrl = np.zeros((4, 128), np.uint32)
    ctrl[:, 0] = [1000, 25, 1, 1]
    count = np.zeros((1, 128), np.uint32)
    count[0, 0] = 5
    actual = pallas_commit_s4(
        *map(jnp.asarray, (resident, inactive, active, ctrl, expected[:, :1152], histogram, count)),
        canonical_bank_tail=True, interpret=pltpu.InterpretParams(detect_races=True))
    ctrl[:, 0] = [5, 0, 0, 0]
    for got, want in zip(actual, (expected, histogram, active, ctrl), strict=True):
        np.testing.assert_array_equal(got, want)
