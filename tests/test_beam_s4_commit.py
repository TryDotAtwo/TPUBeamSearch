import importlib.util
import numpy as np
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu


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
