import numpy as np
from types import SimpleNamespace

from benchmarks.beam_one_depth_external_scorer_physical_gate import (
    _lane_zero_json,
    _ring_diagnostics_json,
)


def test_lane_zero_json_preserves_rank_and_shard_axes_only():
    controls = np.full((2, 3, 2, 128), 0xDEADBEEF, dtype=np.uint32)
    expected = np.arange(12, dtype=np.uint32).reshape((2, 3, 2))
    controls[..., 0] = expected

    assert _lane_zero_json(controls, "test controls") == expected.tolist()


def test_ring_diagnostics_sort_epochs_and_locate_fatal_s4_shard():
    producer_error = np.zeros((2, 2, 128), dtype=np.uint32)
    producer_error[1, 0, 0] = 1
    producer_error[1, 1, 0] = 17
    round_error = np.zeros((2, 1, 128), dtype=np.uint32)
    round_error[1, 0, 0] = 1
    controls = np.zeros((2, 3, 8, 128), dtype=np.uint32)
    controls[1, 2, 7, 0] = 1
    jobs = np.zeros((2, 3, 2, 128), dtype=np.uint32)
    jobs[1, 2, 0, 0] = 1
    pool = SimpleNamespace(diagnostics={
        5: {
            "producer_error": producer_error,
            "round_error": round_error,
            "stream_controls": controls,
            "s4_jobs": jobs,
        },
        1: {"producer_error": np.zeros((2, 2, 128), dtype=np.uint32)},
    })

    reports = _ring_diagnostics_json(pool)

    assert [entry["epoch"] for entry in reports] == [1, 5]
    assert reports[1]["producer_error"] == [[0, 0], [1, 17]]
    assert reports[1]["round_error"] == [[0], [1]]
    assert reports[1]["fatal_s4_shards"] == [[1, 2]]
    assert reports[1]["s4_jobs"][1][2] == [1, 0]
