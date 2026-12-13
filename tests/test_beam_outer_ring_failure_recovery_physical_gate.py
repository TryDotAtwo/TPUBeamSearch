import numpy as np

from benchmarks import beam_stream_round_physical_gate as stream_gate
from benchmarks import beam_outer_ring_failure_recovery_physical_gate as gate


def test_overflow_fixture_ring_preserves_all_rank_candidate_bytes():
    _, overflow = stream_gate.build_pressure_cases()

    ring = gate._ring_from_case(overflow)

    np.testing.assert_array_equal(ring.batch.words, overflow.words)
    np.testing.assert_array_equal(ring.batch.payload, overflow.payload)
    np.testing.assert_array_equal(ring.batch.count, overflow.count)
    assert ring.batch.words.shape == (
        stream_gate.RANKS, 8, stream_gate.CANDIDATE_CAPACITY)
    assert ring.valid_mask.shape == (
        stream_gate.RANKS, 1, stream_gate.CANDIDATE_CAPACITY)
    np.testing.assert_array_equal(
        ring.live_count[:, 0, 0],
        np.full(stream_gate.RANKS, stream_gate.CANDIDATE_CAPACITY,
                np.uint32))
