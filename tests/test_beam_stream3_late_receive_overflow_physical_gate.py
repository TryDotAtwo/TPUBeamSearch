import numpy as np

from benchmarks import beam_stream3_late_receive_overflow_physical_gate as gate


def test_large_fixture_hits_aggregate_cap_boundary_with_empty_receivers():
    exact, one_spare, overflow = gate.build_cases()
    expected_counts = ([2048, 2048, 2048, 2047],
                       [2048, 2048, 2048, 2046],
                       [2048, 2048, 2048, 2048])
    expected_remote = (6143, 6142, 6144)

    for case, counts, remote_total in zip(
            (exact, one_spare, overflow), expected_counts, expected_remote,
            strict=True):
        np.testing.assert_array_equal(case.count[:, 0], counts)
        for source_rank in range(gate.RANKS):
            hashes, _, _, _ = gate.unpack_candidates(
                case.words[source_rank], count=int(case.count[source_rank, 0]))
            assert all(gate.stream_gate._owner(value, gate.RANKS) == 0
                       for value in hashes)
        assert int(case.count[0, 0]) == 2048  # nonempty owner-local append
        assert int(case.count[1:, 0].sum()) == remote_total
        assert case.metadata['expected_remote_to_rank0'] == remote_total

    assert exact.metadata['scenario'] == 'receive_limit_exact'
    assert one_spare.metadata['scenario'] == 'receive_limit_plus_one'
    assert overflow.metadata['scenario'] == 'receive_limit_minus_one'
