import numpy as np

from benchmarks import beam_candidate_outer_ring_physical_gate as gate


def test_skewed_fixture_keeps_empty_rank_empty_and_routes_incoming_records():
    rank_counts = (0, 2401, 2401, 2401)

    problem = gate._build_problem(rank_counts=rank_counts)

    assert problem.rank_counts == rank_counts
    assert not problem.frontier[0].any()
    assert problem.frontier[1, :2401, :120].any()
    assert not problem.frontier[1, 2401:, :].any()

    expected_ring = gate._expected_ring(problem, epoch=0)
    assert expected_ring['live_count'][0, 0, 0] == 0
    assert not expected_ring['valid_mask'][0].any()
    assert expected_ring['live_count'][1, 0, 0] == 128 * 30
    diagnostics = gate._expected_ring_diagnostics(problem, epoch=0)
    assert diagnostics['expected_unique_hashes_per_rank'] == [0, 3810, 3810, 3810]
    assert diagnostics['duplicate_hashes_shared_across_slots_per_rank'] == [
        0, 30, 30, 30]
    assert gate._expected_gate_threshold(problem) == 2401 + 128
    assert gate._expected_gate_final_record_count(problem) == 3840

    incoming = gate._incoming_capacity_oracle(problem, epochs=(0,))
    assert incoming['max_incoming'] <= gate.RECEIVE_CAPACITY
    assert incoming['per_ring'][0]['incoming_by_rank'][0] > 0
