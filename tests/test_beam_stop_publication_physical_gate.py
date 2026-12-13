import numpy as np

from benchmarks import beam_stop_publication_physical_gate as gate


def test_stop_fixture_has_one_exact_direct_solution_on_rank_two():
    problem = gate._build_problem()

    assert problem.frontier.shape == (4, 8192, 16)
    assert problem.rank_counts == (8192, 8192, 8192, 8192)
    assert problem.ring_epochs == 64
    assert gate._cpu_solved_hits(problem, ring_index=0) == []
    assert gate._cpu_solved_hits(problem, ring_index=31) == []
    assert gate._cpu_solved_hits(problem, ring_index=32) == [(2, 4096, 0)]
    assert not np.array_equal(problem.central, np.roll(problem.central, 1))


def test_ready_threshold_fits_the_physical_bank_capacity():
    assert gate.CLEAN_READY_THRESHOLD <= gate.BANK_CAPACITY
