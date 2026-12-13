"""Host-side contracts for the physical multi-shard pressure fixture."""
import copy

import numpy as np
import pytest


def test_admission_fixture_distinguishes_ab_union_from_bank_histograms():
    from validation.tpu_v5e4_multishard_pressure import admission_fixture, route_hash

    inputs, expected = admission_fixture(1024)
    state = inputs[0]
    assert state.a.shape == state.b.shape == (4, 2, 8, 1024)
    np.testing.assert_array_equal(state.controls[:, :, 2:4, 0], 1024)
    assert expected['union_count'] == 4 * 2 * 384
    assert expected['cross_bank_duplicates'] == 4 * 2 * 128
    assert expected['cutoff'] != expected['incorrect_physical_cutoff']
    for rank in range(4):
        for shard in range(2):
            for slot in (0, 71, 255, 511, 1023):
                assert route_hash(state.a[rank, shard, :, slot]) == (rank, shard)
                assert route_hash(state.b[rank, shard, :, slot]) == (rank, shard)
    assert sum(len(rows) for group in expected['arrivals'] for rows in group) == 4 * 128


def test_asymmetric_ties_fill_only_the_last_pair_and_keep_other_pairs_empty():
    from validation.tpu_v5e4_multishard_pressure import tie_fixture, route_hash

    inputs = tie_fixture(1024, rank=3, shard=1)
    state = inputs[0]
    assert np.count_nonzero(state.controls[:, :, 2:4, 0]) == 2
    np.testing.assert_array_equal(state.controls[3, 1, 2:4, 0], 1024)
    assert len(np.unique(np.r_[state.a[3, 1, 0], state.b[3, 1, 0]])) == 2048
    for bank in (state.a, state.b):
        assert np.all(bank[3, 1, 6] == 1)
        for slot in (0, 1023):
            assert route_hash(bank[3, 1, :, slot]) == (3, 1)
        assert np.all(bank[:3, :, 6] == 0xffffffff)
        assert np.all(bank[3, 0, 6] == 0xffffffff)


def test_checker_detects_wrong_cutoff_and_a_lost_resident():
    from validation.tpu_v5e4_multishard_pressure import admission_fixture, check_admission

    inputs, expected = admission_fixture(1024)
    state = copy.deepcopy(inputs[0])
    for bank in (state.a, state.b):
        bank.fill(0)
        bank[:, :, 6] = np.uint32(0xffffffff)
    state.controls.fill(0)
    state.hist_a.fill(0)
    state.hist_b.fill(0)
    for rank in range(4):
        for shard in range(2):
            for bank_no, bank in enumerate((state.a, state.b)):
                rows = expected['residents'][rank][shard][bank_no]
                if bank_no == 0:
                    rows = np.concatenate((rows, expected['arrivals'][rank][shard]))
                bank[rank, shard, :, :len(rows)] = rows.T
                state.controls[rank, shard, bank_no, 0] = len(rows)
                hist_no = int(state.hist_active[rank, 0, 2 * shard + bank_no])
                hist = (state.hist_a, state.hist_b)[hist_no]
                hist[rank, 2 * shard + bank_no] = np.bincount(rows[:, 6], minlength=384)
    state.epoch[:, 1, 0] = 1
    state.threshold_a[:, 0, 0] = expected['cutoff']
    state.threshold_a[:, 1, 0] = 1
    error = np.zeros((4, 1, 128), np.uint32)
    jobs = np.zeros((4, 2, 2, 128), np.uint32)
    check_admission(state, error, jobs, expected, 1024)

    damaged = copy.deepcopy(state)
    selected = int(damaged.threshold_active[0, 0, 0])
    (damaged.threshold_a, damaged.threshold_b)[selected][0, 0, 0] += 1
    with pytest.raises(AssertionError):
        check_admission(damaged, error, jobs, expected, 1024)

    damaged = copy.deepcopy(state)
    damaged.a[0, 0, 0, 0] ^= np.uint32(1)
    with pytest.raises(AssertionError):
        check_admission(damaged, error, jobs, expected, 1024)
