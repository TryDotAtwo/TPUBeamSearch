import pytest


def test_capacity_plan_separates_padded_live_receive_and_resident_limits():
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    plan = make_stream3_capacity_plan(
        rank_count=4,
        candidate_capacity=8192,
        max_live_candidates=256 * 30,
        bank_capacity=32768,
        resident_reserve=1000,
    )
    assert plan.candidate_capacity == 8192
    assert plan.max_live_candidates == 7680
    assert plan.receive_capacity == 3 * 7680
    assert plan.required_capacity == 4 * 7680
    assert plan.free_after_reservation == 2048
    assert plan.free_after_resident_reserve == 1048
    plan.validate_bank(32768)


def test_capacity_plan_rejects_padded_full_bank_reserve_with_resident_headroom():
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    with pytest.raises(ValueError, match="resident reserve"):
        make_stream3_capacity_plan(
            rank_count=4,
            candidate_capacity=8192,
            max_live_candidates=8192,
            receive_capacity=3 * 8192,
            bank_capacity=32768,
            resident_reserve=1000,
        )


def test_capacity_plan_exact_local_incoming_reserve_boundary():
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    exact = make_stream3_capacity_plan(
        rank_count=4,
        candidate_capacity=8192,
        max_live_candidates=7680,
        receive_capacity=23040,
        bank_capacity=32768,
        resident_reserve=2048,
    )
    assert exact.required_capacity == 30720
    assert exact.free_after_reservation == 2048
    assert exact.free_after_resident_reserve == 0

    with pytest.raises(ValueError, match="resident reserve"):
        make_stream3_capacity_plan(
            rank_count=4,
            candidate_capacity=8192,
            max_live_candidates=7680,
            receive_capacity=23040,
            bank_capacity=32768,
            resident_reserve=2049,
        )


@pytest.mark.parametrize(
    "bank_capacity,resident_reserve,expected_slack,first_unsafe_ranks",
    [(131072, 65536, 4096, 128), (1048576, 918464, 68672, 16)],
)
def test_deep_banks_keep_full_peer_credit_within_exact_histogram_bound(
    bank_capacity, resident_reserve, expected_slack, first_unsafe_ranks,
):
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    # Keep the 256-parent local and peer rings for both S64 bank tiers.
    geometry = dict(candidate_capacity=8192, max_live_candidates=256 * 30,
                    bank_capacity=bank_capacity, resident_reserve=resident_reserve)
    plan = make_stream3_capacity_plan(rank_count=8, **geometry)
    assert plan.receive_capacity == 53760
    assert plan.free_after_resident_reserve == expected_slack

    near_limit = make_stream3_capacity_plan(rank_count=first_unsafe_ranks - 1,
                                           candidate_capacity=128, bank_capacity=bank_capacity)
    near_limit.validate_bank(bank_capacity)
    with pytest.raises(ValueError, match="signed32 exact histogram"):
        make_stream3_capacity_plan(rank_count=first_unsafe_ranks, candidate_capacity=128,
                                   bank_capacity=bank_capacity)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_live_candidates": 8193},
        {"receive_capacity": 3 * 8193},
        {"resident_reserve": -1},
    ],
)
def test_capacity_plan_rejects_inconsistent_session_geometry(kwargs):
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    base = dict(
        rank_count=4,
        candidate_capacity=8192,
        max_live_candidates=7680,
        bank_capacity=32768,
        resident_reserve=1000,
    )
    base.update(kwargs)
    with pytest.raises(ValueError):
        make_stream3_capacity_plan(**base)
