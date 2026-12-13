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


@pytest.mark.parametrize("rank_count,shard_count,bank_capacity,receive_capacity,resident_reserve", [
    (4, 64, 32768, 23040, 2048),
    (8, 32, 2097152, 53760, 2035712),
])
def test_capacity_plan_exact_local_incoming_reserve_boundary(
    rank_count, shard_count, bank_capacity, receive_capacity, resident_reserve,
):
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    exact = make_stream3_capacity_plan(
        rank_count=rank_count,
        shard_count=shard_count,
        candidate_capacity=8192,
        max_live_candidates=7680,
        receive_capacity=receive_capacity,
        bank_capacity=bank_capacity,
        resident_reserve=resident_reserve,
    )
    assert exact.required_capacity == 7680 + receive_capacity
    assert exact.free_after_reservation == resident_reserve
    assert exact.free_after_resident_reserve == 0

    with pytest.raises(ValueError, match="resident reserve"):
        make_stream3_capacity_plan(
            rank_count=rank_count,
            shard_count=shard_count,
            candidate_capacity=8192,
            max_live_candidates=7680,
            receive_capacity=receive_capacity,
            bank_capacity=bank_capacity,
            resident_reserve=resident_reserve + 1,
        )


@pytest.mark.parametrize(
    "bank_capacity,shard_count,resident_reserve,expected_slack,first_unsafe_ranks",
    [(131072, 64, 65536, 4096, 128), (1048576, 64, 918464, 68672, 16),
     (2097152, 32, 2035712, 0, 16)],
)
def test_deep_banks_keep_full_peer_credit_within_exact_histogram_bound(
    bank_capacity, shard_count, resident_reserve, expected_slack, first_unsafe_ranks,
):
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    # Keep the same 256-parent local and peer rings while varying bank/shards.
    geometry = dict(candidate_capacity=8192, max_live_candidates=256 * 30,
                    bank_capacity=bank_capacity, resident_reserve=resident_reserve,
                    shard_count=shard_count)
    plan = make_stream3_capacity_plan(rank_count=8, **geometry)
    assert plan.receive_capacity == 53760
    assert plan.free_after_resident_reserve == expected_slack

    near_limit = make_stream3_capacity_plan(rank_count=first_unsafe_ranks - 1,
                                           candidate_capacity=128, bank_capacity=bank_capacity,
                                           shard_count=shard_count)
    near_limit.validate_bank(bank_capacity)
    with pytest.raises(ValueError, match="signed32 exact histogram"):
        make_stream3_capacity_plan(rank_count=first_unsafe_ranks, candidate_capacity=128,
                                   bank_capacity=bank_capacity, shard_count=shard_count)


def test_bank_limit_is_largest_power_of_two_with_signed_two_sibling_prefix():
    from tpu_beam_search.beam_stream3_capacity import (
        MAX_BANK_CAPACITY, SIGNED_HISTOGRAM_LIMIT, make_stream3_capacity_plan,
    )

    assert MAX_BANK_CAPACITY == 1 << 29
    assert 2 * MAX_BANK_CAPACITY <= SIGNED_HISTOGRAM_LIMIT < 4 * MAX_BANK_CAPACITY
    make_stream3_capacity_plan(rank_count=1, shard_count=1,
                               candidate_capacity=128, bank_capacity=MAX_BANK_CAPACITY)
    with pytest.raises(ValueError, match="signed32 exact histogram"):
        make_stream3_capacity_plan(rank_count=1, shard_count=2,
                                   candidate_capacity=128, bank_capacity=MAX_BANK_CAPACITY)


def test_larger_bank_obeys_actual_rank_shard_limit():
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    make_stream3_capacity_plan(rank_count=8, shard_count=32,
                               candidate_capacity=128, bank_capacity=1 << 21)
    with pytest.raises(ValueError, match="signed32 exact histogram"):
        make_stream3_capacity_plan(rank_count=8, shard_count=64,
                                   candidate_capacity=128, bank_capacity=1 << 21)


def test_large_primitive_local_counter_limits_reject_shapes_before_allocating():
    from jax import ShapeDtypeStruct
    import jax.numpy as jnp
    from tpu_beam_search.beam_final_live_tiles import scan_final_live_tiles
    from tpu_beam_search.beam_final_locators import compact_final_locators
    from tpu_beam_search.beam_final_resident import pallas_final_resident_view
    from tpu_beam_search.beam_histogram_snapshot import (
        _compact_histogram_capacity, pallas_exact_bank_union_histogram,
    )
    from tpu_beam_search.beam_stream3_capacity import MAX_BANK_CAPACITY

    def shape(*dims):
        return ShapeDtypeStruct(dims, jnp.uint32)

    bank = MAX_BANK_CAPACITY
    active = shape(1, 128)
    # Three logical periodic prefixes still fit signed32; four do not.
    prefixes = shape(6, bank + 128)
    assert _compact_histogram_capacity(prefixes, prefixes, active, 128) == bank
    prefixes = shape(8, bank + 128)
    with pytest.raises(ValueError, match="periodic CDF can exceed signed32"):
        _compact_histogram_capacity(prefixes, prefixes, active, 128)

    banks, controls = shape(4, 8, bank), shape(4, 8, 128)
    with pytest.raises(ValueError, match="frozen resident count can exceed uint32"):
        pallas_final_resident_view(banks, banks, controls, active)
    with pytest.raises(ValueError, match="exact A/B histogram count can exceed uint32"):
        pallas_exact_bank_union_histogram(banks, banks, controls, bins=128)

    # The locator high bit tags addresses; it cannot encode that bit as data.
    banks, controls = shape(3, 8, bank), shape(3, 8, 128)
    with pytest.raises(ValueError, match="compact locator addresses exceed signed32"):
        compact_final_locators(banks, banks, controls, active, shape(1), bins=128)
    with pytest.raises(ValueError, match="final live tile prefixes can exceed uint32"):
        scan_final_live_tiles(shape(8, 4, bank), active, shape(1), interpret=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_live_candidates": 8193},
        {"receive_capacity": 3 * 8193},
        {"resident_reserve": -1},
        {"bank_capacity": 127},
        {"bank_capacity": 129},
        {"bank_capacity": (1 << 29) + 1},
        {"bank_capacity": 1 << 30},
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
