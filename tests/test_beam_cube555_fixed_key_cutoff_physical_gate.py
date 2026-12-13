import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarks import beam_candidate_donor_default_physical_gate as donor
from benchmarks.beam_one_depth_external_scorer_physical_gate import (
    _hash_shard,
    _cpu_select_unique_final_records,
)
from benchmarks.beam_cube555_fixed_key_cutoff_physical_gate import (
    _assert_ab_records_by_owner_shard,
    _assert_cpu_cutoff_summary,
    _capture_published_frontier_history,
    _producer_has_error,
    _cpu_source_ring_oracle,
    pack_fixed_score_tiles,
)


def test_fixed_key_tiles_follow_source_rank_and_restore_local_parent_slots():
    score_keys = np.asarray([[10, 11], [20, 21], [30, 31]], dtype=np.uint32)
    rank_ids = np.asarray([1, 0, 1], dtype=np.uint32)
    rank_local_indices = np.asarray([0, 0, 1], dtype=np.uint32)
    rank_counts = np.asarray([1, 2, 0, 0], dtype=np.uint32)

    tiles = pack_fixed_score_tiles(
        score_keys,
        rank_ids,
        rank_local_indices,
        rank_counts,
        move_count=2,
        rows_per_rank=2,
    )

    np.testing.assert_array_equal(
        tiles,
        np.asarray(
            [[20, 21], [0xFFFFFFFF, 0xFFFFFFFF],
             [10, 11], [30, 31],
             [0xFFFFFFFF, 0xFFFFFFFF], [0xFFFFFFFF, 0xFFFFFFFF],
             [0xFFFFFFFF, 0xFFFFFFFF], [0xFFFFFFFF, 0xFFFFFFFF]],
            dtype=np.uint32,
        ),
    )


def test_source_ring_and_final_oracle_resolve_cross_rank_duplicates_and_cutoff_ties():
    def hash_for_owner(owner, start):
        for low in range(start, start + 1000):
            value = (low, 0, 0, 0)
            if donor._owner(value) == owner:
                return value
        raise AssertionError(f"could not find a hash owned by rank {owner}")

    hash_shared = hash_for_owner(3, 1)
    hash_equal_owner_0 = hash_for_owner(0, 2000)
    hash_equal_owner_1 = hash_for_owner(1, 4000)
    records = [
        {"hash128": hash_shared, "source_rank": 0, "parent_idx": 0,
         "move": 0, "candidate_id": 0, "score_key": 9},
        {"hash128": hash_shared, "source_rank": 0, "parent_idx": 1,
         "move": 1, "candidate_id": 3, "score_key": 5},
        {"hash128": hash_shared, "source_rank": 0, "parent_idx": 1,
         "move": 0, "candidate_id": 2, "score_key": 5},
        {"hash128": hash_shared, "source_rank": 1, "parent_idx": 0,
         "move": 0, "candidate_id": 0, "score_key": 4},
        {"hash128": hash_equal_owner_0, "source_rank": 1, "parent_idx": 0,
         "move": 1, "candidate_id": 1, "score_key": 7},
        {"hash128": hash_equal_owner_1, "source_rank": 2, "parent_idx": 0,
         "move": 0, "candidate_id": 0, "score_key": 7},
    ]

    oracle = _cpu_source_ring_oracle(records)
    winners = {
        (row["source_rank"], tuple(row["hash128"])): row
        for row in oracle["source_ring_winners"]
    }

    source_zero = winners[(0, hash_shared)]
    assert (source_zero["score_key"], source_zero["candidate_id"],
            source_zero["parent_idx"], source_zero["move"]) == (5, 2, 1, 0)
    assert winners[(1, hash_shared)]["score_key"] == 4
    assert len(oracle["source_ring_winners"]) == 4
    assert oracle["cross_source_duplicate_hash_count"] == 1
    assert oracle["distinct_hash_count_after_source_ring_dedup"] == 3

    selection = _cpu_select_unique_final_records(
        oracle["records_by_owner"], expected_total=2
    )
    assert selection["expected_threshold"] == 7
    assert selection["selected_below_threshold"] == 1
    assert selection["selected_at_threshold"] == 1
    selected = [record for rows in selection["by_destination"]
                for record, _ in rows]
    assert [record[:4] for record in selected] == [
        hash_shared, hash_equal_owner_0,
    ]
    assert [((record[7] >> 16) & 0xFF) for record in selected] == [1, 1]


@pytest.mark.parametrize("expected_total", [1, 2, 3])
def test_cpu_cutoff_summary_is_valid_for_non_1000_beams(expected_total):
    records = []
    start = 1
    for owner in range(4):
        for local in range(3):
            while True:
                hash_words = (start, 0, 0, 0)
                start += 1
                if donor._owner(hash_words) == owner:
                    break
            records.append({
                "hash128": hash_words,
                "source_rank": owner,
                "parent_idx": local,
                "move": 0,
                "candidate_id": local,
                "score_key": local,
            })
    oracle = _cpu_source_ring_oracle(records)
    selection = _cpu_select_unique_final_records(
        oracle["records_by_owner"], expected_total=expected_total)

    summary = _assert_cpu_cutoff_summary(selection, expected_total)

    assert summary["selected_records"] == expected_total
    assert sum(summary["destination_counts"]) == expected_total
    assert summary["selected_below_threshold"] + summary[
        "selected_at_threshold"] == expected_total


def test_device_publication_capture_persists_frontier_and_history_before_validation(
        tmp_path):
    class History:
        def read_entry(self, rank, layer, target):
            assert (rank, layer, target) == (0, 0, 0)
            return SimpleNamespace(parent_idx=17, route_packed=0x1234)

    published = SimpleNamespace(
        depth=1,
        counts=(1, 0),
        frontiers=(np.full((2, 160), 7, np.uint8),
                   np.full((2, 160), 9, np.uint8)),
        history=History(),
    )

    capture = _capture_published_frontier_history(
        published, tmp_path, prefix="fixture")

    with np.load(capture["artifact"], allow_pickle=False) as archive:
        assert int(archive["depth"][0]) == 1
        np.testing.assert_array_equal(archive["frontier_counts"], [1, 0])
        np.testing.assert_array_equal(archive["frontier_rank_ids"], [0])
        np.testing.assert_array_equal(archive["frontier_states"], np.full((1, 150), 7))
        np.testing.assert_array_equal(archive["history_parent_indices"], [17])
        np.testing.assert_array_equal(archive["history_route_packed"], [0x1234])
    assert capture["history_entries"] == 1


def test_fixed_key_tiles_reject_noncontiguous_local_parent_indices():
    with pytest.raises(ValueError, match="contiguous local parent indices"):
        pack_fixed_score_tiles(
            np.asarray([[1]], dtype=np.uint32),
            np.asarray([0], dtype=np.uint32),
            np.asarray([1], dtype=np.uint32),
            np.asarray([1, 0, 0, 0], dtype=np.uint32),
            move_count=1,
            rows_per_rank=1,
        )


def test_producer_error_check_ignores_first_error_no_error_sentinel():
    controls = np.zeros((4, 2, 128), dtype=np.uint32)
    controls[:, 1, 0] = np.uint32(0xFFFFFFFF)
    assert not _producer_has_error(controls)
    controls[2, 0, 0] = np.uint32(1)
    assert _producer_has_error(controls)


def test_ab_gate_rejects_off_cutoff_records_swapped_between_shards():
    def hash_for_pair(owner, shard, start):
        for low in range(start, start + 200000):
            value = (low, 0, 0, 0)
            if donor._owner(value) == owner and _hash_shard(value) == shard:
                return value
        raise AssertionError(f"no hash for owner/shard {owner}/{shard}")

    owner = 2
    shard_a, shard_b = 3, 19
    hash_a = hash_for_pair(owner, shard_a, 1)
    hash_b = hash_for_pair(owner, shard_b, 200001)
    record_a = (*hash_a, 12, 0, 9000, (owner << 8) | 4)
    record_b = (*hash_b, 28, 0, 9001, (owner << 8) | 9)
    expected = {
        (owner, shard_a): [record_a],
        (owner, shard_b): [record_b],
    }
    swapped = {
        (owner, shard_a): [record_b],
        (owner, shard_b): [record_a],
    }

    assert sorted(record for records in expected.values() for record in records) == sorted(
        record for records in swapped.values() for record in records
    )
    exact = _assert_ab_records_by_owner_shard(expected, expected)
    assert exact["record_count"] == 2
    assert exact["records_by_owner_shard"][owner][shard_a] == 1
    assert exact["records_by_owner_shard"][owner][shard_b] == 1
    with pytest.raises(AssertionError, match="Hash128 shard"):
        _assert_ab_records_by_owner_shard(swapped, expected)
