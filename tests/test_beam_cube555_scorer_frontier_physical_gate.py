import numpy as np
import pytest

import benchmarks.beam_cube555_scorer_frontier_physical_gate as scorer_gate
from benchmarks.beam_cube555_scorer_frontier_physical_gate import (
    prepare_frontier_score_batch,
)


def test_prepare_frontier_score_batch_keeps_production_actions_and_exposes_inverse_sensitivity():
    states = np.asarray([[10, 11, 12], [20, 21, 22]], dtype=np.uint8)
    moves = np.asarray(
        [[0, 1, 2], [2, 1, 0], [1, 2, 0]], dtype=np.int32
    )
    route_packed = np.asarray([0x00010002, 0x00020001], dtype=np.uint32)
    inverse = np.asarray([1, 0, 2], dtype=np.int32)
    states_before = states.copy()

    score_inputs, production_valid, inverse_masked_valid = prepare_frontier_score_batch(
        states, route_packed, moves, inverse
    )

    np.testing.assert_array_equal(score_inputs, states)
    np.testing.assert_array_equal(
        production_valid,
        np.ones((2, 3), dtype=np.bool_),
    )
    np.testing.assert_array_equal(
        inverse_masked_valid,
        np.asarray([[True, True, False], [False, True, True]]),
    )
    np.testing.assert_array_equal(states, states_before)


def test_prepare_frontier_score_batch_rejects_route_with_unknown_move():
    with pytest.raises(ValueError, match="route contains an unknown move"):
        prepare_frontier_score_batch(
            np.asarray([[1, 2, 3]], dtype=np.uint8),
            np.asarray([0x00000103], dtype=np.uint32),
            np.asarray([[0, 1, 2], [1, 2, 0], [2, 0, 1]], dtype=np.int32),
            np.asarray([0, 1, 2], dtype=np.int32),
        )


def test_hash128_dedup_uses_min_score_then_earliest_valid_candidate():
    score_keys = np.asarray([5, 1, 0, 1, 2, 3], dtype=np.uint32)
    hashes = np.asarray(
        [
            [11, 0, 0, 0],
            [11, 0, 0, 0],
            [22, 0, 0, 0],
            [11, 0, 0, 0],
            [22, 0, 0, 0],
            [33, 0, 0, 0],
        ],
        dtype=np.uint32,
    )
    valid = np.asarray([True, True, False, True, True, True])

    winners = scorer_gate._hash128_min_score_winner_mask(
        score_keys, hashes, valid
    )

    np.testing.assert_array_equal(
        winners,
        np.asarray([False, True, False, False, True, True]),
    )

    candidate_keys = np.asarray([5, 4, 0, 0, 2, 3], dtype=np.uint32)
    identities = np.stack(
        (np.zeros(6, dtype=np.uint32), np.zeros(6, dtype=np.uint32),
         np.arange(6, dtype=np.uint32)),
        axis=1,
    )
    summary = scorer_gate._dedup_rank_summary(
        score_keys, candidate_keys, hashes, valid, identities, beam_count=2
    )
    assert summary["reference_unique_hash_count"] == 3
    assert summary["candidate_unique_hash_count"] == 3
    assert summary["same_hash_winner_count"] == 2
    assert summary["different_hash_winner_count"] == 1
    assert summary["top_k_identity_overlap_count"] == 1
    assert summary["reference_k_identity"] == [0, 0, 4]
    assert summary["candidate_k_identity"] == [0, 0, 4]


def test_first_ring_parser_preserves_live_slots_actions_keys_and_empty_ranks():
    words = np.zeros((4, 8, 5), dtype=np.uint32)
    words[0, :4, 0] = [11, 12, 13, 14]
    words[0, :4, 2] = [21, 22, 23, 24]
    words[0, 6, :] = [7, 8, 9, 10, 11]
    words[0, 7, 0] = 4
    words[0, 7, 2] = 2
    words[0, 4, 2] = 13
    words[0, 5, 2] = 1
    count = np.full((4, 1), 5, dtype=np.uint32)
    count[0, 0] = 4
    valid_mask = np.zeros((4, 1, 5), dtype=np.uint32)
    valid_mask[0, 0] = [1, 0, 1, 0, 1]

    rows, live_counts = scorer_gate._captured_first_ring_records(
        words, count, valid_mask
    )

    assert live_counts == [2, 0, 0, 0]
    assert rows == [
        {"source_rank": 0, "slot": 0, "hash128": [11, 12, 13, 14],
         "action_id": 4, "score_key": 7, "parent_idx": 0},
        {"source_rank": 0, "slot": 2, "hash128": [21, 22, 23, 24],
         "action_id": 2, "score_key": 9, "parent_idx": (1 << 32) + 13},
    ]


def test_first_ring_parser_rejects_mask_geometry_mismatch():
    words = np.zeros((4, 8, 5), dtype=np.uint32)
    count = np.zeros((4, 1), dtype=np.uint32)
    valid_mask = np.zeros((4, 1, 4), dtype=np.uint32)

    with pytest.raises(ValueError, match="valid_mask"):
        scorer_gate._captured_first_ring_records(words, count, valid_mask)


def test_first_ring_host_preflight_checks_hash_action_keys_and_empty_ranks(tmp_path):
    words = np.zeros((4, 8, 8), dtype=np.uint32)
    words[0, :4, 2] = [101, 102, 103, 104]
    words[0, :4, 6] = [201, 202, 203, 204]
    words[0, 6, 2] = 17
    words[0, 6, 6] = 29
    words[0, 7, 2] = 0
    words[0, 7, 6] = 1
    count = np.full((4, 1), 8, dtype=np.uint32)
    valid_mask = np.zeros((4, 1, 8), dtype=np.uint32)
    valid_mask[0, 0, [2, 6]] = 1
    path = tmp_path / "captured_ring.npz"
    np.savez_compressed(path, words=words, count=count, valid_mask=valid_mask)
    expected_hashes = np.asarray(
        [[101, 102, 103, 104], [201, 202, 203, 204]], dtype=np.uint32
    )

    preflight = scorer_gate._preflight_first_ring_npz(
        path, expected_hashes, move_count=2
    )

    assert preflight["rank_live_counts"] == [2, 0, 0, 0]
    assert preflight["empty_rank_ids"] == [1, 2, 3]
    assert preflight["candidate_count"] == 2
    assert preflight["unique_hash_count"] == 2
    assert preflight["action_order_exact"] is True
    assert [row["action_id"] for row in preflight["records"]] == [0, 1]
    assert [row["score_key"] for row in preflight["records"]] == [17, 29]
    assert preflight["npz_sha256"] == __import__("hashlib").sha256(
        path.read_bytes()
    ).hexdigest()


def test_production_scorer_batch_uses_fixed_rank_tiles_and_restores_parent_order():
    states = np.asarray([[10, 11], [20, 21], [30, 31]], dtype=np.uint8)
    rank_ids = np.asarray([1, 0, 1], dtype=np.uint32)
    rank_counts = np.asarray([1, 2, 0, 0], dtype=np.uint32)

    packed, packed_parent_ids, layout = scorer_gate._pack_production_scorer_batch(
        states, rank_ids, rank_counts, rows_per_rank=2
    )

    np.testing.assert_array_equal(
        packed,
        np.asarray(
            [[20, 21], [0, 0], [10, 11], [30, 31],
             [0, 0], [0, 0], [0, 0], [0, 0]],
            dtype=np.uint8,
        ),
    )
    np.testing.assert_array_equal(
        packed_parent_ids,
        np.asarray([1, -1, 0, 2, -1, -1, -1, -1], dtype=np.int64),
    )
    assert layout["rows_per_rank"] == 2
    assert layout["rank_live_counts"] == [1, 2, 0, 0]
    assert layout["padded_parent_rows"] == 5
