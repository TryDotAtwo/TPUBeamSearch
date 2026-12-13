"""Independent fixtures for rank-major selection at an equal-score cutoff."""
import numpy as np
import pytest
import json
from pathlib import Path

from validation import tpu_v5e4_fixed_depth as depth


def test_tied_cutoff_uses_owner_rank_then_unsigned_hash_order():
    # Hash keys are low-to-high uint32 words; tuple payload is
    # (score, parent, source/owner/move route, child).
    best = {
        (50, 0, 0, 0): (1, 17, 3 << 8, b'less'),
        (2, 0, 0, 0): (4, 80, 0 << 8, b'equal-first'),
        (1, 0, 0, 1): (4, 0, 0 << 8, b'equal-second'),
        (1, 0, 0, 0): (4, 0, 1 << 8, b'equal-other-rank'),
        (0, 0, 0, 0): (9, 0, 0 << 8, b'too-high'),
    }
    selected = depth.select_expected_winners(best, 3, allow_ties=True)
    assert [row[3] for row in selected] == [b'less', b'equal-first', b'equal-second']
    assert [row[0] for row in selected] == [1, 4, 4]
    with pytest.raises(AssertionError, match='distinct winner scores'):
        depth.select_expected_winners(best, 3, allow_ties=False)


def test_tied_fixture_cuts_a_winning_score_group_and_is_deterministic():
    args = depth.make_inputs(parent_capacity=128, parent_batch=16,
                             bank_capacity=128, beam_width=80, tied_winner_scores=True)
    first = depth.expected_winners(args, 16, allow_ties=True)
    second = depth.expected_winners(args, 16, allow_ties=True)
    assert first == second
    assert len(first) == 80
    assert {row[0] for row in first} == {0}
    assert np.all(np.asarray(args[5])[:, :4, 0, :32] == 0)
    with pytest.raises(AssertionError, match='distinct winner scores'):
        depth.expected_winners(args, 16)


def test_tie_capable_oracle_accepts_a_cutoff_that_does_not_split_a_tie():
    args = depth.make_inputs(parent_capacity=16, parent_batch=16,
                             bank_capacity=128, beam_width=32)
    selected, stats = depth.expected_winners(args, 16, allow_ties=True, return_stats=True)
    assert len(selected) == 32
    assert stats['equal_total'] == stats['equal_kept'] == 1
    expected = depth.expected_winners(args, 16)
    assert sorted(selected) == sorted(expected)
    with pytest.raises(AssertionError, match='fixture must cut'):
        depth.expected_winners(args, 16, allow_ties=True, require_cutoff_split=True)


def test_tied_oracle_matches_pinned_native_cuda_one_rank_fixture():
    receipt = Path(__file__).parent / 'fixtures/cuda_logical_union/df696b7_one_rank.json'
    cases = json.loads(receipt.read_text(encoding='utf-8'))['cases']
    case = next(item for item in cases if item['name'] == 'full_banks_cross_duplicates_tied_cutoff')
    # The capture executes a single owner rank. Preserve the original CUDA row
    # as payload while assigning owner zero for the rank-major host oracle.
    best = {tuple(row[:4]): (row[6], row[4] | row[5] << 32, 0, tuple(row))
            for row in case['cuda']['union']}
    selected = depth.select_expected_winners(best, case['beam'], allow_ties=True)
    assert [list(row[3]) for row in selected] == case['cuda']['selected']
