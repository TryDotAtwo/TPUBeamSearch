"""The four-rank physical fixture must reserve for all three remote ranks."""

import pytest

from validation.tpu_v5e4_fixed_depth import make_inputs


def test_four_rank_fixture_rejects_a_batch_that_cannot_fit_its_full_reserve():
    # Two moves * 20 parents generate 40 local records. Three peers may each
    # send 40 more, so a 128-record bank cannot safely admit the round.
    with pytest.raises(ValueError, match='geometry'):
        make_inputs(parent_capacity=20, parent_batch=20, bank_capacity=128, beam_width=80)

    # At 16 parents the full four-rank reserve fits exactly.
    values = make_inputs(parent_capacity=16, parent_batch=16, bank_capacity=128, beam_width=32)
    assert values[0].streams.a.shape == (4, 1, 8, 128)


def test_four_rank_fixture_materializes_a_beam_larger_than_one_tile_per_rank():
    values = make_inputs(parent_capacity=512, parent_batch=16, bank_capacity=1024, beam_width=1024)
    destination = values[-1]
    assert destination.frontier.shape == (4, 256, 128)
    assert destination.history.shape == (4, 2, 5, 128)
    assert destination.response_marks.shape == (4, 1, 256)
