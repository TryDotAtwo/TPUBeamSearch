"""Exercise the asymmetric stress oracle against the sharded stream round."""

import pytest

from test_beam_v5e_pressure import pressure_executable
from validation.tpu_v5e_pressure_asymmetric import check_case, make_case, stress


@pytest.mark.parametrize('overloaded_rank', (0, 7))
def test_single_overloaded_rank_rejects_every_rank(pressure_executable, monkeypatch, overloaded_rank):
    # Use the existing eight-device test executable with a batch below its
    # 42-local/84-receive reservation, while keeping each sender nonempty.
    monkeypatch.setattr(stress, 'RANKS', 8)
    monkeypatch.setattr(stress, 'BATCH', 40)
    monkeypatch.setattr(stress, 'PER_OWNER', 5)
    inputs = make_case(128, overloaded_rank)
    before = inputs[0]
    state, error, jobs = pressure_executable(inputs)
    check_case(state, error, jobs, before, 128, overloaded_rank)
