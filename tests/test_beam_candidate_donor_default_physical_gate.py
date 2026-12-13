import pytest

from benchmarks import beam_candidate_donor_default_physical_gate as gate


def test_pressure_only_s5_period_rejects_100_and_accepts_1281_before_device_setup(
        tmp_path, monkeypatch):
    assert gate.RING_EPOCHS == 20
    assert gate.SHARD_COUNT == 64
    assert gate.S5_MAX_JOBS_WITHOUT_PERIODIC_UPDATE == 1280
    assert gate.resolve_pressure_only_s5_period(1281) == 1281
    with pytest.raises(ValueError, match="exceed.*1280"):
        gate.resolve_pressure_only_s5_period(100)

    def device_setup_must_not_run():
        pytest.fail("invalid S5 period reached TPU discovery/lowering")

    monkeypatch.setattr(gate.jax, "devices", device_setup_must_not_run)
    rejected_output = tmp_path / "rejected-period"
    with pytest.raises(ValueError, match="exceed.*1280"):
        gate.run_gate(rejected_output, s5_period=100)
    assert not rejected_output.exists()


def test_pressure_only_default_period_is_one_past_full_s4_schedule():
    assert gate.S5_PERIOD == 1281
