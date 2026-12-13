import numpy as np


def test_epoch_probe_covers_every_requester_and_carries_expected_state():
    from benchmarks.beam_s5_epoch_probe import fixtures
    initial,steps = fixtures()
    assert len(steps) == 20
    hist_a, hist_b, versions = initial[:3]
    selected = np.where((versions[:, 0, :2, None] & 1) == 0, hist_a, hist_b)
    cdfs = np.cumsum(selected, axis=2, dtype=np.uint64)
    safe = np.max(cdfs, axis=1).sum(axis=0)
    additive = cdfs.sum(axis=(0, 1))
    # The obsolete physical sum would publish 2, removing the third key at 5.
    assert np.flatnonzero(additive >= 3)[0] == 2
    assert np.flatnonzero(safe >= 3)[0] == 5
    updates = 0
    for index,(force,expected) in enumerate(steps):
        phase = index%10
        updates += int(phase != 0)
        np.testing.assert_array_equal(expected[3][:,1,0],updates)
        np.testing.assert_array_equal(expected[2][:,0,0],updates%2)
        assert np.count_nonzero(force) == (0 if phase == 0 else 8 if phase == 9 else 1)
        if 1 <= phase <= 8:
            assert force[phase-1,0] == 1
        if phase:
            np.testing.assert_array_equal(expected[updates % 2][:, 0, 0], 5)


def test_three_rank_s5_publishes_safe_cutoff_when_an_empty_rank_requests_it():
    import jax
    import pytest
    from jax.experimental.pallas import tpu as pltpu
    from benchmarks.beam_s5_epoch_probe import fixtures
    from tpu_beam_search.beam_s5_epoch import make_s5_epoch_call

    devices = jax.devices("cpu")
    if len(devices) < 3:
        pytest.skip("set JAX_NUM_CPU_DEVICES=3 for the distributed Mosaic interpreter")
    mesh = jax.sharding.Mesh(np.asarray(devices[:3]), ("core",))
    part = jax.sharding.PartitionSpec("core")
    epoch = make_s5_epoch_call(mesh, bins=128, period=3, explicit_hbm_output=True,
                               interpret=pltpu.InterpretParams(detect_races=True))

    def local(*args):
        return tuple(x[None] for x in epoch(*(x[0] for x in args)))

    run = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 9,
                                out_specs=(part,) * 4, check_vma=False))
    initial, _ = fixtures()
    # Ranks 2 and 5 from the physical fixture carry all the data. Rank 0 is
    # empty and is the only requester. All participants must publish score 5.
    inputs = [value[[0, 2, 5]] for value in initial]
    force = np.array([[1], [0], [0]], dtype=np.uint32)
    _, published, active, state = run(*inputs, force)
    np.testing.assert_array_equal(published[:, :, 0], [[5, 1]] * 3)
    np.testing.assert_array_equal(active[:, 0, 0], [1] * 3)
    np.testing.assert_array_equal(state[:, 1, 0], [1] * 3)
