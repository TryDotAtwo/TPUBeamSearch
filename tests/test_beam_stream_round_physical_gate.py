from pathlib import Path

import jax.numpy as jnp
import numpy as np


def test_pressure_fixtures_fill_worst_case_reservation_and_separate_ab_cases():
    gate_path = (Path(__file__).parents[1] / 'benchmarks'
                 / 'beam_stream_round_physical_gate.py')
    assert gate_path.is_file(), 'physical Stream3 pressure gate is missing'

    from benchmarks.beam_stream_round_physical_gate import build_pressure_cases

    success, overflow = build_pressure_cases()

    assert success.metadata['ranks'] == 4
    assert success.metadata['bank_capacity'] == 8192
    assert success.metadata['candidate_capacity'] == 2048
    assert success.metadata['receive_capacity'] == 6144
    assert success.metadata['required'] == 8192
    assert success.words.shape == (4, 8, 2048)
    np.testing.assert_array_equal(success.count[:, 0], [2048] * 4)
    np.testing.assert_array_equal(success.state.controls[:, 0, :2, 0],
                                   np.full((4, 2), 8192, np.uint32))
    np.testing.assert_array_equal(success.state.a[:, 0, :4, :],
                                   success.state.b[:, 0, :4, :])
    np.testing.assert_array_equal(success.state.a[:, 0, 6, :],
                                   np.broadcast_to(np.arange(8192, dtype=np.uint32),
                                                   (4, 8192)))
    np.testing.assert_array_equal(success.state.b[:, 0, 6, :],
                                   np.broadcast_to(np.arange(8192, 16384, dtype=np.uint32),
                                                   (4, 8192)))

    from tpu_beam_search.beam_hash import pallas_route_hashes
    for rank_words in success.words:
        routed = pallas_route_hashes(jnp.asarray(rank_words[:4]),
                                     world_size=4, shard_count=1,
                                     interpret=True)
        np.testing.assert_array_equal(np.asarray(routed[0]),
                                      np.zeros((2048,), np.uint32))

    for key in ('ranks', 'bank_capacity', 'candidate_capacity',
                'receive_capacity', 'required', 'bins'):
        assert overflow.metadata[key] == success.metadata[key]
    assert success.metadata['scenario'] == 'success'
    assert overflow.metadata['scenario'] == 'overflow'
    assert overflow.metadata['beam_count'] == 65536
    np.testing.assert_array_equal(overflow.state.a[:, 0, 6, :], 0)
    np.testing.assert_array_equal(overflow.state.b[:, 0, 6, :], 0)
    for rank in range(4):
        hashes_a = {tuple(x) for x in overflow.state.a[rank, 0, :4, :].T}
        hashes_b = {tuple(x) for x in overflow.state.b[rank, 0, :4, :].T}
        assert hashes_a.isdisjoint(hashes_b)
