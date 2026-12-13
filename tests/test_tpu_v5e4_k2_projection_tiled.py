"""CPU-interpreter oracle checks for a diagnostic K2 projection variant."""
import itertools

import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table


@pytest.mark.parametrize('width,moves,radius', [(128, 2, 3), (256, 3, 2), (128, 5, 3)])
def test_tiled_projection_matches_independent_chain_oracle(width, moves, radius):
    from validation.tpu_v5e4_k2_projection_tiled import pallas_tiled_suffix_projection

    rng = np.random.default_rng(20261114 + width + moves)
    generators = np.stack([rng.permutation(width).astype(np.int32) for _ in range(moves)])
    table = prepare_k2_suffix_table(move_count=moves, radius=radius)
    expected = np.zeros((width, table.words.shape[1]), np.int32)
    suffix_id = 0
    for depth in range(radius + 1):
        for chain in itertools.product(range(moves), repeat=depth):
            state = np.arange(width, dtype=np.int32)
            for move in chain:
                state = state[generators[move]]
            expected[:, suffix_id] = state
            suffix_id += 1
    assert suffix_id == table.count
    got = pallas_tiled_suffix_projection(jnp.asarray(generators), jnp.asarray(table.words),
                                         count=table.count, interpret=True)
    np.testing.assert_array_equal(np.asarray(got), expected)


def test_tiled_projection_exposes_the_physical_probe_mode():
    from validation.tpu_v5e4_k2_probe import MODES, fixture, run_mode

    assert 'projection_tiled' in MODES
    inputs, expected = fixture('projection_tiled')
    actual = run_mode('projection_tiled', inputs, interpret=True)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(got), want)
