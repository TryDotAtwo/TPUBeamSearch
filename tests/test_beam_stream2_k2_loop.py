"""Independent checks for bounded-graph K2 scanning and tiled composition."""
import itertools

import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table
from test_beam_k1_neighborhood import inputs


@pytest.mark.parametrize('width,moves', [(128, 3), (256, 3), (128, 32)])
def test_tiled_immediate_composition_matches_numpy(width, moves):
    from tpu_beam_search.beam_stream2_k2_loop import pallas_compose_selected_suffix

    rng = np.random.default_rng(width + moves)
    generators = np.stack([rng.permutation(width).astype(np.int32) for _ in range(moves)])
    projection = rng.permutation(width).astype(np.int32)
    result = pallas_compose_selected_suffix(jnp.asarray(generators),
                                             jnp.asarray(projection[None, :]), interpret=True)
    np.testing.assert_array_equal(result, generators[:, projection])


@pytest.mark.parametrize('use_k1,parent_count,radius', [
    (False, 0, 2), (False, 3, 0), (False, 3, 2), (True, 3, 2),
    (False, 3, 3), (True, 3, 3)])
def test_loop_k2_matches_independent_first_hit_oracle(use_k1, parent_count, radius):
    from tpu_beam_search.beam_stream2_k2_loop import pallas_hash_k2_goal_loop

    central, generators, zobrist = inputs()
    parents = np.tile(central, (4, 1))
    parents[1, :3], parents[2, :3] = [0, 2, 1], [2, 2, 2]
    neighborhood = prepare_k1_neighborhood(central, generators, zobrist,
        state_len=3, radius=1, max_entries=3, bucket_count=4) if use_k1 else None
    table = jnp.asarray(neighborhood.table.words) if neighborhood else None
    suffixes = prepare_k2_suffix_table(move_count=2, radius=radius)

    hashes = np.zeros((4, 128), np.uint32)
    found_hash = hashes.copy()
    hit, valid, ids = (np.zeros((1, 128), np.uint32) for _ in range(3))

    def hash_state(state):
        return np.bitwise_xor.reduce(zobrist[:, np.arange(128) * 3 + state], axis=1)

    chains = [chain for depth in range(radius + 1)
              for chain in itertools.product(range(2), repeat=depth)]
    assert len(chains) == suffixes.count
    for parent in range(parent_count):
        for move in range(2):
            index = parent * 2 + move
            child = parents[parent, generators[move]]
            hashes[:, index] = found_hash[:, index] = hash_state(child)
            valid[0, index] = 1
            for suffix_id, chain in enumerate(chains):
                state = child
                for step in chain:
                    state = state[generators[step]]
                h = hash_state(state)
                found = (tuple(map(int, h)) in neighborhood.suffix_by_hash
                         if neighborhood else np.array_equal(state, central))
                if found:
                    found_hash[:, index], hit[0, index], ids[0, index] = h, 1, suffix_id
                    break

    result = pallas_hash_k2_goal_loop(*map(jnp.asarray, (parents, generators, central, zobrist)),
        jnp.array([parent_count], jnp.uint32), table, jnp.asarray(suffixes.words),
        bucket_count=4 if use_k1 else 0, suffix_count=suffixes.count, interpret=True)
    for actual, expected in zip(result, (hashes, hit, valid, found_hash, ids), strict=True):
        np.testing.assert_array_equal(actual, expected)
