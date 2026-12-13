"""One fixed-score depth through candidate rounds, A/B union and history replay."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from test_beam_candidate_round import fixture
from tpu_beam_search.beam_candidate_round import make_candidate_round_call
from tpu_beam_search.beam_final_depth import make_final_depth_call
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states
from tpu_beam_search.beam_history import RankHistoryStore


def test_two_batches_reach_three_distinct_children_with_winning_parents():
    mesh = SimpleNamespace(size=1)
    state, args = fixture()
    neutral = args[-1]
    zero = jnp.zeros((1, 128), jnp.uint32)
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(3)
    generators = np.tile(np.arange(128, dtype=np.int32), (2, 1))
    generators[0, :5] = [0, 1, 2, 4, 3]
    generators[1, :5] = [1, 2, 0, 3, 4]
    central = np.zeros(128, np.uint8)
    central[:120] = np.arange(120) % 5
    parents = np.stack((central, central[generators[1]][generators[0]]))
    zobrist = np.random.default_rng(4388).integers(0, 1 << 32, (4, 128 * 5), np.uint32)
    zobrist[:, 120 * 5:] = 0
    call = jax.jit(make_candidate_round_call(
        mesh, bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
        stop_on_found=False, interpret=True))
    for parent, scores in enumerate(((7, 1), (0, 6))):
        keys = zero.at[0, :2].set(jnp.array(scores, jnp.uint32))
        state, _ = call(
            state, jnp.asarray(parents[parent:parent + 1]), jnp.asarray(generators),
            jnp.asarray(central), jnp.asarray(zobrist), jnp.array([1], jnp.uint32),
            keys, jnp.array([parent, 0], jnp.uint32), jnp.array([0], jnp.uint32),
            jnp.array([1], jnp.uint32), beam, jnp.array([1], jnp.uint32), neutral,
        )
        assert not np.asarray(state.error).any()
    streams = state.streams
    np.testing.assert_array_equal(streams.controls[0, :6, 0], [2, 2, 0, 0, 0, 0])
    active = int(streams.threshold_active[0, 0])
    threshold = (streams.threshold_a, streams.threshold_b)[active]
    np.testing.assert_array_equal(threshold[:, 0], [0xffffffff, 0])

    dst = FinalMaterializationState(
        jnp.zeros((128, 128), jnp.uint8), jnp.zeros((1, 5, 128), jnp.uint32),
        zero, jnp.zeros((2, 128), jnp.uint32), zero, jnp.zeros((2, 128), jnp.uint32), zero,
    )
    final = jax.jit(make_final_depth_call(mesh, state_len=120, move_count=2,
                                         bins=8, interpret=True))
    result, counts, _, _, response_error, history_error = final(
        streams.a, streams.b, streams.controls, threshold[0, :1], beam, state.error,
        jnp.asarray(parents), jnp.asarray(generators), dst,
    )
    assert not any(np.asarray(flag).any() for flag in (response_error, history_error, result.error))
    current = PublishedBeamDepth(0, (jnp.asarray(parents),), (2,), RankHistoryStore(world_size=1))
    published = commit_final_epoch_states(current, states_by_rank=(result,),
                                          target_counts=counts, move_count=2, interpret=True)
    assert published.depth == 1 and published.counts == (3,)
    # Parent 0/move 1 and parent 1/move 0 reach the same child. The second
    # route wins with score 0. Check the bytes (including padding) for every
    # published entry against an independent application of its move.
    expected = {(0, 0), (1, 0), (1, 1)}
    assert np.array_equal(parents[0][generators[1]], parents[1][generators[0]])
    entries = [published.history.read_entry(0, 0, i) for i in range(3)]
    assert {(e.parent_idx, e.route_packed) for e in entries} == expected
    for row, entry in zip(np.asarray(published.frontiers[0])[:3], entries, strict=True):
        np.testing.assert_array_equal(row, parents[entry.parent_idx][generators[entry.route_packed]])
