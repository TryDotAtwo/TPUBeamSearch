"""Check S2 admission before testing the real collective on physical TPU."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beam_pressure_fixture import empty_round_inputs
from test_beam_fixed_score_depth import fixed_score_inputs
from tpu_beam_search.beam_candidate_round import CandidateRoundState


@pytest.mark.parametrize('fault', ['none', 'invalid_first_slot', 'invalid_second_slot', 'prior_error'])
def test_independent_slots_keep_the_same_visible_result_and_refusal(monkeypatch, fault):
    import tpu_beam_search.beam_ring_candidate as module

    # Retain the real Pallas S2; substitute only the distributed collectives so
    # this narrow admission/rollback test is practical on a CPU interpreter.
    def ring_factory(*args, **kwargs):
        def ring(streams, words, counts, slot_errors, beam, force, neutral):
            denied = jnp.any(slot_errors != 0)
            visible = jnp.where(denied, jnp.zeros_like(words), words)
            error = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(denied.astype(jnp.uint32))
            return streams, error, visible
        return ring

    def solved_factory(*args, **kwargs):
        def solved(arena, control, batch, depth, prior):
            failed = jnp.maximum(prior[0, 0], batch.error[0, 0])
            hits = jnp.where(failed == 0, jnp.sum(batch.found), jnp.uint32(0))
            control = control.at[0, 0].add(hits)
            error = prior.at[0, 0].set(failed)
            return arena, control, error, jnp.zeros((1, 128), jnp.uint32)
        return solved

    monkeypatch.setattr(module, 'make_ring_stream_round_call', ring_factory)
    monkeypatch.setattr(module, 'make_solved_batch_service', solved_factory)
    streams, _, _, _, beam, force, _ = empty_round_inputs(2, beam_size=16)
    streams = jax.tree.map(lambda x: jnp.asarray(x[0]), streams)
    state = CandidateRoundState(streams, jnp.zeros((10, 128), jnp.uint32),
        jnp.zeros((4, 128), jnp.uint32), jnp.zeros((1, 128), jnp.uint32),
        jnp.zeros((1, 128), jnp.uint32))
    if fault == 'prior_error':
        state = state._replace(error=state.error.at[0, 0].set(1))
    fixed = fixed_score_inputs()
    central, generators, zobrist = (jnp.asarray(x) for x in (fixed[3], fixed[2], fixed[4]))
    parent = central[generators[0]]
    parents = jnp.stack([parent[None], parent[None]])
    counts = jnp.zeros((1, 128), jnp.uint32).at[0, :2].set(
        jnp.array([2 if fault == 'invalid_first_slot' else 1,
                   2 if fault == 'invalid_second_slot' else 1], jnp.uint32))
    scores = jnp.zeros((2, 1, 128), jnp.uint32)
    bases = jnp.array([[0, 0], [1, 0]], jnp.uint32)
    neutral = jnp.zeros((8, 256), jnp.uint32).at[6].set(jnp.uint32(0xffffffff))
    args = (state, parents, generators, central, zobrist, counts, scores, bases,
            jnp.ones((1,), jnp.uint32), jnp.asarray(beam[0]), jnp.asarray(force[0]), neutral)

    def run(independent):
        call = module.make_ring_candidate_round_call(SimpleNamespace(size=2), parent_batch=1,
            move_count=2, slot_count=2, bins=259, period=2, clean_ready_threshold=128,
            dirty_trigger=129, recv_slot_capacity=4, stop_on_found=True, interpret=True,
            experimental_independent_s2=independent)
        return jax.device_get(call(*args))

    serial, independent = run(False), run(True)
    for expected, actual in zip(jax.tree.leaves(serial), jax.tree.leaves(independent), strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert bool(independent[0].error[0, 0]) == (fault != 'none')
