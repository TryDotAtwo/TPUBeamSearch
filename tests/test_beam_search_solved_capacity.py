import numpy as np
import pytest


def test_default_solved_capacity_matches_multigpu_per_rank():
    import inspect
    from tpu_beam_search.beam_search_api import _empty_depth_inputs, search_model_frontiers

    assert inspect.signature(search_model_frontiers).parameters['solved_capacity'].default == 1024
    parents = np.zeros((4, 4, 128), np.uint8)
    counts = np.zeros(4, np.uint32)
    generators = np.zeros((2, 128), np.uint8)
    goal = np.zeros(128, np.uint8)
    zobrist = np.zeros((4, 256), np.uint32)
    candidates = _empty_depth_inputs(parents, counts, generators, goal, zobrist,
        bank_capacity=128, beam_width=4, depth=1, bins=128)[0]
    assert candidates.solved.shape == (4, 10, 1024)


def empty_inputs(solved_capacity):
    from tpu_beam_search.beam_search_api import _empty_depth_inputs

    parents = np.zeros((4, 4, 128), np.uint8)
    counts = np.array([1, 0, 0, 0], np.uint32)
    generators = np.arange(128, dtype=np.int32)[None, :]
    goal = np.zeros(128, np.uint8)
    zobrist = np.zeros((4, 256), np.uint32)
    return _empty_depth_inputs(parents, counts, generators, goal, zobrist,
                               bank_capacity=128, beam_width=4, depth=1,
                               bins=128, solved_capacity=solved_capacity)


def test_depth_allocates_independent_solved_capacity_per_rank():
    candidates = empty_inputs(512)[0]
    assert candidates.solved.shape == (4, 10, 512)
    assert candidates.solved_control.shape == (4, 4, 128)


@pytest.mark.parametrize('capacity', [0, 1, 127, 129, 4097, True, 256.0])
def test_depth_rejects_invalid_solved_capacity(capacity):
    with pytest.raises(ValueError, match='solved capacity'):
        empty_inputs(capacity)


def test_solved_collector_keeps_three_tiles_and_signals_overflow():
    import jax.numpy as jnp
    from tpu_beam_search.beam_solved_collect import pallas_collect_solved

    arena = jnp.zeros((10, 384), jnp.uint32)
    control = jnp.zeros((4, 128), jnp.uint32)
    found = jnp.ones((1, 128), jnp.uint32)
    for batch in range(3):
        records = jnp.asarray(np.arange(1280, dtype=np.uint32).reshape(10, 128) + batch * 2000)
        arena, control = pallas_collect_solved(arena, control, records, found,
                                               stop_on_found=False, interpret=True)
    expected = np.concatenate([np.arange(1280, dtype=np.uint32).reshape(10, 128) + batch * 2000
                               for batch in range(3)], axis=1)
    np.testing.assert_array_equal(np.asarray(arena), expected)
    np.testing.assert_array_equal(np.asarray(control)[:, 0], [384, 0, 1, 0])
    old = np.asarray(arena).copy()
    arena, control = pallas_collect_solved(arena, control, records, found,
                                           stop_on_found=False, interpret=True)
    np.testing.assert_array_equal(np.asarray(arena), old)
    np.testing.assert_array_equal(np.asarray(control)[:, 0], [512, 1, 1, 0])
