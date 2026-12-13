import jax.numpy as jnp
import numpy as np

from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights
from tpu_beam_search.stream1_cutlass_bf16 import stream1_cutlass_bf16_logits
from validation.cpu_native_precision_drift import reachable_states, simulated_scores, summarize


def test_bf16_cpu_simulation_matches_independent_jax_reference():
    # Binary-exact values make accumulation-order differences immaterial here.
    rng = np.random.default_rng(123)
    array = lambda shape: (rng.integers(-4, 5, size=shape) / 8).astype(np.float16)
    dense = lambda rows, cols: (array((rows, cols)), array((cols,)))
    weights = (dense(12, 8), dense(8, 4), ((dense(4, 4), dense(4, 4)),), dense(4, 3))
    states = np.array([[0, 1, 2], [2, 3, 0], [3, 0, 1]], np.uint8)
    actual = simulated_scores(states, weights, classes=4, precision='bf16')
    jax_dense = lambda d: DenseWeights(*(jnp.asarray(x, dtype=jnp.bfloat16) for x in d))
    from tpu_beam_search.stream1_architecture import ResidualWeights
    inp, hidden, residuals, output = weights
    model = Stream1Weights(jax_dense(inp), jax_dense(hidden),
        tuple(ResidualWeights(jax_dense(first), jax_dense(second)) for first, second in residuals),
        jax_dense(output))
    arch = Stream1Architecture(STATE_LEN=3, STATE_STORAGE_LEN=3, NUM_CLASSES=4,
        HIDDEN1=8, HIDDEN2=4, RESIDUAL_COUNT=1, MOVE_COUNT=3)
    expected = stream1_cutlass_bf16_logits(jnp.asarray(states), model, arch, backend='reference')
    np.testing.assert_array_equal(actual, np.asarray(expected))


def test_reachable_states_replay_and_cutoff_ties_are_reported():
    center = np.arange(3, dtype=np.uint8)
    generators = np.array([[1, 2, 0], [2, 0, 1]], dtype=np.int32)
    states, paths, lengths = reachable_states(center, generators, count=2, seed=4, lengths=(1, 2))
    assert len({state.tobytes() for state in states}) == 2
    for state, path, length in zip(states, paths, lengths):
        replay = center.copy()
        for move in path[:length]:
            replay = replay[generators[move]]
        np.testing.assert_array_equal(replay, state)
    fp16 = np.array([[1.0, 1.0], [2.0, 3.0]], np.float32)
    bf16 = np.array([[1.0, 2.0], [1.0, 3.0]], np.float32)
    _, _, report = summarize(fp16, bf16, [2])
    assert report['key_mismatches'] == 2
    assert report['global_top_k'][0]['stable_index_top_k_overlap'] == 1
    assert report['global_top_k'][0]['fp16_equal_cutoff'] == 2
    assert report['global_top_k'][0]['bf16_equal_cutoff'] == 2
