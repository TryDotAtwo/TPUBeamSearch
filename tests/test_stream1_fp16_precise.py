"""Independent small cases for the FP16-preserving inference candidate."""
import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.stream1_architecture import (
    DenseWeights,
    ResidualWeights,
    Stream1Architecture,
    Stream1Weights,
)


def _cuda_stage_oracle(states, weights, *, state_len, classes):
    """Scalar first layer and NumPy matmuls with CUDA's FP16 boundaries."""
    rnd = lambda x: np.asarray(x, dtype=np.float16).astype(np.float32)
    relu = lambda x: np.where(x > np.float32(0), x, np.float32(0))

    def dense(value, layer):
        return rnd(value @ np.asarray(layer.weight, dtype=np.float32))

    inp = np.asarray(weights.input.weight, dtype=np.float32)
    initial = np.broadcast_to(np.asarray(weights.input.bias, dtype=np.float32),
                              (len(states), inp.shape[1])).copy()
    for pos in range(state_len):
        initial += inp[pos * classes + states[:, pos].astype(np.int32)]
    value = rnd(relu(initial))
    value = rnd(relu(dense(value, weights.hidden) + weights.hidden.bias))
    for block in weights.residuals:
        branch = rnd(relu(dense(value, block.first) + block.first.bias))
        value = rnd(relu((dense(branch, block.second) + value) + block.second.bias))
    return dense(value, weights.output) + weights.output.bias


def test_fp16_precise_tracks_scalar_and_residual_rounding_contract():
    from tpu_beam_search.stream1_fp16_precise import stream1_fp16_precise_logits

    rng = np.random.default_rng(20261115)
    arch = Stream1Architecture(STATE_LEN=4, STATE_STORAGE_LEN=128, NUM_CLASSES=5,
                               HIDDEN1=8, HIDDEN2=8, RESIDUAL_COUNT=2, MOVE_COUNT=3)

    def dense(rows, cols):
        weight = rng.normal(0, 0.2, (rows, cols)).astype(np.float16).astype(np.float32)
        bias = rng.normal(0, 0.2, (cols,)).astype(np.float16).astype(np.float32)
        return DenseWeights(weight, bias)

    weights = Stream1Weights(dense(20, 8), dense(8, 8),
        tuple(ResidualWeights(dense(8, 8), dense(8, 8)) for _ in range(2)), dense(8, 3))
    states = np.zeros((7, 128), np.uint8)
    states[:, :4] = rng.integers(0, 5, (7, 4), dtype=np.uint8)
    expected = _cuda_stage_oracle(states, weights, state_len=4, classes=5)
    actual = jax.jit(lambda s, w: stream1_fp16_precise_logits(s, w, arch))(
        jnp.asarray(states), jax.tree.map(jnp.asarray, weights))
    np.testing.assert_array_equal(np.asarray(actual), expected)


def test_fp16_precise_retains_weight_bits_lost_by_bf16():
    from tpu_beam_search.stream1_fp16_precise import stream1_fp16_precise_logits

    arch = Stream1Architecture(STATE_LEN=1, STATE_STORAGE_LEN=128, NUM_CLASSES=1,
                               HIDDEN1=1, HIDDEN2=1, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    layer = lambda w, b: DenseWeights(np.asarray([[w]], np.float32), np.asarray([b], np.float32))
    output = DenseWeights(np.ones((1, 2), np.float32), np.zeros(2, np.float32))
    weights = Stream1Weights(layer(1.00390625, 0), layer(1, 0), (), output)
    states = jnp.zeros((1, 128), jnp.uint8)
    result = stream1_fp16_precise_logits(states, jax.tree.map(jnp.asarray, weights), arch)
    np.testing.assert_array_equal(np.asarray(result), [[1.00390625, 1.00390625]])


def test_fp16_precise_relu_matches_cuda_after_intermediate_overflow():
    from tpu_beam_search.stream1_fp16_precise import stream1_fp16_precise_logits

    arch = Stream1Architecture(STATE_LEN=2, STATE_STORAGE_LEN=128, NUM_CLASSES=1,
                               HIDDEN1=1, HIDDEN2=1, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    # 65504 + 65504 rounds to FP16 infinity; the following dot multiplies
    # that infinity by zero, producing NaN. Native relu_device is x > 0 ? x : 0.
    weights = Stream1Weights(
        DenseWeights(np.full((2, 1), 65504, np.float32), np.zeros(1, np.float32)),
        DenseWeights(np.zeros((1, 1), np.float32), np.zeros(1, np.float32)), (),
        DenseWeights(np.ones((1, 2), np.float32), np.array([1, 2], np.float32)))
    states = jnp.zeros((1, 128), jnp.uint8)
    result = jax.jit(lambda s, w: stream1_fp16_precise_logits(s, w, arch))(
        states, jax.tree.map(jnp.asarray, weights))
    np.testing.assert_array_equal(np.asarray(result), [[1, 2]])
