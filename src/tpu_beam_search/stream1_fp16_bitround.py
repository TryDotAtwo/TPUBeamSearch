"""Experimental binary16 bit-rounded multi-output MLP inference.

Weights must be FP16 values represented in float32, not BF16-rounded weights.
The TPU's high-precision FP32 dot may use multiple MXU passes. Its accumulated
results can still differ from CUDA CUTLASS, so target-device comparison is
required before this path is used for search.
"""
import jax
import jax.numpy as jnp

from .stream1_architecture import NormalizationKind
from .stream1_inference import _validate_shapes
from .fp16_rounding import round_fp16_to_float32


def stream1_fp16_precise_logits(states, weights, architecture):
    """Preserve native folded-BN FP16 weights and multi-output rounding stages."""
    if architecture.NORMALIZATION is not NormalizationKind.FOLDED_BATCH_NORM:
        raise ValueError('FP16-stage path requires folded batch normalization')
    if architecture.MOVE_COUNT < 2:
        raise ValueError('native scalar-output head uses a different contract')
    _validate_shapes(states, weights, architecture)
    if any(value.dtype != jnp.float32 for value in jax.tree.leaves(weights)):
        raise ValueError('weights must be original FP16 values represented in float32')

    def half_round(value):
        return round_fp16_to_float32(value)

    def relu(value):
        # CUDA's relu_device is x > 0 ? x : 0, including NaN and signed zero.
        return jnp.where(value > jnp.float32(0), value, jnp.float32(0))

    def add_position(position, acc):
        # The native input kernel starts from bias and accumulates positions in
        # order. Preserve that boundary instead of rounding the input to BF16.
        row = position * architecture.NUM_CLASSES + states[:, position].astype(jnp.int32)
        return acc + weights.input.weight[row]

    initial = jnp.broadcast_to(weights.input.bias, (states.shape[0], architecture.HIDDEN1))
    value = jax.lax.fori_loop(0, architecture.STATE_LEN, add_position, initial)
    value = half_round(relu(value))

    def matrix(x, layer):
        product = jnp.matmul(x, layer.weight, precision=jax.lax.Precision.HIGHEST,
                             preferred_element_type=jnp.float32)
        return half_round(product)

    value = half_round(relu(matrix(value, weights.hidden) + weights.hidden.bias))
    for block in weights.residuals:
        branch = half_round(relu(matrix(value, block.first) + block.first.bias))
        value = half_round(relu((matrix(branch, block.second) + value)
                                + block.second.bias))
    return matrix(value, weights.output) + weights.output.bias
