"""Native two-stage LayerNorm MLP with explicitly rounded BF16 boundaries.

The input table is already folded by MultiGPU's exporter. CUDA and TPU may use
different accumulation and reduction orders; this is not a bit-parity claim.
"""
import jax
import jax.numpy as jnp

from .stream1_architecture import NativeLayerNormWeights, NormalizationKind
from .stream1_pallas import pallas_dense_linear, pallas_folded_input_linear
from .stream1_reference import folded_input_linear


def validate_native_layernorm_shapes(states, weights, architecture):
    a = architecture
    if not isinstance(weights, NativeLayerNormWeights) or a.NORMALIZATION is not NormalizationKind.LAYER_NORM:
        raise ValueError('native LayerNorm weights and architecture are required')
    if a.LAYER_NORM_EPSILON != 1e-5:
        raise ValueError('native LayerNorm requires epsilon 1e-5')
    if states.ndim != 2 or states.shape[1] != a.STATE_STORAGE_LEN:
        raise ValueError('native LayerNorm states have an invalid shape')
    layers = [('input', weights.input, a.STATE_LEN * a.NUM_CLASSES, a.HIDDEN1),
              ('hidden', weights.hidden, a.HIDDEN1, a.HIDDEN2)]
    if len(weights.residuals) != a.RESIDUAL_COUNT:
        raise ValueError('native LayerNorm residual count mismatch')
    for index, block in enumerate(weights.residuals):
        layers.extend([(f'residual {index} first', block.first, a.HIDDEN2, a.HIDDEN2),
                       (f'residual {index} second', block.second, a.HIDDEN2, a.HIDDEN2)])
    for name, layer, rows, cols in layers:
        if (layer.dense.weight.shape != (rows, cols) or layer.dense.bias.shape != (cols,)
                or layer.normalization.scale.shape != (cols,)
                or layer.normalization.bias.shape != (cols,)):
            raise ValueError(f'native LayerNorm {name} shape mismatch')
    if (weights.output.weight.shape != (a.HIDDEN2, a.MOVE_COUNT)
            or weights.output.bias.shape != (a.MOVE_COUNT,)):
        raise ValueError('native LayerNorm output shape mismatch')
    if any(value.dtype != jnp.bfloat16 for value in jax.tree.leaves(weights)):
        raise ValueError('native LayerNorm requires BF16 weights')


def _bias_layernorm_relu(matrix, layer, epsilon, *, residual=None):
    # CUDA adds bias after the rounded GEMM/input table and computes statistics,
    # affine and residual addition in FP32 before the final BF16 store.
    values = matrix.astype(jnp.float32) + layer.dense.bias.astype(jnp.float32)
    mean = jnp.mean(values, axis=1, keepdims=True, dtype=jnp.float32)
    centered = values - mean
    variance = jnp.mean(centered * centered, axis=1, keepdims=True, dtype=jnp.float32)
    output = (centered * jax.lax.rsqrt(variance + jnp.float32(epsilon))
              * layer.normalization.scale.astype(jnp.float32)
              + layer.normalization.bias.astype(jnp.float32))
    if residual is not None:
        output = output + residual.astype(jnp.float32)
    return jnp.maximum(output, jnp.float32(0)).astype(jnp.bfloat16)


def native_layernorm_logits(states, weights, architecture, *, backend='pallas', interpret=False,
                            bm=256, bk_input=128, bn_input=512, bk_hidden=256, bn_hidden=512,
                            bk_residual=256, bn_residual=512, bk_output=512, bn_output=256,
                            scalar_head=False):
    """Return FP32 logits before the native scalar offset and quantization."""
    validate_native_layernorm_shapes(states, weights, architecture)
    if scalar_head and architecture.MOVE_COUNT != 1:
        raise ValueError('scalar head must have one model output')
    if backend == 'pallas':
        hidden = pallas_folded_input_linear(states, weights.input.dense.weight,
            jnp.zeros_like(weights.input.dense.bias), STATE_LEN=architecture.STATE_LEN,
            NUM_CLASSES=architecture.NUM_CLASSES, bm=bm, bk=bk_input, bn=bn_input,
            relu=False, interpret=interpret)
        def matrix(values, layer, *, bk, bn):
            return pallas_dense_linear(values, layer.weight, jnp.zeros_like(layer.bias),
                                       bm=bm, bk=bk, bn=bn, relu=False, interpret=interpret)
    elif backend == 'reference':
        hidden = folded_input_linear(states[:, :architecture.STATE_LEN], jnp.asarray(weights.input.dense.weight),
            jnp.zeros_like(weights.input.dense.bias), NUM_CLASSES=architecture.NUM_CLASSES).astype(jnp.bfloat16)
        def matrix(values, layer, *, bk, bn):
            del bk, bn
            return (values.astype(jnp.float32) @ layer.weight.astype(jnp.float32)).astype(jnp.bfloat16)
    else:
        raise ValueError('model backend must be pallas or reference')
    hidden = _bias_layernorm_relu(hidden, weights.input, architecture.LAYER_NORM_EPSILON)
    hidden = matrix(hidden, weights.hidden.dense, bk=bk_hidden, bn=bn_hidden)
    hidden = _bias_layernorm_relu(hidden, weights.hidden, architecture.LAYER_NORM_EPSILON)
    for block in weights.residuals:
        branch = matrix(hidden, block.first.dense, bk=bk_residual, bn=bn_residual)
        branch = _bias_layernorm_relu(branch, block.first, architecture.LAYER_NORM_EPSILON)
        branch = matrix(branch, block.second.dense, bk=bk_residual, bn=bn_residual)
        hidden = _bias_layernorm_relu(branch, block.second, architecture.LAYER_NORM_EPSILON, residual=hidden)
    if scalar_head:
        products = hidden.astype(jnp.float32) * weights.output.weight[:, 0].astype(jnp.float32)
        return jnp.sum(products, axis=1, dtype=jnp.float32)[:, None] + weights.output.bias.astype(jnp.float32)
    return (matrix(hidden, weights.output, bk=bk_output, bn=bn_output).astype(jnp.float32)
            + weights.output.bias.astype(jnp.float32))
