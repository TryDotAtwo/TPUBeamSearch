"""Bounded BF16 MLP with CUDA CUTLASS's intermediate rounding boundaries.

Matmul implementation and accumulation order can still differ across TPU and
GPU. LayerNorm and transformer backends are outside this baseline. The optional
single-output head uses FP32 accumulation like the native scalar path; TPU
reduction order can still differ from CUDA.
"""
import jax
import jax.numpy as jnp

from .stream1_architecture import NormalizationKind
from .stream1_inference import _validate_shapes
from .stream1_pallas import pallas_dense_linear, pallas_folded_input_linear
from .stream1_reference import folded_input_linear


def stream1_cutlass_bf16_logits(states, weights, architecture, *, backend='pallas',
                                 interpret=False, bm=256, bk_input=128, bn_input=512,
                                 bk_hidden=256, bn_hidden=512, bk_residual=256,
                                 bn_residual=512, bk_output=512, bn_output=256,
                                 scalar_head=False):
    """Return FP32 logits before CUDA's score-key quantization."""
    if architecture.NORMALIZATION is not NormalizationKind.FOLDED_BATCH_NORM:
        raise ValueError('CUDA-stage MLP currently requires folded batch normalization')
    _validate_shapes(states, weights, architecture)
    if scalar_head and architecture.MOVE_COUNT != 1:
        raise ValueError('scalar head must have one model output')
    if any(x.dtype != jnp.bfloat16 for x in jax.tree.leaves(weights)):
        raise ValueError('CUDA-stage MLP currently requires BF16 weights')
    if backend == 'pallas':
        hidden = pallas_folded_input_linear(states, weights.input.weight, weights.input.bias,
            STATE_LEN=architecture.STATE_LEN, NUM_CLASSES=architecture.NUM_CLASSES,
            bm=bm, bk=bk_input, bn=bn_input, interpret=interpret)

        def matrix(x, layer, *, bk, bn):
            return pallas_dense_linear(x, layer.weight, jnp.zeros_like(layer.bias),
                                       bm=bm, bk=bk, bn=bn, interpret=interpret)
    elif backend == 'reference':
        hidden = folded_input_linear(states[:, :architecture.STATE_LEN],
            weights.input.weight, weights.input.bias, NUM_CLASSES=architecture.NUM_CLASSES)
        hidden = jnp.maximum(hidden, 0).astype(jnp.bfloat16)

        def matrix(x, layer, *, bk, bn):
            del bk, bn
            return (x.astype(jnp.float32) @ layer.weight.astype(jnp.float32)).astype(jnp.bfloat16)
    else:
        raise ValueError('model backend must be pallas or reference')

    hidden = matrix(hidden, weights.hidden, bk=bk_hidden, bn=bn_hidden)
    hidden = jnp.maximum(hidden.astype(jnp.float32) + weights.hidden.bias.astype(jnp.float32),
                         0).astype(jnp.bfloat16)
    for residual in weights.residuals:
        skip = hidden
        branch = matrix(hidden, residual.first, bk=bk_residual, bn=bn_residual)
        branch = jnp.maximum(branch.astype(jnp.float32) + residual.first.bias.astype(jnp.float32),
                             0).astype(jnp.bfloat16)
        branch = matrix(branch, residual.second, bk=bk_residual, bn=bn_residual)
        hidden = jnp.maximum((branch.astype(jnp.float32) + skip.astype(jnp.float32))
                             + residual.second.bias.astype(jnp.float32), 0).astype(jnp.bfloat16)
    if scalar_head:
        # The native one-output path accumulates the final head in FP32; unlike
        # the multi-output CUTLASS path it does not round the head to BF16.
        products = hidden.astype(jnp.float32) * weights.output.weight[:, 0].astype(jnp.float32)
        return (jnp.sum(products, axis=1, dtype=jnp.float32)[:, None]
                + weights.output.bias.astype(jnp.float32))
    output = matrix(hidden, weights.output, bk=bk_output, bn=bn_output)
    return output.astype(jnp.float32) + weights.output.bias.astype(jnp.float32)
