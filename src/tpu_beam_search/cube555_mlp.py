"""Experimental Cube555 ResMLP body and FP32 Q-head for bounded search.

The source model's FP16 parameters are converted to BF16.  The body therefore
does not promise CUDA/FP16 numerical parity, and this path has not passed a
physical TPU search gate.  This module does not load or validate graph bundles.
"""
from __future__ import annotations

from typing import Mapping, NamedTuple
import re

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from .stream1_architecture import (
    DenseWeights, InputEncodingKind, LayerNormDenseWeights, LayerNormResidualWeights,
    LayerNormWeights, NormalizationKind, Stream1Architecture,
)


class Cube555MLPWeights(NamedTuple):
    embedding: object
    input: LayerNormDenseWeights
    residuals: tuple[LayerNormResidualWeights, ...]
    output: DenseWeights


def cube555_mlp_from_state_dict(state: Mapping[str, object]):
    """Convert a Cube555 ResMLPQ state dict to BF16 body and FP32 bias.

    Upstream's exporter first converts the module to FP16.  We reproduce that
    rounding before converting weights to BF16.  The source head bias remains
    the FP16-rounded value in FP32, as in the upstream FP32 readout.  Callers
    must separately validate the ordered puzzle graph and checkpoint provenance.
    """
    if not isinstance(state, Mapping):
        raise ValueError('Cube555 state dict must be a mapping')
    data = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError('Cube555 state dict keys must be strings')
        key = key.removeprefix('_orig_mod.')
        if key in data:
            raise ValueError('duplicate Cube555 state dict key')
        data[key] = value

    def source(name):
        if name not in data:
            raise ValueError('missing Cube555 parameter: ' + name)
        value = data[name]
        if hasattr(value, 'detach'):
            value = value.detach().cpu().float().numpy()
        value = np.asarray(value)
        if value.dtype.kind != 'f' or not np.isfinite(value).all():
            raise ValueError('Cube555 parameters must be finite floating-point values')
        with np.errstate(over='ignore', invalid='ignore'):
            half = value.astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError('Cube555 parameters must be finite in FP16')
        return half

    embedding = source('embedding.weight')
    if embedding.ndim != 2 or embedding.shape[0] != 150 or embedding.shape[1] < 1:
        raise ValueError('Cube555 embedding shape mismatch')
    embed_dim = embedding.shape[1]
    input_weight = source('input_stack.0.weight')
    if input_weight.ndim != 2 or input_weight.shape[1] != 150 * embed_dim or input_weight.shape[0] < 1:
        raise ValueError('Cube555 input shape mismatch')
    width = input_weight.shape[0]
    residual_keys = [key for key in data if key.startswith('res_blocks.')]
    matches = [re.fullmatch(r'res_blocks\.(0|[1-9]\d*)\.(lin1|lin2|ln1|ln2)\.(weight|bias)', key)
               for key in residual_keys]
    if any(match is None for match in matches):
        raise ValueError('invalid Cube555 residual parameter')
    indices = {int(match.group(1)) for match in matches}
    if indices != set(range(len(indices))):
        raise ValueError('Cube555 residual indices must be contiguous')

    def bf16(value):
        return np.asarray(value, dtype=ml_dtypes.bfloat16)

    def tensor(name, shape):
        value = source(name)
        if value.shape != shape:
            raise ValueError(f'Cube555 {name} shape must be {shape}')
        return bf16(value)

    def layer(linear, norm, rows, cols, weight=None):
        w = tensor(linear + '.weight', (cols, rows)) if weight is None else bf16(weight)
        return LayerNormDenseWeights(
            DenseWeights(w.T.copy(), tensor(linear + '.bias', (cols,))),
            LayerNormWeights(tensor(norm + '.weight', (cols,)), tensor(norm + '.bias', (cols,))))

    first = layer('input_stack.0', 'input_stack.1', 150 * embed_dim, width, input_weight)
    residuals = tuple(LayerNormResidualWeights(
        layer(f'res_blocks.{i}.lin1', f'res_blocks.{i}.ln1', width, width),
        layer(f'res_blocks.{i}.lin2', f'res_blocks.{i}.ln2', width, width))
        for i in range(len(indices)))
    head_weight = tensor('q_head.weight', (30, width)).T.copy()
    head_bias = source('q_head.bias')
    if head_bias.shape != (30,):
        raise ValueError('Cube555 q_head.bias shape must be (30,)')
    weights = Cube555MLPWeights(bf16(embedding), first, residuals,
                                DenseWeights(head_weight, head_bias.astype(np.float32)))
    architecture = Stream1Architecture(STATE_LEN=150, STATE_STORAGE_LEN=256, NUM_CLASSES=150,
        HIDDEN1=width, HIDDEN2=width, RESIDUAL_COUNT=len(indices), MOVE_COUNT=30,
        NORMALIZATION=NormalizationKind.LAYER_NORM,
        INPUT_ENCODING=InputEncodingKind.EMBEDDING_GATHER, EMBED_DIM=embed_dim)
    return architecture, weights


def validate_cube555_mlp_shapes(states, weights, architecture):
    """Check the model geometry without inspecting device-resident values."""
    a = architecture
    if (not isinstance(weights, Cube555MLPWeights) or a.STATE_LEN != 150
            or a.STATE_STORAGE_LEN != 256 or a.NUM_CLASSES != 150 or a.MOVE_COUNT != 30
            or a.NORMALIZATION is not NormalizationKind.LAYER_NORM
            or a.INPUT_ENCODING is not InputEncodingKind.EMBEDDING_GATHER
            or a.LAYER_NORM_EPSILON != 1e-5 or a.HIDDEN1 != a.HIDDEN2):
        raise ValueError('unsupported Cube555 MLP architecture')
    if states.ndim != 2 or states.shape[1] != 256 or states.dtype != jnp.uint8:
        raise ValueError('Cube555 states must be uint8 [batch, 256]')
    if (weights.embedding.shape != (150, a.EMBED_DIM)
            or len(weights.residuals) != a.RESIDUAL_COUNT
            or weights.output.weight.shape != (a.HIDDEN2, 30)
            or weights.output.bias.shape != (30,)):
        raise ValueError('Cube555 MLP weight shape mismatch')
    layers = [(weights.input, 150 * a.EMBED_DIM)]
    for block in weights.residuals:
        layers.extend([(block.first, a.HIDDEN2), (block.second, a.HIDDEN2)])
    for layer, rows in layers:
        if (layer.dense.weight.shape != (rows, a.HIDDEN2)
                or layer.dense.bias.shape != (a.HIDDEN2,)
                or layer.normalization.scale.shape != (a.HIDDEN2,)
                or layer.normalization.bias.shape != (a.HIDDEN2,)):
            raise ValueError('Cube555 MLP layer shape mismatch')
    leaves = jax.tree.leaves((weights.embedding, weights.input, weights.residuals, weights.output.weight))
    if any(x.dtype != jnp.bfloat16 for x in leaves):
        raise ValueError('Cube555 MLP body and head weights must be BF16')
    if weights.output.bias.dtype != jnp.float32:
        raise ValueError('Cube555 MLP head bias must be FP32')


def cube555_mlp_logits(states, weights, architecture):
    """Compute BF16 features, then an FP32-accumulated per-move Q head."""
    validate_cube555_mlp_shapes(states, weights, architecture)

    def dot(left, right):
        return jax.lax.dot_general(left, right, (((1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32)

    def normalized(values, layer):
        dense = (dot(values, layer.dense.weight) + layer.dense.bias.astype(jnp.float32)).astype(jnp.bfloat16)
        dense = dense.astype(jnp.float32)
        mean = jnp.mean(dense, axis=-1, keepdims=True, dtype=jnp.float32)
        centered = dense - mean
        var = jnp.mean(centered * centered, axis=-1, keepdims=True, dtype=jnp.float32)
        return (centered * jax.lax.rsqrt(var + jnp.float32(1e-5))
                * layer.normalization.scale.astype(jnp.float32)
                + layer.normalization.bias.astype(jnp.float32)).astype(jnp.bfloat16)

    hidden = jnp.asarray(weights.embedding)[states[:, :150].astype(jnp.int32)].reshape(states.shape[0], -1)
    hidden = jax.nn.relu(normalized(hidden, weights.input))
    for block in weights.residuals:
        branch = jax.nn.relu(normalized(hidden, block.first))
        hidden = jax.nn.relu(hidden + normalized(branch, block.second))
    return dot(hidden, weights.output.weight) + weights.output.bias
