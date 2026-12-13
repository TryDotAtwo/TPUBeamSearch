"""Experimental Cube555 PieceTransformerQ555 inference for bounded search.

The exported FP16 parameters are converted to BF16 for TPU execution; this is
not numerical parity with the CUDA FP16 feature model. Attention and layer
normalization use FP32 intermediates. This implementation has no physical TPU
or trained-checkpoint acceptance yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, NamedTuple
import math
import re

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from .stream1_architecture import (DenseWeights, InputEncodingKind, LayerNormWeights,
                                    NormalizationKind, Stream1Architecture)


class TransformerBlockWeights(NamedTuple):
    norm1: LayerNormWeights
    qkv: DenseWeights
    projection: DenseWeights
    norm2: LayerNormWeights
    feed1: DenseWeights
    feed2: DenseWeights


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Cube555TransformerWeights:
    """Heads are static; all other fields are rank-replicated array leaves."""
    heads: int
    head_facelet: object
    sticker_local: object
    orbit_offset: object
    piece_types: object
    sticker_embedding: object
    position_embedding: object
    type_embedding: object
    cls_token: object
    input_norm: LayerNormWeights
    blocks: tuple[TransformerBlockWeights, ...]
    output_norm: LayerNormWeights
    output: DenseWeights

    def tree_flatten(self):
        return ((self.head_facelet, self.sticker_local, self.orbit_offset, self.piece_types,
                 self.sticker_embedding, self.position_embedding, self.type_embedding, self.cls_token,
                 self.input_norm, self.blocks, self.output_norm, self.output), self.heads)

    @classmethod
    def tree_unflatten(cls, heads, children):
        return cls(heads, *children)


def transformer_parameter_names(block_count):
    names = {'cls_token', 'sticker_embedding.weight', 'piece_position_embedding.weight',
             'piece_type_embedding.weight', 'input_norm.weight', 'input_norm.bias',
             'output_norm.weight', 'output_norm.bias', 'q_head.weight', 'q_head.bias'}
    names.update(f'blocks.{i}.{layer}.{field}' for i in range(block_count)
        for layer in ('norm1', 'norm2', 'attn.out_proj', 'ff.0', 'ff.2')
        for field in ('weight', 'bias'))
    names.update(f'blocks.{i}.attn.in_proj_{field}' for i in range(block_count)
                 for field in ('weight', 'bias'))
    return names


def cube555_transformer_from_state_dict(state: Mapping[str, object], layout: Mapping[str, object], *, heads: int):
    """Convert source model parameters; caller must bind the graph separately."""
    from .cube555_artifacts import _validate_layout

    if not isinstance(state, Mapping) or not isinstance(layout, Mapping):
        raise ValueError('Cube555 Transformer state and layout must be mappings')
    names = layout.get('_move_names')
    if (not isinstance(names, list) or len(names) != 30
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != 30):
        raise ValueError('Cube555 Transformer layout requires 30 distinct move names')
    _validate_layout(layout, names)
    data = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError('Cube555 Transformer parameter names must be strings')
        key = key.removeprefix('_orig_mod.')
        if key in data:
            raise ValueError('duplicate Cube555 Transformer parameter')
        data[key] = value

    def source(name):
        if name not in data:
            raise ValueError('missing Cube555 Transformer parameter: ' + name)
        value = data[name]
        if hasattr(value, 'detach'):
            value = value.detach().cpu().float().numpy()
        value = np.asarray(value)
        if value.dtype.kind != 'f' or not np.isfinite(value).all():
            raise ValueError('Cube555 Transformer parameters must be finite floats')
        with np.errstate(over='ignore', invalid='ignore'):
            half = value.astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError('Cube555 Transformer parameters must fit FP16')
        return half

    embedding = source('sticker_embedding.weight')
    if embedding.ndim != 2 or embedding.shape[0] != len(layout['orbit_sizes'])*layout['sticker_vocab']:
        raise ValueError('Cube555 Transformer sticker embedding shape mismatch')
    width = embedding.shape[1]
    if type(heads) is not int or heads <= 0 or width <= 0 or width % heads:
        raise ValueError('Cube555 Transformer head count must divide feature width')
    block_keys = [key for key in data if key.startswith('blocks.')]
    indices = set()
    for key in block_keys:
        match = re.match(r'blocks\.(0|[1-9]\d*)\.', key)
        if match is None:
            raise ValueError('invalid Cube555 Transformer block key')
        indices.add(int(match.group(1)))
    if indices != set(range(len(indices))) or not indices:
        raise ValueError('Cube555 Transformer block indices must be nonempty and contiguous')
    if set(data) != transformer_parameter_names(len(indices)):
        raise ValueError('Cube555 Transformer parameter set mismatch')

    def tensor(name, shape):
        value = source(name)
        if value.shape != shape:
            raise ValueError(f'Cube555 Transformer {name} shape must be {shape}')
        return np.asarray(value, dtype=ml_dtypes.bfloat16)

    def dense(name, rows, columns, *, in_proj=False):
        separator = '_' if in_proj else '.'
        return DenseWeights(tensor(name + separator + 'weight', (columns, rows)).T.copy(),
                            tensor(name + separator + 'bias', (columns,)))

    def norm(name):
        return LayerNormWeights(tensor(name + '.weight', (width,)), tensor(name + '.bias', (width,)))

    blocks = []
    for i in range(len(indices)):
        prefix = f'blocks.{i}'
        ff = source(prefix + '.ff.0.weight')
        if ff.ndim != 2 or ff.shape[1] != width or ff.shape[0] <= 0:
            raise ValueError('Cube555 Transformer feedforward shape mismatch')
        blocks.append(TransformerBlockWeights(norm(prefix+'.norm1'),
            dense(prefix+'.attn.in_proj', width, 3*width, in_proj=True),
            dense(prefix+'.attn.out_proj', width, width), norm(prefix+'.norm2'),
            dense(prefix+'.ff.0', width, ff.shape[0]), dense(prefix+'.ff.2', ff.shape[0], width)))
    output_bias = source('q_head.bias')
    if output_bias.shape != (30,):
        raise ValueError('Cube555 Transformer q_head.bias shape must be (30,)')
    head_facelet = np.asarray(layout['head_facelet'], np.int32)
    orbit_offset = (np.asarray(layout['sticker_orbit'], np.int32)[head_facelet]
                    * layout['sticker_vocab'])
    weights = Cube555TransformerWeights(heads, head_facelet,
        np.asarray(layout['sticker_local'], np.int32), orbit_offset,
        np.asarray(layout['piece_types'], np.int32), np.asarray(embedding, dtype=ml_dtypes.bfloat16),
        tensor('piece_position_embedding.weight', (98, width)),
        tensor('piece_type_embedding.weight', (layout['num_piece_types'], width)),
        tensor('cls_token', (1, 1, width)), norm('input_norm'), tuple(blocks), norm('output_norm'),
        DenseWeights(tensor('q_head.weight', (30, width)).T.copy(), output_bias.astype(np.float32)))
    architecture = Stream1Architecture(STATE_LEN=150, STATE_STORAGE_LEN=256, NUM_CLASSES=150,
        HIDDEN1=width, HIDDEN2=width, RESIDUAL_COUNT=len(blocks), MOVE_COUNT=30,
        NORMALIZATION=NormalizationKind.LAYER_NORM, INPUT_ENCODING=InputEncodingKind.EMBEDDING_GATHER,
        EMBED_DIM=width)
    return architecture, weights


def validate_cube555_transformer_shapes(states, weights, architecture):
    if (not isinstance(weights, Cube555TransformerWeights)
            or architecture.STATE_LEN != 150 or architecture.STATE_STORAGE_LEN != 256
            or architecture.NUM_CLASSES != 150 or architecture.MOVE_COUNT != 30
            or architecture.NORMALIZATION is not NormalizationKind.LAYER_NORM
            or architecture.INPUT_ENCODING is not InputEncodingKind.EMBEDDING_GATHER
            or architecture.LAYER_NORM_EPSILON != 1e-5
            or states.ndim != 2 or states.shape[1] != 256 or states.dtype != jnp.uint8):
        raise ValueError('unsupported Cube555 Transformer search geometry')
    width = weights.sticker_embedding.shape[1]
    if (type(weights.heads) is not int or weights.heads <= 0 or width % weights.heads
            or weights.head_facelet.shape != (98,) or weights.sticker_local.shape != (150,)
            or weights.orbit_offset.shape != (98,) or weights.piece_types.shape != (98,)
            or weights.position_embedding.shape != (98, width) or weights.type_embedding.ndim != 2
            or weights.type_embedding.shape[1] != width or weights.cls_token.shape != (1, 1, width)
            or not weights.blocks or weights.output.weight.shape != (width, 30)
            or weights.output.bias.shape != (30,)):
        raise ValueError('Cube555 Transformer weight shape or head mismatch')
    for value in (weights.head_facelet, weights.sticker_local, weights.orbit_offset, weights.piece_types):
        if value.dtype != jnp.int32:
            raise ValueError('Cube555 Transformer layout indices must be int32')
    def norm_shape(norm):
        return norm.scale.shape == (width,) and norm.bias.shape == (width,)
    if not norm_shape(weights.input_norm) or not norm_shape(weights.output_norm):
        raise ValueError('Cube555 Transformer normalization shape mismatch')
    for block in weights.blocks:
        ff = block.feed1.bias.shape[0]
        if (not norm_shape(block.norm1) or not norm_shape(block.norm2)
                or block.qkv.weight.shape != (width, 3*width) or block.qkv.bias.shape != (3*width,)
                or block.projection.weight.shape != (width, width) or block.projection.bias.shape != (width,)
                or ff <= 0 or block.feed1.weight.shape != (width, ff)
                or block.feed2.weight.shape != (ff, width) or block.feed2.bias.shape != (width,)):
            raise ValueError('Cube555 Transformer block shape mismatch')
    body = (weights.sticker_embedding, weights.position_embedding, weights.type_embedding,
            weights.cls_token, weights.input_norm, weights.blocks, weights.output_norm, weights.output.weight)
    if any(value.dtype != jnp.bfloat16 for value in jax.tree.leaves(body)) or weights.output.bias.dtype != jnp.float32:
        raise ValueError('Cube555 Transformer body requires BF16 and output bias FP32')


def cube555_transformer_logits(states, weights, architecture):
    """Score each parent in the ordered 30-action space with FP32 Q readout."""
    validate_cube555_transformer_shapes(states, weights, architecture)
    width, heads = weights.sticker_embedding.shape[1], weights.heads
    batch = states.shape[0]

    def dot(left, right):
        return jax.lax.dot_general(left, right, (((left.ndim - 1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32)

    def linear(value, layer):
        return (dot(value, layer.weight) + layer.bias.astype(jnp.float32)).astype(jnp.bfloat16)

    def norm(value, layer):
        value = value.astype(jnp.float32)
        centered = value - jnp.mean(value, axis=-1, keepdims=True, dtype=jnp.float32)
        variance = jnp.mean(centered * centered, axis=-1, keepdims=True, dtype=jnp.float32)
        return (centered * jax.lax.rsqrt(variance + jnp.float32(1e-5))
                * layer.scale.astype(jnp.float32) + layer.bias.astype(jnp.float32)).astype(jnp.bfloat16)

    stickers = states[:, :150].astype(jnp.int32)[:, jnp.asarray(weights.head_facelet)]
    tokens = jnp.asarray(weights.sticker_local)[stickers] + weights.orbit_offset[None, :]
    x = (jnp.asarray(weights.sticker_embedding)[tokens] + weights.position_embedding[None, :, :]).astype(jnp.bfloat16)
    x = (x + jnp.asarray(weights.type_embedding)[jnp.asarray(weights.piece_types)][None, :, :]).astype(jnp.bfloat16)
    x = jnp.concatenate((jnp.broadcast_to(weights.cls_token, (batch, 1, width)), x), axis=1)
    x = norm(x, weights.input_norm)
    for block in weights.blocks:
        qkv = linear(norm(x, block.norm1), block.qkv).reshape(batch, 99, 3, heads, width // heads)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        logits = jax.lax.dot_general(q, k, (((3,), (3,)), ((0, 1), (0, 1))),
                                     preferred_element_type=jnp.float32)
        probabilities = jax.nn.softmax(logits * jnp.float32(1.0 / math.sqrt(width // heads)), axis=-1)
        attended = jax.lax.dot_general(probabilities, v.astype(jnp.float32),
                                       (((3,), (2,)), ((0, 1), (0, 1))))
        attended = attended.transpose(0, 2, 1, 3).reshape(batch, 99, width).astype(jnp.bfloat16)
        x = (x + linear(attended, block.projection)).astype(jnp.bfloat16)
        hidden = linear(norm(x, block.norm2), block.feed1)
        hidden = jax.nn.silu(hidden.astype(jnp.float32)).astype(jnp.bfloat16)
        x = (x + linear(hidden, block.feed2)).astype(jnp.bfloat16)
    features = norm(x[:, 0, :], weights.output_norm)
    return dot(features, weights.output.weight) + weights.output.bias
