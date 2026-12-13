"""Ordered Cube555 FP32 Q-head blending before one clamp and quantization.

Members currently supported here are the portable Transformer and ResMLP.
Their BF16 TPU implementations are numerical approximations to native FP16;
this module does not claim CUDA/TPU ranking or physical search parity.
"""
from dataclasses import dataclass, replace
import math

import jax
import jax.numpy as jnp
import numpy as np

from .cube555_mlp import Cube555MLPWeights, cube555_mlp_logits, validate_cube555_mlp_shapes
from .cube555_transformer import (Cube555TransformerWeights, cube555_transformer_logits,
                                   validate_cube555_transformer_shapes)
from .stream1_architecture import InputEncodingKind, NormalizationKind


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Cube555EnsembleWeights:
    """Explicit, unnormalized coefficients in the order of the model heads."""
    models: tuple
    coefficients: tuple[float, ...]

    def __post_init__(self):
        models = tuple(self.models)
        coefficients = tuple(self.coefficients)
        if (not models or len(models) != len(coefficients)
                or any(not isinstance(model, (Cube555MLPWeights, Cube555TransformerWeights)) for model in models)
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) or abs(value) > float(np.finfo(np.float32).max)
                       for value in coefficients)):
            raise ValueError('Cube555 ensemble requires one finite FP32 coefficient per supported model')
        object.__setattr__(self, 'models', models)
        object.__setattr__(self, 'coefficients', tuple(float(np.float32(value)) for value in coefficients))

    @property
    def output(self):
        return self.models[0].output

    def tree_flatten(self):
        return (self.models,), self.coefficients

    @classmethod
    def tree_unflatten(cls, coefficients, children):
        return cls(children[0], coefficients)


def _member_architecture(architecture, model):
    if isinstance(model, Cube555MLPWeights):
        width = model.input.dense.weight.shape[1]
        return replace(architecture, HIDDEN1=width, HIDDEN2=width,
            RESIDUAL_COUNT=len(model.residuals), NORMALIZATION=NormalizationKind.LAYER_NORM,
            INPUT_ENCODING=InputEncodingKind.EMBEDDING_GATHER, EMBED_DIM=model.embedding.shape[1])
    return architecture


def validate_cube555_ensemble_shapes(states, weights, architecture):
    if not isinstance(weights, Cube555EnsembleWeights):
        raise ValueError('expected Cube555 ensemble weights')
    for model in weights.models:
        member_architecture = _member_architecture(architecture, model)
        if isinstance(model, Cube555MLPWeights):
            validate_cube555_mlp_shapes(states, model, member_architecture)
        else:
            validate_cube555_transformer_shapes(states, model, member_architecture)


def cube555_ensemble_logits(states, weights, architecture):
    """Evaluate and blend heads in declared order, without clamping members."""
    validate_cube555_ensemble_shapes(states, weights, architecture)
    combined = jnp.zeros((states.shape[0], 30), jnp.float32)
    invalid = jnp.zeros((states.shape[0], 30), jnp.bool_)
    for model, coefficient in zip(weights.models, weights.coefficients):
        member_architecture = _member_architecture(architecture, model)
        scorer = cube555_mlp_logits if isinstance(model, Cube555MLPWeights) else cube555_transformer_logits
        head = scorer(states, model, member_architecture).astype(jnp.float32)
        # Keep multiplication and addition distinct, matching the upstream
        # explicit FP32 readout order as far as JAX lowering permits.
        weighted = jax.lax.optimization_barrier(head * jnp.float32(coefficient))
        combined = jax.lax.optimization_barrier(combined + weighted)
        invalid = invalid | ~jnp.isfinite(head) | ~jnp.isfinite(combined)
    return jnp.where(invalid, jnp.float32(jnp.nan), combined)
