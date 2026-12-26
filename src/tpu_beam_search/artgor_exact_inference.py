"""Stable exact inference API for Artgor's Cube555 LayerNorm Q model.

The selected TPU path is deliberately two separately compiled calls.  Calling
``ArtgorExactInference`` from Python preserves that boundary; enclosing the
composition in another ``jax.jit`` is outside the validated contract.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import jax.numpy as jnp

from .beam_score_layout import SplitQLayout
from .sharding import make_sharded_inference
from .stream1_architecture import (
    LayerNormStream1Weights,
    Stream1Architecture,
)
from .stream1_layernorm_exact import (
    ExactLayerNormInferenceWeights,
    prepare_exact_layernorm_inference_weights,
    stream1_layernorm_exact_prefix,
)
from .stream1_layernorm_pallas import pallas_layernorm_dense
from .stream1_layernorm_pallas_exact import (
    PallasExactConfig,
    PallasExactWeights,
    make_sharded_pallas_exact_inference,
    prepare_pallas_exact_weights,
)
from .stream1_layernorm_reference import (
    layernorm_stream1_weights_from_artgor_params,
)


ARTGOR_Q_CONTRACT = (150, 150, 24, 1024, 1024, 10, 30)


@dataclass(frozen=True)
class ArtgorExactConfig:
    """Static tiling and arithmetic for the two-dispatch Artgor scorer.

    ``cuda_fp16_reference`` emulates FP16 checkpoints and body boundaries with
    FP32 math. Its FP32 readout mirrors the native model contract. Reduction
    order and speed can differ across backends.
    """

    prefix_bm: int = 4096
    head_bm: int = 256
    head_bk: int = 1024
    head_bn: int = 128
    dense_rounding: str = "late"
    inference_chunk: int = 32768
    parent_chunk: int = 131072
    precision: str = "bf16"

    def validate(self) -> None:
        integer_fields = (
            self.prefix_bm,
            self.head_bm,
            self.head_bk,
            self.head_bn,
            self.inference_chunk,
            self.parent_chunk,
        )
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in integer_fields
        ):
            raise ValueError("all exact-inference sizes must be positive integers")
        if self.parent_chunk % self.inference_chunk:
            raise ValueError(
                "parent_chunk must divide into whole inference chunks"
            )
        if self.dense_rounding != "late":
            raise ValueError("the exact Artgor head requires late bias addition")
        if self.precision not in ("bf16", "cuda_fp16_reference"):
            raise ValueError("precision must be 'bf16' or 'cuda_fp16_reference'")


@dataclass(frozen=True)
class EngineDecision:
    requested: str
    selected: str
    reason: str


@dataclass(frozen=True)
class ArtgorExactInference:
    """Two separately compiled device-resident inference stages."""

    prefix: Callable
    head: Callable
    score_layout: SplitQLayout | None = None

    def __call__(self, states, weights):
        """Score a global ``[parents, STATE_STORAGE_LEN]`` batch on the device mesh.

        Keep this Python call outside a containing producer JIT when the
        prefix/head compiled boundary is part of the validated numeric path.
        It can be supplied as the donor scheduler's ``score_ring`` callback.
        """
        hidden = self.prefix(states, weights)
        return self.head(hidden, weights)


def choose_artgor_inference_engine(
    requested: str,
    blend_checkpoints: Sequence[str] | None,
    qv_consistency: float,
) -> EngineDecision:
    """Choose the exact engine or an explicit original-JAX fallback."""

    if requested not in ("exact_split", "pallas_exact", "original_jax"):
        raise ValueError(
            "INFERENCE_ENGINE must be 'exact_split', 'pallas_exact', "
            "or 'original_jax'"
        )
    qv = float(qv_consistency)
    if not math.isfinite(qv):
        raise ValueError("QV_CONSISTENCY must be finite")
    if requested == "original_jax":
        return EngineDecision(
            requested=requested,
            selected="original_jax",
            reason="original_jax was requested explicitly",
        )
    if blend_checkpoints:
        return EngineDecision(
            requested=requested,
            selected="original_jax",
            reason=(
                "BLEND_CHECKPOINTS is not covered by the exact split gate; "
                "using original_jax"
            ),
        )
    if qv != 0.0:
        return EngineDecision(
            requested=requested,
            selected="original_jax",
            reason=(
                "nonzero QV_CONSISTENCY needs the auxiliary value head; "
                "using original_jax"
            ),
        )
    return EngineDecision(
        requested=requested,
        selected=requested,
        reason=(
            "single-checkpoint Q-only configuration is eligible for the "
            f"requested {requested} engine"
        ),
    )


def prepare_artgor_pallas_exact_inference_from_weights(
    weights: LayerNormStream1Weights,
    architecture: Stream1Architecture,
    *,
    mesh,
    config: PallasExactConfig = PallasExactConfig(),
    interpret: bool = False,
) -> tuple[Callable, PallasExactWeights]:
    """Prepare the diagnostic all-Pallas engine with runtime weight arguments."""

    prepared = prepare_pallas_exact_weights(weights, architecture)
    engine = make_sharded_pallas_exact_inference(
        architecture,
        mesh=mesh,
        weights_example=prepared,
        config=config,
        interpret=interpret,
    )
    return engine, prepared


def prepare_artgor_exact_inference_from_weights(
    weights: LayerNormStream1Weights,
    architecture: Stream1Architecture,
    *,
    mesh,
    config: ArtgorExactConfig = ArtgorExactConfig(),
    interpret: bool = False,
) -> tuple[ArtgorExactInference, ExactLayerNormInferenceWeights]:
    """Prepare weights and compile the selected prefix and Pallas head."""

    config.validate()
    fp16_reference = config.precision == "cuda_fp16_reference"
    dtype = jnp.float32 if fp16_reference else jnp.bfloat16
    prepared = prepare_exact_layernorm_inference_weights(
        weights, architecture, cuda_fp16_reference=fp16_reference)

    def prefix_local(states, runtime_weights):
        return stream1_layernorm_exact_prefix(
            states,
            runtime_weights,
            architecture,
            bm=config.prefix_bm,
            interpret=interpret,
            cuda_fp16_reference=fp16_reference,
        )

    def head_local(hidden, runtime_weights):
        return pallas_layernorm_dense(
            hidden,
            runtime_weights.output.weight,
            runtime_weights.output.bias,
            bm=config.head_bm,
            bk=config.head_bk,
            bn=config.head_bn,
            dense_rounding=config.dense_rounding,
            operand_dtype=dtype,
            output_dtype=dtype,
            interpret=interpret,
        )

    engine = ArtgorExactInference(
        prefix=make_sharded_inference(
            prefix_local, mesh=mesh, weights_example=prepared
        ),
        score_layout=SplitQLayout(
            int(architecture.STATE_LEN), int(architecture.EMBED_DIM), int(architecture.HIDDEN2),
            int(architecture.MOVE_COUNT), jnp.dtype(dtype).itemsize, config.prefix_bm,
            config.head_bm, config.head_bk, config.head_bn),
        head=make_sharded_inference(
            head_local, mesh=mesh, weights_example=prepared
        ),
    )
    return engine, prepared


def prepare_artgor_exact_inference(
    params: Mapping[str, Any],
    *,
    mesh,
    config: ArtgorExactConfig = ArtgorExactConfig(),
    state_storage_len: int = 150,
    interpret: bool = False,
) -> tuple[
    ArtgorExactInference,
    ExactLayerNormInferenceWeights,
    Stream1Architecture,
]:
    """Convert one Artgor checkpoint and build the selected scorer."""

    config.validate()
    architecture = Stream1Architecture.from_artgor_params(
        params, STATE_STORAGE_LEN=state_storage_len
    )
    contract = (
        architecture.STATE_LEN,
        architecture.NUM_CLASSES,
        architecture.EMBED_DIM,
        architecture.HIDDEN1,
        architecture.HIDDEN2,
        architecture.RESIDUAL_COUNT,
        architecture.MOVE_COUNT,
    )
    if contract != ARTGOR_Q_CONTRACT:
        raise ValueError(
            f"checkpoint contract {contract} is not the published "
            f"Artgor Q contract {ARTGOR_Q_CONTRACT}"
        )
    dtype = jnp.float32 if config.precision == "cuda_fp16_reference" else jnp.bfloat16
    weights = layernorm_stream1_weights_from_artgor_params(params, architecture, dtype=dtype)
    engine, prepared = prepare_artgor_exact_inference_from_weights(
        weights,
        architecture,
        mesh=mesh,
        config=config,
        interpret=interpret,
    )
    return engine, prepared, architecture
