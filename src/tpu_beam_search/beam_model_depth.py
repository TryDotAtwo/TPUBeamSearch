"""Connect Stream1 parent/move inference to the bounded fixed-score depth.

By default, this bounded integration evaluates one model over the whole padded
frontier. An optional inference batch evaluates bounded chunks and immediately
admits their scores into the depth. Single-output models evaluate children and
use the native scalar score offset. It is still a serialized correctness path,
not the asynchronous native streaming pipeline.
"""
from dataclasses import replace
import math

import jax.numpy as jnp

from .beam_fixed_score_depth import make_fixed_score_depth_call
from .config import BeamConfig
from .cube555_ensemble import Cube555EnsembleWeights, cube555_ensemble_logits
from .cube555_mlp import Cube555MLPWeights, cube555_mlp_logits
from .cube555_transformer import Cube555TransformerWeights, cube555_transformer_logits
from .stream1_cutlass_bf16 import stream1_cutlass_bf16_logits
from .stream1_fp16_precise import stream1_fp16_precise_logits
from .stream1_architecture import NormalizationKind
from .stream1_native_layernorm import native_layernorm_logits
from .stream1_reference import apply_all_moves, quantize_score
from .tpu_layout import BEAM_MAX_BATCH_CANDIDATES, pad_to_multiple


def model_scoring_architecture(weights, architecture):
    """Keep puzzle move count separate from a model's one-output scalar head."""
    if weights.output.weight.ndim != 2 or weights.output.bias.ndim != 1:
        raise ValueError('invalid model output head')
    output_width = weights.output.weight.shape[1]
    if output_width == 1:
        return replace(architecture, MOVE_COUNT=1), True
    if output_width == architecture.MOVE_COUNT:
        return architecture, False
    raise ValueError('model must have one output or one output per move')


def prepare_model_score_batches(parents, weights, architecture, *, parent_batch,
                                generators=None,
                                score_scale=BeamConfig.SCORE_SCALE,
                                score_max_q=BeamConfig.SCORE_MAX_Q,
                                backend='pallas', interpret=False, pallas_options=None,
                                scoring_precision='bf16'):
    """Return uint32 [batches,1,128|256] parent-major, move-minor scores."""
    moves = architecture.MOVE_COUNT
    if (parents.ndim != 2 or parents.dtype != jnp.uint8
            or parents.shape[1] != architecture.STATE_STORAGE_LEN
            or type(parent_batch) is not int or parent_batch <= 0
            or parents.shape[0] == 0 or parents.shape[0] % parent_batch
            or parent_batch * moves > BEAM_MAX_BATCH_CANDIDATES):
        raise ValueError('invalid model frontier or score-batch geometry')
    if (type(score_scale) is not int or score_scale <= 0
            or not math.isfinite(score_max_q) or score_max_q <= 0):
        raise ValueError('invalid model score key scale or bound')
    if backend == 'reference' and pallas_options:
        raise ValueError('Pallas options require the Pallas backend')
    if scoring_precision not in ('bf16', 'fp16_precise'):
        raise ValueError('unsupported scoring precision')
    model_arch, scalar = model_scoring_architecture(weights, architecture)
    if scalar:
        if (generators is None or generators.shape != (moves, parents.shape[1])
                or generators.dtype != jnp.int32):
            raise ValueError('scalar models require int32 generators for every move')
        model_input = apply_all_moves(parents, generators)
    else:
        model_input = parents
    cube_model = isinstance(weights, (Cube555MLPWeights, Cube555TransformerWeights, Cube555EnsembleWeights))
    if scoring_precision == 'fp16_precise':
        if cube_model or scalar or model_arch.NORMALIZATION is not NormalizationKind.FOLDED_BATCH_NORM:
            raise ValueError('FP16-preserving scoring requires a multi-output folded-BN MLP')
        if pallas_options:
            raise ValueError('FP16-preserving scoring does not use Pallas model tile options')
        logits = stream1_fp16_precise_logits(model_input, weights, model_arch)
    elif cube_model:
        if scalar or pallas_options:
            raise ValueError('Cube555 models use per-move JAX scorers without Pallas options')
        scorer = (cube555_mlp_logits if isinstance(weights, Cube555MLPWeights) else
                  cube555_transformer_logits if isinstance(weights, Cube555TransformerWeights) else cube555_ensemble_logits)
        logits = scorer(model_input, weights, model_arch)
    else:
        scorer = (native_layernorm_logits if model_arch.NORMALIZATION is NormalizationKind.LAYER_NORM
                  else stream1_cutlass_bf16_logits)
        logits = scorer(model_input, weights, model_arch,
            backend=backend, interpret=interpret, scalar_head=scalar, **dict(pallas_options or {}))
    if logits.shape != ((parents.shape[0] * moves, 1) if scalar else (parents.shape[0], moves)):
        raise ValueError('model returned an invalid score shape')
    # CUDA's fmaxf(NaN, 0) yields 0; perform quantization in float32.
    logits = logits.astype(jnp.float32)
    if scalar:
        logits = logits + jnp.float32(3.0)
    invalid = ~jnp.isfinite(logits) if cube_model else jnp.zeros(logits.shape, bool)
    logits = jnp.where(jnp.isnan(logits), jnp.float32(0), logits)
    keys = quantize_score(logits, SCORE_SCALE=score_scale, SCORE_MAX_Q=score_max_q)
    keys = jnp.where(invalid, jnp.uint32(0xffffffff), keys)
    width = parent_batch * moves
    keys = keys.reshape((parents.shape[0] // parent_batch, width))
    return jnp.pad(keys, ((0, 0), (0, pad_to_multiple(width, 128) - width)))[:, None, :]


def make_model_score_depth_call(mesh, architecture, *, parent_batch, bins,
                                period, clean_ready_threshold, dirty_trigger,
                                stream3_batch_candidates=128, recv_slot_capacity=None,
                                score_scale=BeamConfig.SCORE_SCALE,
                                score_max_q=BeamConfig.SCORE_MAX_Q,
                                backend='pallas', interpret=False, pallas_options=None,
                                inference_batch=None, stop_on_found=False,
                                scoring_precision='bf16', experimental_live_schedule=False,
                                experimental_bounded_live_loop=False,
                                experimental_resident_collector=False,
                                experimental_depth_stop=False,
                                experimental_ring_slots=None,
                                experimental_tiled_transport=False,
                                experimental_pipeline_tiles=False,
                                experimental_overlap_local_transport=False,
                                experimental_split_peer_transport=False,
                                experimental_s4_during_peer_dma=False,
                                experimental_split_peer_score_overlap=False,
                                experimental_split_peer_s2_overlap=False,
                                experimental_s2_ready_rings=1,
                                experimental_independent_s2=False,
                                experimental_independent_s4=False,
                                experimental_prefetch_score_groups=False,
                                experimental_scatter_histogram=False):
    """Build one bounded private depth using model scores, before publication."""
    if (type(score_scale) is not int or score_scale <= 0
            or not math.isfinite(score_max_q) or score_max_q <= 0):
        raise ValueError('invalid model score key scale or bound')
    if type(bins) is not int or bins < math.ceil(score_max_q * score_scale) + 1:
        raise ValueError('histogram bins do not cover the score key range')
    if (inference_batch is not None and (type(parent_batch) is not int or parent_batch <= 0
            or type(inference_batch) is not int or inference_batch <= 0
            or inference_batch % parent_batch)):
        raise ValueError('inference batch must be a positive multiple of parent batch')

    def score_group(parents, generators, weights):
        return prepare_model_score_batches(parents, weights, architecture, generators=generators,
            parent_batch=parent_batch, score_scale=score_scale, score_max_q=score_max_q,
            backend=backend, interpret=interpret, pallas_options=pallas_options,
            scoring_precision=scoring_precision)

    depth_options = dict(state_len=architecture.STATE_LEN,
        move_count=architecture.MOVE_COUNT, parent_batch=parent_batch, bins=bins,
        period=period, clean_ready_threshold=clean_ready_threshold,
        dirty_trigger=dirty_trigger, stream3_batch_candidates=stream3_batch_candidates,
        recv_slot_capacity=recv_slot_capacity, interpret=interpret,
        score_batch_fn=score_group if inference_batch is not None else None,
        inference_batch=inference_batch, stop_on_found=stop_on_found,
        experimental_live_schedule=experimental_live_schedule,
        experimental_bounded_live_loop=experimental_bounded_live_loop,
        experimental_resident_collector=experimental_resident_collector,
        experimental_depth_stop=experimental_depth_stop,
        experimental_ring_slots=experimental_ring_slots,
        experimental_tiled_transport=experimental_tiled_transport,
        experimental_pipeline_tiles=experimental_pipeline_tiles,
        experimental_overlap_local_transport=experimental_overlap_local_transport,
        experimental_split_peer_transport=experimental_split_peer_transport,
        experimental_s4_during_peer_dma=experimental_s4_during_peer_dma,
        experimental_split_peer_score_overlap=experimental_split_peer_score_overlap,
        experimental_split_peer_s2_overlap=experimental_split_peer_s2_overlap,
        experimental_s2_ready_rings=experimental_s2_ready_rings,
        experimental_independent_s2=experimental_independent_s2,
        experimental_independent_s4=experimental_independent_s4,
        experimental_prefetch_score_groups=experimental_prefetch_score_groups,
        experimental_scatter_histogram=experimental_scatter_histogram)
    depth = make_fixed_score_depth_call(mesh, **depth_options)
    strict_depth = make_fixed_score_depth_call(mesh, **depth_options, reject_invalid_scores=True)

    def call(state, parents, generators, central, zobrist, weights, parent_count,
             depth_number, beam, force, neutral, destination, *, k1_table=None, bucket_count=0,
             suffix_words=None, suffix_count=0, k2_scan='unrolled'):
        scores = weights if inference_batch is not None else score_group(parents, generators, weights)
        run_depth = strict_depth if isinstance(weights, (Cube555MLPWeights, Cube555TransformerWeights,
                                                         Cube555EnsembleWeights)) else depth
        return run_depth(state, parents, generators, central, zobrist, scores,
                     parent_count, depth_number, beam, force, neutral, destination,
                     k1_table=k1_table, bucket_count=bucket_count,
                     suffix_words=suffix_words, suffix_count=suffix_count, k2_scan=k2_scan)

    return call
