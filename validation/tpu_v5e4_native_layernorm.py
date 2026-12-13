"""Large four-v5e native LayerNorm scoring and full-depth replay gate."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from tpu_v5e4_wide_search import reconstruct
from tpu_beam_search.beam_model_depth import prepare_model_score_batches
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.native_artifacts import make_zobrist_words
from tpu_beam_search.stream1_architecture import (DenseWeights, LayerNormDenseWeights,
    LayerNormResidualWeights, LayerNormWeights, NativeLayerNormWeights,
    NormalizationKind, Stream1Architecture)

TILES = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
             bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)


def fixture(live_per_rank=1024, *, head='per_move'):
    if type(live_per_rank) is not int or live_per_rank < 16 or live_per_rank % 16:
        raise ValueError('live parents per rank must be a positive multiple of 16')
    if head not in ('per_move', 'scalar'):
        raise ValueError('head must be per_move or scalar')
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
        HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=1, MOVE_COUNT=2,
        NORMALIZATION=NormalizationKind.LAYER_NORM, EMBED_DIM=16)
    rng = np.random.default_rng(20261123)
    parents = np.zeros((4, 2 * live_per_rank, 128), np.uint8)
    for rank in range(4):
        for index in range(live_per_rank):
            parents[rank, index, :16] = rng.permutation(16)
    counts = np.full(4, live_per_rank, np.uint32)
    goal = np.zeros(128, np.uint8)
    goal[:16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[0, :2] = [1, 0]
    generators[1, :16] = np.roll(np.arange(16, dtype=np.int32), -1)
    children = {bytes(parents[rank, index, move]) for rank in range(4)
                for index in range(live_per_rank) for move in generators}
    if (len(children) != 8 * live_per_rank or bytes(goal) in children
            or np.any(np.all(parents[:, :live_per_rank] == goal, axis=2))):
        raise AssertionError('fixture needs distinct, non-goal candidate states')
    def bf16(value):
        return np.asarray(value, dtype=ml_dtypes.bfloat16)
    def dense(rows, cols):
        return DenseWeights(bf16(rng.normal(0, .08, (rows, cols))),
                            bf16(rng.normal(0, .08, cols)))
    def layer(rows, cols):
        return LayerNormDenseWeights(dense(rows, cols), LayerNormWeights(
            bf16(1 + rng.normal(0, .08, cols)), bf16(rng.normal(0, .08, cols))))
    output = dense(128, 2 if head == 'per_move' else 1)._replace(
        bias=bf16([2., 1.8] if head == 'per_move' else [2.]))
    weights = NativeLayerNormWeights(layer(256, 128), layer(128, 128),
        (LayerNormResidualWeights(layer(128, 128), layer(128, 128)),), output)
    return arch, parents, counts, generators, goal, weights, children


def oracle_keys(parents, weights, arch, *, generators=None):
    """Independent NumPy stage oracle; CPU reductions may differ from TPU."""
    original_shape = parents.shape[:2]
    scalar = weights.output.bias.shape[0] == 1
    if scalar:
        if generators is None or generators.shape != (arch.MOVE_COUNT, parents.shape[-1]):
            raise ValueError('scalar oracle requires generators for each move')
        states = np.take_along_axis(parents[:, :, None, :], generators[None, None, :, :], axis=3)
        states = states.reshape(-1, parents.shape[-1])
    else:
        states = parents.reshape(-1, parents.shape[-1])
    def f32(value):
        return np.asarray(value, dtype=np.float32)
    def bf16(value):
        return np.asarray(value, dtype=ml_dtypes.bfloat16).astype(np.float32)
    def activate(value, layer, residual=None):
        value = value + f32(layer.dense.bias)
        centered = value - np.mean(value, axis=1, keepdims=True, dtype=np.float32)
        variance = np.mean(centered * centered, axis=1, keepdims=True, dtype=np.float32)
        value = (centered / np.sqrt(variance + np.float32(1e-5))
                 * f32(layer.normalization.scale) + f32(layer.normalization.bias))
        if residual is not None:
            value += residual
        return bf16(np.maximum(value, 0))
    rows = np.arange(arch.STATE_LEN)[None, :] * arch.NUM_CLASSES + states[:, :arch.STATE_LEN]
    hidden = bf16(f32(weights.input.dense.weight)[rows].sum(axis=1, dtype=np.float32))
    hidden = activate(hidden, weights.input)
    hidden = activate(bf16(hidden @ f32(weights.hidden.dense.weight)), weights.hidden)
    for block in weights.residuals:
        branch = activate(bf16(hidden @ f32(block.first.dense.weight)), block.first)
        hidden = activate(bf16(branch @ f32(block.second.dense.weight)), block.second, hidden)
    scores = hidden @ f32(weights.output.weight)
    if not scalar:
        scores = bf16(scores)
    scores = scores + f32(weights.output.bias)
    if scalar:
        scores += np.float32(3.)
    return np.rint(np.clip(scores, 0, 300) * 1024).astype(np.uint32).reshape(
        *original_shape, arch.MOVE_COUNT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--live-per-rank', type=int, default=1024)
    parser.add_argument('--head', choices=('per_move', 'scalar'), default='per_move')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh result path')
    report = {'status': 'initializing'}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.output)
    save()
    try:
        arch, parents, counts, generators, goal, weights, children = fixture(args.live_per_rank, head=args.head)
        oracle = oracle_keys(parents[:, :args.live_per_rank], weights, arch, generators=generators)
        weight_hash = sha256()
        for value in jax.tree.leaves(weights):
            weight_hash.update(np.asarray(value).tobytes())
        tracked = (sorted((ROOT / 'src').rglob('*.py'))
                   + [Path(__file__).resolve(), ROOT / 'validation/tpu_v5e4_wide_search.py'])
        report.update(status='prepared', head=args.head, live_per_rank=args.live_per_rank,
            candidate_slots=8 * args.live_per_rank, beam=8 * args.live_per_rank,
            expected_rows=len(children), score_values=int(oracle.size),
            oracle_keys_sha256=sha256(oracle.tobytes()).hexdigest(),
            parents_sha256=sha256(parents.tobytes()).hexdigest(), weights_sha256=weight_hash.hexdigest(),
            source_sha256={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in tracked})
        save()
        if args.prepare_only:
            return
        devices = tuple(jax.local_devices(backend='tpu'))
        if (len(devices) != 4 or len(set(devices)) != 4 or jax.process_count() != 1
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct local physical v5e devices')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        report['status'] = 'running_score_probe'
        save()
        started = time.perf_counter()
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        replicated = jax.tree.map(lambda value: np.broadcast_to(value, (4, *value.shape)).copy(), weights)
        weight_specs = jax.tree.map(lambda _: part, weights)
        def local(parents_rank, weights_rank):
            local_weights = jax.tree.map(lambda value: value[0], weights_rank)
            scores = prepare_model_score_batches(parents_rank[0], local_weights, arch,
                parent_batch=16, generators=jnp.asarray(generators), pallas_options=TILES)
            return scores[None]
        score_call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, weight_specs),
                                           out_specs=part, check_vma=False))
        sharding = jax.sharding.NamedSharding(mesh, part)
        raw_scores = np.asarray(jax.device_get(score_call(
            jax.device_put(parents[:, :args.live_per_rank], sharding),
            jax.device_put(replicated, sharding))))
        actual = raw_scores[:, :, 0, :32].reshape(4, args.live_per_rank, 2)
        key_differences = np.abs(actual.astype(np.int64) - oracle.astype(np.int64))
        flat_actual, flat_oracle = actual.ravel(), oracle.ravel()
        ids = np.arange(flat_actual.size)
        top_actual = set(np.lexsort((ids, flat_actual))[:128])
        top_expected = set(np.lexsort((ids, flat_oracle))[:128])
        max_difference = int(key_differences.max())
        overlap = len(top_actual & top_expected)
        report.update(max_abs_key_difference=max_difference, top128_intersection=overlap,
                      exact_score_keys=int((actual == oracle).sum()),
                      score_seconds_with_compile=time.perf_counter() - started)
        if max_difference > 128 or overlap < 96:
            raise AssertionError('synthetic score tolerance or top-128 overlap gate failed')
        report['status'] = 'running_search'
        save()
        started = time.perf_counter()
        result = search_model_frontiers(parents=parents, counts=counts, generators=generators,
            central=goal, zobrist=make_zobrist_words(16, 16, seed=20261124), weights=weights,
            architecture=arch, beam_width=8 * args.live_per_rank, max_depth=1,
            parent_batch=16, bank_capacity=4096, devices=devices, pallas_options=TILES)
        if result.status != 'depth_limit' or result.depth != 1:
            raise AssertionError('one complete non-solving depth was expected')
        frontiers = jax.device_get(result.published.frontiers)
        observed = set()
        for rank in range(4):
            for target in range(result.counts[rank]):
                state = reconstruct(result.published.history, rank=rank, target=target,
                                    layer=0, initial=parents, generators=generators)
                np.testing.assert_array_equal(state, frontiers[rank][target])
                observed.add(bytes(state))
        if observed != children or sum(result.counts) != len(children):
            raise AssertionError('published frontier does not exactly match the candidate set')
        report.update(status='passed', depth=result.depth, final_counts=list(result.counts),
            replayed_rows=sum(result.counts), unique_rows=len(observed),
            search_seconds_with_compile=time.perf_counter() - started)
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
