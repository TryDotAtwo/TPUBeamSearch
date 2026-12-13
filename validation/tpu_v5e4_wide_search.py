"""Validate >128 published rows per rank and two-depth history on four v5e chips."""
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.native_artifacts import make_zobrist_words
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights


def fixture(parents_per_rank=256):
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
                               HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    rng = np.random.default_rng(20261116)
    parents = np.zeros((4, parents_per_rank, 128), np.uint8)
    for rank in range(4):
        for index in range(parents_per_rank):
            parents[rank, index, :16] = rng.permutation(16)
    goal = np.zeros(128, np.uint8)
    goal[:16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[0, :2] = [1, 0]
    generators[1, :16] = np.roll(np.arange(16, dtype=np.int32), -1)
    # The run must reach its depth limit: exclude roots that can reach the
    # goal in zero, one, or two moves, independently of score and pruning.
    preimages = {bytes(goal)}
    for first in generators:
        one = goal[np.argsort(first)]
        preimages.add(bytes(one))
        for second in generators:
            preimages.add(bytes(one[np.argsort(second)]))
    first_children = {bytes(parent[move]) for rank in parents for parent in rank for move in generators}
    if (len(first_children) != 8 * parents_per_rank
            or any(bytes(parent) in preimages for rank in parents for parent in rank)):
        raise ValueError('fixture requires distinct, non-goal first-layer states')
    def dense(rows, cols):
        return DenseWeights(np.zeros((rows, cols), ml_dtypes.bfloat16),
                            np.zeros(cols, ml_dtypes.bfloat16))
    weights = Stream1Weights(dense(16 * 16, 128), dense(128, 128), (), dense(128, 2))
    return arch, parents, generators, goal, weights, first_children


def reconstruct(history, *, rank, target, layer, initial, generators):
    cursor = history.read_entry(rank, layer, target)
    moves = []
    for remaining in range(layer + 1, 0, -1):
        source = cursor.route_packed >> 16
        move = cursor.route_packed & 255
        if source >= 4 or move >= len(generators):
            raise AssertionError('invalid history route')
        moves.append(move)
        if remaining > 1:
            cursor = history.read_entry(source, remaining - 2, cursor.parent_idx)
    if cursor.parent_idx >= initial.shape[1]:
        raise AssertionError('history references an invalid initial parent')
    state = initial[source, cursor.parent_idx].copy()
    for move in reversed(moves):
        state = state[generators[move]]
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--beam', type=int, default=1000)
    parser.add_argument('--parents-per-rank', type=int, default=256)
    parser.add_argument('--bank-capacity', type=int, default=1024)
    parser.add_argument('--resident-shards', type=int, default=1)
    args = parser.parse_args()
    output = args.output
    report = {'status': 'initializing'}

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if len(devices) != 4 or len({d.id for d in devices}) != 4:
            raise RuntimeError('expected four distinct TPU devices')
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve()]
        report['source_sha256'] = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                   for p in tracked}
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                             'libtpu': version('libtpu'),
                             'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        if args.beam % 4 or not 0 < args.beam <= 4 * args.parents_per_rank:
            raise ValueError('fixture requires a positive beam divisible by four within the frontier')
        arch, parents, generators, goal, weights, first_children = fixture(args.parents_per_rank)
        counts = np.full(4, args.parents_per_rank, np.uint32)
        zobrist = make_zobrist_words(16, 16, seed=20261117)
        report.update(status='running', beam=args.beam, initial_counts=counts.tolist(),
                      resident_shards_per_rank=args.resident_shards,
                      first_layer_candidate_slots=8 * args.parents_per_rank,
                      expected_candidate_states=len(first_children))
        save()
        start = time.perf_counter()
        result = search_model_frontiers(parents=parents, counts=counts, generators=generators,
            central=goal, zobrist=zobrist, weights=weights, architecture=arch,
            beam_width=args.beam, max_depth=2, parent_batch=16, bank_capacity=args.bank_capacity,
            devices=devices, resident_shards=args.resident_shards,
            pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                                bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
        assert result.status == 'depth_limit' and result.depth == 2
        per_rank = args.beam // 4
        assert tuple(result.counts) == (per_rank,) * 4
        first, second = set(), set()
        actual = jax.device_get(result.published.frontiers)
        for rank in range(4):
            for target in range(per_rank):
                value1 = reconstruct(result.published.history, rank=rank, target=target,
                    layer=0, initial=parents, generators=generators)
                assert bytes(value1) in first_children
                first.add(bytes(value1))
                value2 = reconstruct(result.published.history, rank=rank, target=target,
                    layer=1, initial=parents, generators=generators)
                np.testing.assert_array_equal(value2, actual[rank][target])
                second.add(bytes(value2))
        assert len(first) == len(second) == args.beam
        report.update(status='passed', search_status=result.status, depth=result.depth,
            final_counts=list(result.counts), distinct_first_layer=len(first),
            distinct_second_layer=len(second), fully_replayed_final_rows=args.beam,
            rows_beyond_first_tile_per_rank=max(0, per_rank - 128),
            seconds_with_compile=time.perf_counter() - start)
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
