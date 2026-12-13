"""Exercise multi-tile solved arenas with repeated, independently replayed roots."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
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
from tpu_beam_search.beam_search_api import BeamDepthError, search_model_frontiers
from tpu_beam_search.native_artifacts import make_zobrist_words
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights


def fixture(parents_per_rank):
    if type(parents_per_rank) is not int or parents_per_rank < 256 or parents_per_rank % 32:
        raise ValueError('parents per rank must be at least 256 and a multiple of 32')
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
                               HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    goal = np.zeros(128, np.uint8)
    goal[:16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[0, :2] = [1, 0]
    generators[1, 2:4] = [3, 2]
    parents = np.broadcast_to(goal[generators[0]], (4, parents_per_rank, 128)).copy()

    def dense(rows, cols):
        return DenseWeights(np.zeros((rows, cols), ml_dtypes.bfloat16),
                            np.zeros(cols, ml_dtypes.bfloat16))

    weights = Stream1Weights(dense(256, 128), dense(128, 128), (), dense(128, 2))
    return arch, parents, generators, goal, weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parents-per-rank', type=int, default=256)
    parser.add_argument('--solved-capacity', type=int, required=True)
    parser.add_argument('--expect-overflow', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh output path')
    report = {'status': 'initializing'}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.output)

    save()
    try:
        arch, parents, generators, goal, weights = fixture(args.parents_per_rank)
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve()]
        report.update(status='prepared', scope='synthetic identical states from distinct roots',
                      parents_per_rank=args.parents_per_rank, candidate_slots=8 * args.parents_per_rank,
                      expected_unique_solution_roots=4 * args.parents_per_rank,
                      solved_capacity_per_rank=args.solved_capacity,
                      expect_overflow=args.expect_overflow,
                      parents_sha256=sha256(parents.tobytes()).hexdigest(),
                      generators_sha256=sha256(generators.tobytes()).hexdigest(),
                      source_sha256={str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                                     for path in tracked})
        save()
        if args.prepare_only:
            return
        devices = tuple(jax.local_devices(backend='tpu'))
        if (len(devices) != 4 or len(set(devices)) != 4 or jax.process_count() != 1
                or any(device.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'}
                       for device in devices)):
            raise RuntimeError('expected four distinct local v5e chips')
        report.update(status='running', runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]})
        save()
        started = time.perf_counter()
        try:
            result = search_model_frontiers(parents=parents,
                counts=np.full(4, args.parents_per_rank, np.uint32), generators=generators,
                central=goal, zobrist=make_zobrist_words(16, 16, seed=20261130),
                weights=weights, architecture=arch, beam_width=128, max_depth=1,
                parent_batch=32, inference_batch=128, bank_capacity=1024, resident_shards=2,
                solved_capacity=args.solved_capacity, devices=devices, solution_mode='collect',
                collect_extra_depths=0, max_collected_solutions=4 * args.parents_per_rank,
                pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128,
                    bn_hidden=256, bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
        except BeamDepthError as exc:
            if not args.expect_overflow or 'solved-record capacity' not in str(exc):
                raise
            report.update(status='passed', observed_overflow=True, error=str(exc),
                          seconds_with_compile=time.perf_counter() - started)
            return
        if args.expect_overflow:
            raise AssertionError('expected solved-record capacity error')
        if result.status != 'solved' or result.depth != 1:
            raise AssertionError('search did not return the solved first depth')
        expected = {(rank, parent) for rank in range(4) for parent in range(args.parents_per_rank)}
        observed = set()
        for path in result.solutions:
            if path.moves != (0,):
                raise AssertionError('unexpected solution path')
            key = path.origin_rank, path.origin_parent
            if key not in expected or key in observed:
                raise AssertionError('unexpected or duplicate root')
            state = parents[path.origin_rank, path.origin_parent].copy()
            for move in path.moves:
                state = state[generators[move]]
            np.testing.assert_array_equal(state, goal)
            observed.add(key)
        if observed != expected:
            raise AssertionError(f'missing roots: {len(expected) - len(observed)}')
        report.update(status='passed', search_status=result.status, depth=result.depth,
            collection_status=result.collection_status, replayed_unique_roots=len(observed),
            seconds_with_compile=time.perf_counter() - started)
    except BaseException:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
