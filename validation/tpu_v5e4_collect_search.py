"""Prepared four-v5e multi-depth collection gate; --prepare-only uses CPU only."""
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
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.native_artifacts import make_zobrist_words
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights


def fixture(live_per_rank=1024, capacity=2048):
    if (live_per_rank < 2 or live_per_rank % 16 or capacity % 16
            or capacity < 2 * live_per_rank):
        raise ValueError('capacity must hold two children per live parent and be divisible by 16')
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
                               HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    rng = np.random.default_rng(20261118)
    parents = np.zeros((4, capacity, 128), np.uint8)
    for rank in range(4):
        for index in range(live_per_rank):
            parents[rank, index, :16] = rng.permutation(16)
    goal = np.zeros(128, np.uint8)
    goal[:16] = np.arange(16)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[1, :2] = [1, 0]
    parents[:, 0] = goal[generators[1]]
    # The two moves affect only positions 0 and 1. Distractors with a
    # different tail cannot reach the goal in any number of these moves.
    if np.any(np.all(parents[:, 1:live_per_rank, 2:16] == goal[2:16], axis=2)):
        raise AssertionError('a distractor can reach the goal')
    children = {bytes(p[move]) for rank in parents for p in rank[:live_per_rank] for move in generators}
    if bytes(goal) not in children or bytes(parents[0, 0]) not in children:
        raise AssertionError('fixture must publish the special root and goal')
    # No score-based pruning is needed before the second expansion.
    if len(children) > 4 * capacity:
        raise AssertionError('first frontier exceeds the requested beam')

    def dense(rows, cols):
        return DenseWeights(np.zeros((rows, cols), ml_dtypes.bfloat16),
                            np.zeros(cols, ml_dtypes.bfloat16))
    weights = Stream1Weights(dense(256, 128), dense(128, 128), (), dense(128, 2))
    return arch, parents, generators, goal, weights, children


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--live-per-rank', type=int, default=1024)
    parser.add_argument('--capacity', type=int, default=2048)
    parser.add_argument('--bank-capacity', type=int, default=8192)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    report = {'status': 'initializing'}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.output)

    save()
    try:
        arch, parents, generators, goal, weights, children = fixture(args.live_per_rank, args.capacity)
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve()]
        report.update(status='prepared', live_per_rank=args.live_per_rank,
            parent_capacity=args.capacity, beam=4 * args.capacity,
            first_candidate_slots=8 * args.live_per_rank, first_unique_states=len(children),
            parents_sha256=sha256(parents.tobytes()).hexdigest(),
            generators_sha256=sha256(generators.tobytes()).hexdigest(),
            source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked})
        save()
        if args.prepare_only:
            return
        devices = jax.local_devices(backend='tpu')
        if (len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct v5e chips')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        report['status'] = 'running'
        save()
        start = time.perf_counter()
        result = search_model_frontiers(parents=parents,
            counts=np.full(4, args.live_per_rank, np.uint32), generators=generators, central=goal,
            zobrist=make_zobrist_words(16, 16, seed=20261119), weights=weights, architecture=arch,
            beam_width=4 * args.capacity, max_depth=3, parent_batch=16,
            bank_capacity=args.bank_capacity, devices=devices, solution_mode='collect',
            collect_extra_depths=1, max_collected_solutions=32,
            pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                                bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
        if (result.status != 'solved' or result.depth != 2
                or result.collection_status != 'window_reached'):
            raise AssertionError('collection did not continue for one additional layer')
        paths = set()
        for path in result.solutions:
            if path.origin_rank not in range(4) or path.origin_parent != 0:
                raise AssertionError('a distractor was reported as a solution')
            state = parents[path.origin_rank, path.origin_parent].copy()
            for move in path.moves:
                state = state[generators[move]]
            np.testing.assert_array_equal(state, goal)
            key = (path.origin_rank, path.origin_parent, path.moves)
            if key in paths:
                raise AssertionError('collection contains a duplicate path from one initial root')
            paths.add(key)
        for rank in range(4):
            if (rank, 0, (1,)) not in paths:
                raise AssertionError('missing an immediate hit from one of the four ranks')
        if not {(0, 1), (1, 0)}.issubset({moves for _, _, moves in paths}):
            raise AssertionError('missing a valid path from the additional depth')
        if result.solution is None or len(result.solution.moves) != 1:
            raise AssertionError('collection did not select a shortest path')
        report.update(status='passed', search_status=result.status, depth=result.depth,
            collection_status=result.collection_status, final_counts=list(result.counts),
            replayed_unique_paths=len(paths), path_lengths=sorted(len(moves) for _, _, moves in paths),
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
