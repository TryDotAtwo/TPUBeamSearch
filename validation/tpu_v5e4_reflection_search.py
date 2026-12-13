"""Prepared physical v5e-4 reflection gate; --prepare-only uses CPU only."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import itertools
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


def replay(initial, moves, generators):
    state = initial.copy()
    for move in moves:
        state = state[generators[move]]
    return state


def shortest_paths(start, goal, generators, *, limit):
    for depth in range(limit + 1):
        found = [moves for moves in itertools.product(range(len(generators)), repeat=depth)
                 if np.array_equal(replay(start, moves, generators), goal)]
        if found:
            return found
    return []


def fixture():
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
                               HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=3)
    goal = np.zeros(128, np.uint8)
    goal[:16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (3, 128)).copy()
    generators[0, :2] = [1, 0]
    generators[1, :16] = np.roll(np.arange(16, dtype=np.int32), -1)
    generators[2] = np.argsort(generators[1])
    parents = np.zeros((4, 16, 128), np.uint8)
    parents[2, 0] = replay(goal, (2, 2), generators)
    counts = np.array([0, 0, 1, 0], np.uint32)

    def dense(rows, cols):
        return DenseWeights(np.zeros((rows, cols), ml_dtypes.bfloat16),
                            np.zeros(cols, ml_dtypes.bfloat16))
    weights = Stream1Weights(dense(256, 128), dense(128, 128), (), dense(128, 3))
    if shortest_paths(parents[2, 0], goal, generators, limit=2) != [(1, 1)]:
        raise AssertionError('original fixture must have a unique two-step solution')
    transformed = replay(goal, (1, 1), generators)
    if shortest_paths(transformed, goal, generators, limit=2) != [(2, 2)]:
        raise AssertionError('reflected fixture must have a unique two-step solution')
    return arch, parents, counts, generators, goal, weights


def verify_search_result(result, parents, generators, goal):
    if (result.status != 'solved' or result.reflect_mode != 'after_original'
            or [run.orientation for run in result.reflection_runs] != ['original', 'reflected']
            or [run.status for run in result.reflection_runs] != ['solved', 'solved']
            or [run.depth for run in result.reflection_runs] != [2, 2]):
        raise AssertionError('expected two successful search orientations at depth two')
    solution = result.solution
    if (solution is None or solution.moves != (1, 1) or solution.origin_rank != 2
            or solution.origin_parent != 0 or solution.final_orientation != 'reflected'
            or solution.searched_moves != (2, 2) or solution.reflection_source != (1, 1)
            or len(result.solutions) != 1):
        raise AssertionError('unexpected reflected solution or provenance')
    if not np.array_equal(replay(parents[2, 0], solution.moves, generators), goal):
        raise AssertionError('original-frame replay failed')
    reflected_start = replay(goal, solution.reflection_source, generators)
    if not np.array_equal(replay(reflected_start, solution.searched_moves, generators), goal):
        raise AssertionError('reflected-frame replay failed')
    return {'reflect_mode': result.reflect_mode,
            'run_orientations': [run.orientation for run in result.reflection_runs],
            'run_depths': [run.depth for run in result.reflection_runs],
            'final_moves': list(solution.moves), 'searched_moves': list(solution.searched_moves),
            'source_moves': list(solution.reflection_source), 'unique_solution_count': len(result.solutions),
            'original_replay_verified': True, 'reflected_replay_verified': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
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
        arch, parents, counts, generators, goal, weights = fixture()
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve()]
        report.update(status='prepared', candidate_slots_at_first_depth=3, beam=64,
            oracle_original_shortest_paths=[[1, 1]], oracle_reflected_shortest_paths=[[2, 2]],
            parents_sha256=sha256(parents.tobytes()).hexdigest(),
            generators_sha256=sha256(generators.tobytes()).hexdigest(),
            source_sha256={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                           for p in tracked})
        save()
        if args.prepare_only:
            return
        devices = jax.local_devices(backend='tpu')
        if (len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct physical v5e devices')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        report['status'] = 'running'
        save()
        started = time.perf_counter()
        result = search_model_frontiers(parents=parents, counts=counts, generators=generators,
            central=goal, zobrist=make_zobrist_words(16, 16, seed=20261119),
            weights=weights, architecture=arch, beam_width=64, max_depth=2,
            parent_batch=16, bank_capacity=256, devices=devices, reflect_mode='after_original',
            pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                                bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
        report.update(verify_search_result(result, parents, generators, goal), status='passed',
                      seconds_with_compile=time.perf_counter() - started)
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
