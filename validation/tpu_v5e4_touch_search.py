"""Four-v5e K1/K2 search, full frontier, independent hit and replay checks."""
from hashlib import sha256
from importlib.metadata import version
import argparse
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


def fixture(parents_per_rank, *, mode, radius=1):
    if parents_per_rank < 16 or parents_per_rank % 16:
        raise ValueError('parents per rank must be a positive multiple of 16')
    if mode not in ('k1', 'k1_k2', 'k2_only'):
        raise ValueError('unknown touch fixture mode')
    if type(radius) is not int or not 1 <= radius <= 3:
        raise ValueError('unsupported suffix radius')
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
                               HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    rng = np.random.default_rng(20261118)
    parents = np.zeros((4, parents_per_rank, 128), np.uint8)
    for rank in range(4):
        for index in range(parents_per_rank):
            parents[rank, index, :16] = rng.permutation(16)
    goal = np.zeros(128, np.uint8)
    goal[:16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[0, :2] = [1, 0]
    generators[1, :16] = np.roll(np.arange(16, dtype=np.int32), -1)
    inverse = np.argsort(generators[1])
    special = goal.copy()
    for _ in range(3 if mode == 'k1_k2' else 2):
        special = special[inverse]
    rank, index = 2, parents_per_rank // 2
    parents[rank, index] = special

    near = {bytes(goal)}
    if mode != 'k2_only':
        for move in generators:
            near.add(bytes(goal[np.argsort(move)]))
    chains = [chain for depth in range(1, radius + 1)
              for chain in itertools.product(range(len(generators)), repeat=depth)]
    immediate = []
    through_suffix = []
    first_states = set()
    for source in range(4):
        for parent in range(parents_per_rank):
            assert not np.array_equal(parents[source, parent], goal)
            for move, permutation in enumerate(generators):
                child = parents[source, parent, permutation]
                first_states.add(bytes(child))
                if bytes(child) in near:
                    immediate.append((source, parent, move))
                else:
                    for chain in chains:
                        projected = child
                        for suffix_move in chain:
                            projected = projected[generators[suffix_move]]
                        if bytes(projected) in near:
                            through_suffix.append((source, parent, move, chain))
    if len(first_states) != 8 * parents_per_rank:
        raise AssertionError('fixture has duplicate first-layer states')
    if mode != 'k1':
        if immediate or (rank, index, 1, (1,)) not in through_suffix:
            raise AssertionError('K2 fixture does not require the intended suffix')
    elif (rank, index, 1) not in immediate:
        raise AssertionError('K1 fixture is missing its intended touch')

    def dense(rows, cols):
        return DenseWeights(np.zeros((rows, cols), ml_dtypes.bfloat16),
                            np.zeros(cols, ml_dtypes.bfloat16))
    weights = Stream1Weights(dense(16 * 16, 128), dense(128, 128), (), dense(128, 2))
    return arch, parents, generators, goal, weights, immediate, through_suffix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parents-per-rank', type=int, default=256)
    parser.add_argument('--bank-capacity', type=int, default=1024)
    parser.add_argument('--mode', choices=('all', 'k1', 'k1_k2', 'k2_only'), default='all')
    parser.add_argument('--k2-radius', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--k2-scan', choices=('unrolled', 'loop_tiled'), default='unrolled')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    report = {'status': 'initializing', 'events': []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.output)

    save()
    try:
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve()]
        report['source_sha256'] = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                   for p in tracked}
        modes = ('k1', 'k1_k2', 'k2_only') if args.mode == 'all' else (args.mode,)
        cases = [(name, fixture(args.parents_per_rank, mode=name, radius=args.k2_radius))
                 for name in modes]
        for name, values in cases:
            _, parents, generators, goal, _, immediate, through_suffix = values
            report['events'].append({'case': name, 'status': 'prepared',
                'parents_per_rank': args.parents_per_rank,
                'candidate_slots': 8 * args.parents_per_rank,
                'k2_radius': args.k2_radius if name != 'k1' else 0,
                'k2_scan': args.k2_scan,
                'oracle_immediate_hits': len(immediate),
                'oracle_additional_suffix_hits': len(through_suffix),
                'parents_sha256': sha256(parents.tobytes()).hexdigest(),
                'generators_sha256': sha256(generators.tobytes()).hexdigest(),
                'goal_sha256': sha256(goal.tobytes()).hexdigest()})
        if args.prepare_only:
            report['status'] = 'prepared'
            return
        devices = jax.local_devices(backend='tpu')
        if (len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct physical v5e devices')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                             'libtpu': version('libtpu'),
                             'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        report['status'] = 'running'
        save()
        for event, (mode, values) in zip(report['events'], cases, strict=True):
            arch, parents, generators, goal, weights, immediate, through_suffix = values
            counts = np.full(4, args.parents_per_rank, np.uint32)
            zobrist = make_zobrist_words(16, 16, seed=20261119)
            start = time.perf_counter()
            result = search_model_frontiers(parents=parents, counts=counts, generators=generators,
                central=goal, zobrist=zobrist, weights=weights, architecture=arch,
                beam_width=4 * args.parents_per_rank, max_depth=1, parent_batch=16,
                bank_capacity=args.bank_capacity, devices=devices, k1_radius=int(mode != 'k2_only'),
                k2_radius=args.k2_radius if mode != 'k1' else 0, k2_scan=args.k2_scan,
                k1_bucket_count=128, k1_max_entries=16,
                k2_max_count=sum(2**depth for depth in range(args.k2_radius + 1)),
                pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                                    bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
            assert result.status == 'solved' and result.depth == 1
            path = result.solution
            assert path.origin_rank == 2 and path.origin_parent == args.parents_per_rank // 2
            assert path.moves == ((1, 1, 1) if mode == 'k1_k2' else (1, 1))
            state = parents[path.origin_rank, path.origin_parent].copy()
            for move in path.moves:
                state = state[generators[move]]
            np.testing.assert_array_equal(state, goal)
            event.update(status='passed', depth=result.depth, moves=list(path.moves),
                         origin_rank=path.origin_rank, origin_parent=path.origin_parent,
                         final_counts=list(result.counts), replay_verified=True,
                         seconds_with_compile=time.perf_counter() - start)
            save()
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
