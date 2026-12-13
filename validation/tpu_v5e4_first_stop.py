"""Large four-v5e first-hit gates; prepare-only does not provision hardware."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))

from tpu_beam_search.beam_search_api import _resolve_search_geometry, search_model_frontiers
from tpu_beam_search.native_artifacts import make_native_zobrist_words
from tpu_v5e4_solved_capacity import fixture as base_fixture


def fixture(parents_per_rank, scenario):
    arch, parents, generators, goal, weights = base_fixture(parents_per_rank)
    if scenario == 'asymmetric':
        # Two independent swaps require two moves. Rank 3, parent 32 is the
        # only immediate hit; all peers have live parents but no matching hit.
        parents[:] = goal[generators[0]][generators[1]]
        parents[3, 32] = goal[generators[0]]
    elif scenario != 'flood':
        raise ValueError('unsupported first-stop scenario')
    return arch, parents, generators, goal, weights


def verify(result, parents, generators, goal, scenario):
    if (result.status != 'solved' or result.depth != 1 or result.solution is None
            or result.published is None or result.published.depth != 0
            or result.counts != (parents.shape[1],) * 4):
        raise AssertionError('first hit did not preserve the previous published depth')
    path = result.solution
    if path.moves != (0,):
        raise AssertionError('unexpected first solution')
    if scenario == 'asymmetric' and (path.origin_rank, path.origin_parent) != (3, 32):
        raise AssertionError('first solution came from the wrong rank or parent')
    state = parents[path.origin_rank, path.origin_parent].copy()
    for move in path.moves:
        state = state[generators[move]]
    np.testing.assert_array_equal(state, goal)
    return {'depth': result.depth, 'published_depth': result.published.depth,
            'origin_rank': path.origin_rank, 'origin_parent': path.origin_parent,
            'moves': list(path.moves), 'replay_verified': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parents-per-rank', type=int, default=4096)
    parser.add_argument('--scenario', choices=('asymmetric', 'flood'), required=True)
    parser.add_argument('--auto-geometry', action='store_true')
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

    try:
        arch, parents, generators, goal, weights = fixture(args.parents_per_rank, args.scenario)
        zobrist = make_native_zobrist_words(16, 16, seed=20261130)
        requested_batch, requested_bank = (None, None) if args.auto_geometry else (32, 1024)
        batch, bank = _resolve_search_geometry(args.parents_per_rank, arch.MOVE_COUNT, 128, 2,
                                               requested_batch, requested_bank, 128)
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve(),
            (ROOT / 'validation/tpu_v5e4_solved_capacity.py').resolve()]
        report.update(status='prepared', scenario=args.scenario,
            scope='prepared first-solution gate; no hardware acceptance until passed',
            parents_per_rank=args.parents_per_rank, candidate_slots=8 * args.parents_per_rank,
            parent_batch=batch, bank_capacity=bank, inference_batch=128, solved_capacity_per_rank=128,
            geometry_mode='auto' if args.auto_geometry else 'explicit',
            zobrist_scheme='native', zobrist_seed=20261130,
            zobrist_sha256=sha256(zobrist.tobytes()).hexdigest(),
            parents_sha256=sha256(parents.tobytes()).hexdigest(),
            generators_sha256=sha256(generators.tobytes()).hexdigest(),
            source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked})
        save()
        if args.prepare_only:
            return
        devices = tuple(jax.local_devices(backend='tpu'))
        if (len(devices) != 4 or len(set(devices)) != 4 or jax.process_count() != 1
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct local TPU v5e chips')
        report.update(status='running', jax_version=jax.__version__,
                      devices=[{'id': d.id, 'kind': d.device_kind} for d in devices])
        save()
        started = time.perf_counter()
        geometry = {} if args.auto_geometry else dict(parent_batch=batch, bank_capacity=bank)
        result = search_model_frontiers(parents=parents,
            counts=np.full(4, args.parents_per_rank, np.uint32), generators=generators,
            central=goal, zobrist=zobrist,
            weights=weights, architecture=arch, beam_width=128, max_depth=1,
            inference_batch=128, resident_shards=2, **geometry,
            solved_capacity=128, devices=devices, solution_mode='first',
            pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128,
                bn_hidden=256, bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
        report.update(verify(result, parents, generators, goal, args.scenario),
                      status='passed', seconds_with_compile=time.perf_counter() - started,
                      scope='physical four-v5e first-stop and replay gate')
    except BaseException:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
