"""Four-v5e full first-solution search, 255 moves and K2 suffix move 128."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
MOVES, PARENTS = 255, 32


def fixture():
    rng = np.random.default_rng(2026111528)
    parents = np.zeros((4, PARENTS, 128), np.uint8)
    for rank in range(4):
        for index in range(PARENTS):
            parents[rank, index, :16] = rng.permutation(16)
    goal = np.zeros(128, np.uint8)
    goal[:16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (MOVES, 128)).copy()
    generators[:, :16] = np.array([rng.permutation(16) for _ in range(MOVES)])
    assert len({row.tobytes() for row in generators}) == MOVES
    parents[2, PARENTS - 1] = goal[np.argsort(generators[128])][np.argsort(generators[254])]
    hits, direct = [], []
    for rank in range(4):
        for index in range(PARENTS):
            assert not np.array_equal(parents[rank, index], goal)
            children = parents[rank, index, :16][generators[:, :16]]
            for move in np.flatnonzero(np.all(children == goal[:16], axis=1)):
                direct.append((rank, index, int(move)))
            # Exhaustive independent host composition over the 16 moved positions.
            matches = np.all(children[:, generators[:, :16]] == goal[None, None, :16], axis=2)
            hits.extend((rank, index, int(move), int(suffix)) for move, suffix in np.argwhere(matches))
    assert not direct and hits == [(2, PARENTS - 1, 254, 128)], (direct, hits)
    return parents, generators, goal


def run(parents, generators, goal):
    import jax
    import ml_dtypes
    from tpu_beam_search.beam_search_api import search_model_frontiers
    from tpu_beam_search.native_artifacts import make_zobrist_words
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights

    devices = tuple(jax.local_devices(backend='tpu'))
    assert len(devices) == len(set(devices)) == 4
    assert all(device.device_kind == 'TPU v5 lite' for device in devices)
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
        HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=MOVES)
    def dense(rows, cols):
        return DenseWeights(np.zeros((rows, cols), ml_dtypes.bfloat16),
                            np.zeros(cols, ml_dtypes.bfloat16))
    weights = Stream1Weights(dense(256, 128), dense(128, 128), (), dense(128, MOVES))
    zobrist = make_zobrist_words(16, 16, seed=2026111529)
    start = time.perf_counter()
    result = search_model_frontiers(parents=parents, counts=np.full(4, PARENTS, np.uint32),
        generators=generators, central=goal, zobrist=zobrist, weights=weights,
        architecture=arch, beam_width=128, max_depth=2, parent_batch=1,
        inference_batch=16, bank_capacity=16384, devices=devices, k1_radius=0,
        k2_radius=1, k2_scan='loop_tiled', k2_max_count=256,
        pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128,
                            bn_hidden=256, bk_residual=128, bn_residual=256,
                            bk_output=128, bn_output=256))
    assert result.status == 'solved' and result.depth == 1, (result.status, result.depth)
    path = result.solution
    assert (path.origin_rank, path.origin_parent, path.moves) == (2, 31, (254, 128))
    state = parents[path.origin_rank, path.origin_parent].copy()
    for move in path.moves:
        state = state[generators[move]]
    np.testing.assert_array_equal(state, goal)
    sources = sorted((ROOT / 'src/tpu_beam_search').glob('*.py')) + [Path(__file__)]
    return {'status': 'passed', 'scope': __doc__, 'moves': MOVES, 'parents_per_rank': PARENTS,
        'candidate_positions': 4 * PARENTS * MOVES,
        'host_checked_immediate_and_suffix_positions': 4 * PARENTS * MOVES * (MOVES + 1),
        'bank_capacity': 16384,
        'solution': {'origin_rank': path.origin_rank, 'origin_parent': path.origin_parent,
                     'moves': list(path.moves), 'independent_replay': True},
        'fixture_sha256': {'parents': sha256(parents.tobytes()).hexdigest(),
                           'generators': sha256(generators.tobytes()).hexdigest(),
                           'goal': sha256(goal.tobytes()).hexdigest()},
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources},
        'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices],
        'jax_version': jax.__version__, 'seconds_with_compile': time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        data = fixture()
        if args.prepare_only:
            print('Host oracle: unique K2 solution rank 2, parent 31, moves 254 then 128')
            return
        if args.output is None:
            parser.error('--output required')
        result = run(*data)
    except Exception:
        result = {'status': 'failed', 'scope': __doc__, 'traceback': traceback.format_exc()}
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
