"""Four-v5e, two-depth collection with a large exact closed-state oracle.

Run twice in separate processes with --s2-overlap 0 and 1, then compare the
reports. --prepare-only performs only the CPU fixture construction.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import time
import traceback

import jax
import numpy as np

from validation.tpu_v5e4_collect_search import fixture
from tpu_beam_search.beam_search_api import search_model_frontiers, validate_search_inputs
from tpu_beam_search.native_artifacts import make_zobrist_words


ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return sha256(data).hexdigest()


def check_history_and_frontier(result, parents, generators, expected_states, live_per_rank):
    """Replay every final winner over two independently read history layers."""
    history = result.published.history
    if len(history._layers) != 4 or any(len(layers) != 2 for layers in history._layers):
        raise AssertionError('expected exactly two published history layers on all ranks')
    layers = [[(np.frombuffer(p, np.uint64), np.frombuffer(r, np.uint32))
               for p, r in rank_layers] for rank_layers in history._layers]
    history_hashes = [[{'count': len(p), 'parents_sha256': digest(p.tobytes()),
                        'routes_sha256': digest(r.tobytes())} for p, r in rank]
                      for rank in layers]
    states = set()
    frontier_hashes = []
    total = 0
    for rank, count in enumerate(result.counts):
        count = int(count)
        frontier = np.asarray(jax.device_get(result.published.frontiers[rank]))[:count]
        if len(layers[rank][1][0]) != count:
            raise AssertionError('published count differs from history coverage')
        frontier_hashes.append(digest(np.ascontiguousarray(frontier).tobytes()))
        total += count
        for offset in range(0, count, 4096):
            size = min(4096, count - offset)
            last_parent = layers[rank][1][0][offset:offset + size]
            last_route = layers[rank][1][1][offset:offset + size]
            previous_rank = (last_route >> 16).astype(np.intp)
            last_move = (last_route & 255).astype(np.intp)
            if np.any(previous_rank >= 4) or np.any(last_move >= 2):
                raise AssertionError('invalid second-layer route')
            first_parent = np.empty(size, np.uint64)
            first_route = np.empty(size, np.uint32)
            for source in range(4):
                selected = np.flatnonzero(previous_rank == source)
                if np.any(last_parent[selected] >= len(layers[source][0][0])):
                    raise AssertionError('second-layer parent is out of bounds')
                idx = last_parent[selected].astype(np.intp)
                first_parent[selected] = layers[source][0][0][idx]
                first_route[selected] = layers[source][0][1][idx]
            initial_rank = (first_route >> 16).astype(np.intp)
            first_move = (first_route & 255).astype(np.intp)
            if (np.any(initial_rank >= 4) or np.any(first_parent >= live_per_rank)
                    or np.any(first_move >= 2)):
                raise AssertionError('invalid first-layer route or parent')
            replay = parents[initial_rank, first_parent.astype(np.intp)]
            replay = np.take_along_axis(replay, generators[first_move], axis=1)
            replay = np.take_along_axis(replay, generators[last_move], axis=1)
            np.testing.assert_array_equal(replay, frontier[offset:offset + size])
            states.update(map(bytes, frontier[offset:offset + size]))
    if total != len(states) or states != expected_states:
        raise AssertionError('final frontier differs from the complete independent state set')
    return history_hashes, frontier_hashes, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--s2-overlap', required=True, type=int, choices=(0, 1))
    parser.add_argument('--live-per-rank', type=int, default=32768)
    parser.add_argument('--capacity', type=int, default=131072)
    parser.add_argument('--bank-capacity', type=int, default=16384)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = {'status': 'initializing', 's2_overlap': bool(args.s2_overlap),
              'scope': 'collect mode on four v5e, not native CUDA or a speed benchmark'}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temp.replace(args.output)

    try:
        save()
        arch, parents, generators, goal, weights, children = fixture(args.live_per_rank, args.capacity)
        counts = np.full(4, args.live_per_rank, np.uint32)
        zobrist = make_zobrist_words(16, 16, seed=20261119)
        receive = validate_search_inputs(parents, counts, generators, goal, zobrist, arch,
            parent_batch=16, bank_capacity=args.bank_capacity, beam_width=4 * args.capacity,
            max_depth=3, resident_shards=4, experimental_ring_slots=4)
        files = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve(),
            ROOT / 'validation/tpu_v5e4_collect_search.py']
        report.update(status='prepared', live_per_rank=args.live_per_rank, capacity=args.capacity,
            bank_capacity=args.bank_capacity, resident_shards=4, receive_capacity=receive,
            candidate_slots=8 * args.live_per_rank,
            oracle_unique_states=len(children), parents_sha256=digest(parents.tobytes()),
            generators_sha256=digest(generators.tobytes()), goal_sha256=digest(goal.tobytes()),
            source_sha256={str(path.relative_to(ROOT)): digest(path.read_bytes()) for path in files})
        save()
        if args.prepare_only:
            return
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct local v5e chips')
        report['runtime'] = {'backend': 'tpu', 'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        report['status'] = 'running'
        save()
        start = time.perf_counter()
        result = search_model_frontiers(parents=parents,
            counts=counts, generators=generators, central=goal, zobrist=zobrist,
            weights=weights, architecture=arch, resident_shards=4,
            beam_width=4 * args.capacity, max_depth=3, parent_batch=16, inference_batch=128,
            bank_capacity=args.bank_capacity, devices=devices, solution_mode='collect',
            collect_extra_depths=1, max_collected_solutions=32, experimental_depth_stop=False,
            experimental_ring_slots=4, experimental_live_schedule=True,
            experimental_bounded_live_loop=True, experimental_tiled_transport=True,
            experimental_pipeline_tiles=True, experimental_split_peer_transport=True,
            experimental_prefetch_score_groups=True, experimental_split_peer_score_overlap=True,
            experimental_independent_s2=True, experimental_split_peer_s2_overlap=bool(args.s2_overlap),
            experimental_scatter_histogram=True,
            pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                                bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
        report['search_seconds_with_compile'] = time.perf_counter() - start
        if (result.status != 'solved' or result.depth != 2 or result.collection_status != 'window_reached'
                or result.solution is None or len(result.solution.moves) != 1):
            raise AssertionError('collection failed to continue through the second depth')
        paths = set()
        for path in result.solutions:
            if path.origin_rank not in range(4) or path.origin_parent != 0:
                raise AssertionError('unexpected solution root')
            state = parents[path.origin_rank, path.origin_parent]
            for move in path.moves:
                state = state[generators[move]]
            np.testing.assert_array_equal(state, goal)
            paths.add((path.origin_rank, path.origin_parent, tuple(path.moves)))
        if len(paths) != len(result.solutions):
            raise AssertionError('duplicate solution')
        if any((rank, 0, (1,)) not in paths for rank in range(4)):
            raise AssertionError('one-step solution missing on a rank')
        if not {(0, 1), (1, 0)}.issubset({moves for _, _, moves in paths}):
            raise AssertionError('expected two-step solutions missing')
        history_hashes, frontier_hashes, replayed = check_history_and_frontier(
            result, parents, generators, children, args.live_per_rank)
        report.update(status='passed', depth=result.depth, collection_status=result.collection_status,
            final_counts=list(map(int, result.counts)), replayed_winners=replayed,
            frontier_sha256=frontier_hashes, history_sha256=history_hashes,
            solutions=[{'origin_rank': rank, 'origin_parent': parent, 'moves': list(moves)}
                       for rank, parent, moves in sorted(paths)])
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
