"""Real four-v5e search API: startup from one state and two-step replay."""
from hashlib import sha256
from importlib.metadata import version
import argparse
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
import tpu_v5e4_model_depth as fixture
from tpu_beam_search.beam_search_api import search_model_frontiers


def make_case(values, case):
    """Make valid, distinct roots while retaining a unique two-step target."""
    generators = values[2][0]
    start = values[1][2, 0].copy()
    goal = start[generators[1]][generators[1]]
    parents = np.zeros_like(values[1])
    counts = values[6][:, 0].copy()
    if case == 'one_parent_three_empty_ranks':
        parents[0, 0] = start
        counts[:] = [1, 0, 0, 0]
    elif case == 'full_frontier':
        # All distractors have a high-scoring prefix and a shuffled tail.
        # The 0 among the first three positions makes their two moves differ.
        # The special two-step root keeps a strictly better model score.
        pool = list(map(int, goal[:fixture.ARCH.STATE_LEN]))
        prefix = (1, 1, 0, 1, 1, 1, 1, 1)
        for value in prefix:
            pool.remove(value)
        rng = np.random.default_rng(20261115)
        for rank in range(4):
            for index in range(int(counts[rank])):
                parents[rank, index, :8] = prefix
                parents[rank, index, 8:fixture.ARCH.STATE_LEN] = rng.permutation(pool)
        parents[2, 0] = start
    else:
        raise ValueError('unsupported search API fixture case')
    if any(np.array_equal(parents[r, p, move], goal)
            for r in range(4) for p in range(int(counts[r])) for move in generators):
        raise AssertionError('fixture contains a one-step goal')
    return parents, counts, generators, start, goal


def history_layer_states(history, layer, initial, generators):
    states = set()
    for rank in range(4):
        for target in range(128):
            try:
                cursor = history.read_entry(rank, layer, target)
            except IndexError:
                break
            moves = []
            for remaining in range(layer + 1, 0, -1):
                moves.append(cursor.route_packed & 255)
                source = cursor.route_packed >> 16
                if remaining > 1:
                    cursor = history.read_entry(source, remaining - 2, cursor.parent_idx)
            value = initial[source, cursor.parent_idx].copy()
            for move in reversed(moves):
                value = value[generators[move]]
            states.add(bytes(value))
    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    report = {'status': 'initializing', 'events': []}

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if len(devices) != 4 or len({d.id for d in devices}) != 4:
            raise RuntimeError(f'expected four physical devices: {devices}')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'),
            'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        values = fixture.make_fixture()
        zobrist = values[4][0]
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve(),
            ROOT / 'validation/tpu_v5e4_model_depth.py', ROOT / 'validation/tpu_v5e4_fixed_depth.py']
        report['source_sha256'] = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked}
        for case in ('one_parent_three_empty_ranks', 'full_frontier'):
            parents, counts, generators, start, goal = make_case(values, case)
            report['status'] = 'running_' + case
            save()
            started = time.perf_counter()
            result = search_model_frontiers(parents=parents, counts=counts, generators=generators,
                central=goal, zobrist=zobrist, weights=fixture.model_weights(), architecture=fixture.ARCH,
                beam_width=80, max_depth=2, parent_batch=16, bank_capacity=128,
                devices=devices, pallas_options=fixture.TILES)
            assert result.status == 'solved' and result.depth == 2
            solution = result.solution
            state = parents[solution.origin_rank, solution.origin_parent].copy()
            for move in solution.moves:
                state = state[generators[move]]
            np.testing.assert_array_equal(state, goal)
            observed = history_layer_states(result.published.history, 0, parents, generators)
            if case == 'one_parent_three_empty_ranks':
                expected = {bytes(start[move]) for move in generators}
                assert observed == expected and len(observed) == 2
                observed2 = history_layer_states(result.published.history, 1, parents, generators)
                expected2 = {bytes(np.frombuffer(state, np.uint8)[move])
                             for state in expected for move in generators}
                assert observed2 == expected2 and len(observed2) == 3
            report['events'].append({'case': case, 'status': result.status, 'depth': result.depth,
                'first_layer_unique': len(observed), 'final_counts': list(result.counts),
                'solution_moves': list(solution.moves), 'origin_rank': solution.origin_rank,
                'origin_parent': solution.origin_parent, 'seconds_with_compile': time.perf_counter()-started})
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
