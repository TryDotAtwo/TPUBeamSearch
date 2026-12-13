"""Compare real four-v5e multi-depth searches with and without host staging.

The independent oracle generates all children of the input roots. Both moves
are identity/swap, so every later reachable state is already in that set.
The measured calls include all history validation and, potentially, JAX
compilation/cache loading. Host timestamp overlap does not prove TPU DMA overlap.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import threading
import time
import traceback

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
import tpu_v5e4_collect_search as fixture
import tpu_beam_search.beam_final_publication as publication
import tpu_beam_search.beam_search_api as api
from tpu_beam_search.native_artifacts import make_zobrist_words


def make_case(live, capacity):
    arch, parents, generators, goal, weights, _ = fixture.fixture(live, capacity)
    # Remove the deliberately reachable root from the collection fixture.
    parents[:, 0] = parents[:, 1]
    assert not np.any(np.all(parents[:, :live, 2:16] == goal[2:16], axis=2))
    expected = {bytes(parent[move]) for rank in parents for parent in rank[:live]
                for move in generators}
    assert bytes(goal) not in expected
    return arch, parents, generators, goal, weights, expected


def inspect_result(result, parents, generators, expected):
    assert result.status == 'depth_limit' and result.depth == 3
    assert result.solution is None and result.published.depth == 3
    history = result.published.history
    frontiers = tuple(np.asarray(value) for value in jax.device_get(result.published.frontiers))
    states = set()
    history_hash = sha256()
    for rank, count in enumerate(result.counts):
        for layer in history._layers[rank]:
            history_hash.update(layer[0].tobytes())
            history_hash.update(layer[1].tobytes())
        for target in range(count):
            cursor = history.read_entry(rank, 2, target)
            moves = []
            for remaining in range(3, 0, -1):
                moves.append(cursor.route_packed & 255)
                source = cursor.route_packed >> 16
                if remaining > 1:
                    cursor = history.read_entry(source, remaining - 2, cursor.parent_idx)
            state = parents[source, cursor.parent_idx].copy()
            for move in reversed(moves):
                state = state[generators[move]]
            np.testing.assert_array_equal(state, frontiers[rank][target])
            states.add(bytes(state))
    if states != expected or sum(result.counts) != len(expected):
        raise AssertionError('final frontier differs from independent reachable-state oracle')
    return {'counts': list(result.counts), 'unique_states': len(states),
            'state_set_sha256': sha256(b''.join(sorted(states))).hexdigest(),
            'history_sha256': history_hash.hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--live-per-rank', type=int, default=8192)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    report = {'status': 'initializing', 'runs': []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.output)

    save()
    try:
        capacity = 2 * args.live_per_rank
        arch, parents, generators, goal, weights, expected = make_case(args.live_per_rank, capacity)
        files = sorted((ROOT / 'src/tpu_beam_search').glob('*.py')) + [
            Path(__file__).resolve(), ROOT / 'validation/tpu_v5e4_collect_search.py']
        report.update(status='prepared', parent_capacity=capacity,
            live_per_rank=args.live_per_rank, initial_candidate_slots=8 * args.live_per_rank,
            expected_unique_states=len(expected),
            input_sha256=sha256(parents.tobytes()).hexdigest(),
            source_sha256={str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                           for path in files})
        save()
        if args.prepare_only:
            return
        devices = jax.local_devices(backend='tpu')
        if len(devices) != 4 or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices):
            raise RuntimeError('expected four physical v5e devices')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        jax.config.update('jax_compilation_cache_dir', '/opt/tpu-beam-run/jax-cache')
        jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)

        events, lock = [], threading.Lock()
        def event(name):
            with lock:
                events.append({'name': name, 'ns': time.perf_counter_ns(),
                               'thread': threading.current_thread().name})

        original_commit = publication.commit_final_publication
        def timed_commit(*a, **kw):
            event('history_commit_start')
            try:
                return original_commit(*a, **kw)
            finally:
                event('history_commit_end')
        publication.commit_final_publication = timed_commit

        class JaxProbe:
            def __getattr__(self, name):
                return getattr(jax, name)
            def jit(self, *a, **kw):
                compiled = jax.jit(*a, **kw)
                def call(*values):
                    event('depth_dispatch_start')
                    result = compiled(*values)
                    event('depth_dispatch_return')
                    return result
                return call
            def device_get(self, values):
                controls = (isinstance(values, tuple) and len(values) == 5
                            and isinstance(values[0], tuple) and len(values[0]) == 4)
                if controls:
                    event('depth_control_wait_start')
                try:
                    return jax.device_get(values)
                finally:
                    if controls:
                        event('depth_control_wait_end')
        api.jax = JaxProbe()
        options = dict(parents=parents, counts=np.full(4, args.live_per_rank, np.uint32),
            generators=generators, central=goal, zobrist=make_zobrist_words(16, 16, seed=20261119),
            weights=weights, architecture=arch, beam_width=4 * capacity, max_depth=3,
            parent_batch=16, bank_capacity=max(16384, capacity), devices=devices,
            pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128,
                bn_hidden=256, bk_residual=128, bn_residual=256, bk_output=128, bn_output=256),
            experimental_ring_slots=4, experimental_live_schedule=True,
            experimental_tiled_transport=True)
        for label, asynchronous in [('baseline_first', False), ('async_first', True),
                                    ('baseline_repeat', False), ('async_repeat', True)]:
            report['status'] = 'running_' + label
            save()
            events.clear()
            start = time.perf_counter()
            result = api.search_model_frontiers(**options, experimental_async_history=asynchronous)
            seconds = time.perf_counter() - start
            result_info = inspect_result(result, parents, generators, expected)
            report['runs'].append({'case': label, 'async_history': asynchronous,
                'search_seconds_including_possible_compile': seconds,
                'result': result_info, 'host_events': list(events)})
            save()
        reference = report['runs'][0]['result']
        if any(run['result'] != reference for run in report['runs'][1:]):
            raise AssertionError('history or frontier differs between repeated searches')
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
