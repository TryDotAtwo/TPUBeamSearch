"""Test native first-mode overflow behavior on four physical v5e chips."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import time

import jax
import numpy as np

from validation import tpu_v5e4_solved_capacity as fixture
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.native_artifacts import make_zobrist_words


def main():
    root = Path(__file__).resolve().parents[1]
    output = Path('/opt/tpu-beam-run/results/first-overflow.json')
    if output.exists():
        raise FileExistsError('use a fresh output path')
    devices = tuple(jax.local_devices(backend='tpu'))
    if (len(devices) != 4 or len(set(devices)) != 4 or jax.process_count() != 1
            or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
        raise RuntimeError('expected four distinct local v5e chips')
    arch, parents, generators, goal, weights = fixture.fixture(256)
    start = time.perf_counter()
    result = search_model_frontiers(parents=parents, counts=np.full(4, 256, np.uint32),
        generators=generators, central=goal, zobrist=make_zobrist_words(16, 16, seed=20261130),
        weights=weights, architecture=arch, beam_width=128, max_depth=1,
        parent_batch=32, inference_batch=128, bank_capacity=1024, resident_shards=2,
        solved_capacity=128, devices=devices, solution_mode='first',
        experimental_ring_slots=4, experimental_live_schedule=True, experimental_tiled_transport=True,
        pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128,
            bn_hidden=256, bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
    assert result.status == 'solved' and result.depth == 1
    assert result.solved_overflow_ranks == (0, 1, 2, 3)
    assert result.solved_attempted_counts == (256, 256, 256, 256)
    assert (result.solution.origin_rank, result.solution.origin_parent, result.solution.moves) == (0, 0, (0,))
    state = parents[result.solution.origin_rank, result.solution.origin_parent].copy()
    for move in result.solution.moves:
        state = state[generators[move]]
    np.testing.assert_array_equal(state, goal)
    tracked = sorted((root / 'src').rglob('*.py')) + [Path(__file__).resolve(),
        root / 'validation/tpu_v5e4_solved_capacity.py']
    report = {'status': 'passed', 'mode': 'first', 'solved_capacity_per_rank': 128,
        'attempted_counts': list(result.solved_attempted_counts),
        'overflow_ranks': list(result.solved_overflow_ranks),
        'solution_indices': list(result.solution.moves), 'origin_rank': result.solution.origin_rank,
        'origin_parent': result.solution.origin_parent, 'solution_replayed': True,
        'seconds_with_compile': time.perf_counter() - start,
        'runtime': {'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                    'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
        'source_sha256': {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
                          for path in tracked}}
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
