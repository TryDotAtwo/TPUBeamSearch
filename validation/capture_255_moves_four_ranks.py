"""Capture four virtual CUDA ranks with 255 moves and two cross-tile duplicates."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'validation'))
import compare_many_moves_four_ranks as base  # noqa: E402


def fixture():
    from tpu_beam_search.native_artifacts import make_zobrist_words

    rng = np.random.default_rng(2026111513)
    parents = np.zeros((4, 1, 128), np.uint8)
    parents[0, 0, :16] = np.arange(16, dtype=np.uint8)
    parents[1] = parents[0]
    parents[2, 0, :16] = rng.permutation(16)
    counts = np.array([1, 1, 1, 0], np.uint32)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (255, 128)).copy()
    generators[:, :16] = np.array([rng.permutation(16) for _ in range(255)])
    generators[128] = generators[0]
    generators[254] = generators[1]
    children = parents[:, 0, generators]
    assert all(len({row.tobytes() for row in children[rank]}) == 253 for rank in range(3))
    assert not ({row.tobytes() for row in children[0]} & {row.tobytes() for row in children[2]})
    goal = parents[0, 0].copy()
    goal[:16] = goal[:16][::-1]
    assert all(not np.array_equal(child, goal) for rank in range(3) for child in children[rank])
    scores = np.full((4, 256), 240, np.uint32)
    scores[0, 1:128] = np.arange(21, 148, dtype=np.uint32)
    scores[1, 1:128] = np.arange(31, 158, dtype=np.uint32)
    scores[2, :255] = 180 + np.arange(255, dtype=np.uint32) % 50
    scores[0, 0], scores[0, 128], scores[0, 254] = 160, 2, 0
    scores[1, 0], scores[1, 128], scores[1, 254] = 159, 4, 3
    scores[2, 253] = 1
    return dict(parents=parents, counts=counts, generators=generators, goal=goal,
                zobrist=make_zobrist_words(16, 16, seed=2026111514), scores=scores)


def source_hashes():
    paths = list((ROOT / 'src/tpu_beam_search').glob('beam_*.py'))
    paths += [ROOT / 'src/tpu_beam_search/native_artifacts.py',
              ROOT / 'src/tpu_beam_search/tpu_layout.py', Path(__file__),
              ROOT / 'validation/compare_many_moves_four_ranks.py',
              ROOT / 'validation/cuda_multidepth/s2s3_route_oracle.cu',
              ROOT / 'validation/cuda_multidepth/build_255_moves.cmd',
              ROOT / '.local/multigpu-4fad51-source/cuda/stream2.cu',
              ROOT / '.local/multigpu-4fad51-source/cuda/stream3.cu', base.CUDA_ORACLE]
    return {p.relative_to(ROOT).as_posix(): base.sha(p) for p in sorted(paths)}


if __name__ == '__main__':
    base.MOVES = 255
    base.CUDA_ORACLE = ROOT / '.local/cuda_255_moves_4fad51/s2s3_route_oracle.exe'
    base.fixture = fixture
    base.source_hashes = source_hashes
    base.capture(ROOT / 'test_results/many-moves-255-4rank-20261115a')
