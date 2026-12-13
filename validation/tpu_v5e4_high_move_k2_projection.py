"""Check long K2 suffix projections with high move IDs on physical v5e.

This isolates the K2 projection kernel. It is not a full search, NCCL test or
performance benchmark. Expected permutations are composed independently on
the host for 128 selected suffixes of length up to three.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table


def fixture(moves, radius):
    rng = np.random.default_rng(2026111524 + moves)
    generators = np.array([rng.permutation(128) for _ in range(moves)], np.int32)
    table = prepare_k2_suffix_table(move_count=moves, radius=radius,
                                    max_count=sum(moves**k for k in range(radius + 1)))
    ids = [0, 1, moves, 1 + moves + 31 * moves + 32,
           1 + moves + (moves - 1) * moves + (moves - 2)]
    if radius == 3:
        ids += [1 + moves + moves**2 + 33 * moves**2 + 32 * moves + 31,
                1 + moves + moves**2 + 32 * moves**2 + 31 * moves + 33]
    ids.extend(rng.choice(table.count, 128 - len(ids), replace=False).tolist())
    selected = np.asarray(ids, dtype=np.int64)
    words = np.array(table.words[:, selected], copy=True)
    expected = np.empty((128, 128), np.int32)
    max_move = 0
    for column in range(128):
        value = int(words[0, column]) | int(words[1, column]) << 32
        length = int(words[2, column])
        sequence = [(value >> (8 * step)) & 255 for step in range(length)]
        assert all(0 <= move < moves for move in sequence)
        max_move = max(max_move, *sequence) if sequence else max_move
        composed = np.arange(128, dtype=np.int32)
        for move in sequence:
            composed = composed[generators[move]]
        expected[:, column] = composed
    assert max_move >= moves - 2
    return generators, words, expected, ids


def run():
    import jax
    import jax.numpy as jnp
    from tpu_beam_search.beam_suffix_projection_tiled import pallas_tiled_suffix_projection

    devices = tuple(jax.local_devices(backend='tpu'))
    assert len(devices) == len(set(devices)) == 4
    assert all(d.device_kind == 'TPU v5 lite' for d in devices)
    results = []
    for moves, radius in ((34, 3), (255, 2)):
        generators, words, expected, ids = fixture(moves, radius)
        call = jax.jit(lambda g, w: pallas_tiled_suffix_projection(g, w, count=128,
                                                                   interpret=False))
        for device in devices:
            start = time.perf_counter()
            actual = call(jax.device_put(generators, device), jax.device_put(words, device))
            np.testing.assert_array_equal(np.asarray(actual), expected)
            results.append({'moves': moves, 'radius': radius, 'device': device.id,
                'suffixes': 128, 'projection_positions': 128 * 128,
                'input_sha256': sha256(generators.tobytes() + words.tobytes()).hexdigest(),
                'output_sha256': sha256(expected.tobytes()).hexdigest(),
                'seconds_with_compile': time.perf_counter() - start})
    sources = [ROOT / 'src/tpu_beam_search/beam_suffix_projection_tiled.py',
               ROOT / 'src/tpu_beam_search/beam_suffix_table.py', Path(__file__)]
    return {'status': 'passed', 'scope': __doc__, 'cases': results,
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources},
        'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices],
        'jax_version': jax.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        if args.prepare_only:
            for moves, radius in ((34, 3), (255, 2)):
                _, _, expected, _ = fixture(moves, radius)
                print(f'{moves} moves, radius {radius}: {expected.shape} host positions')
            return
        if args.output is None:
            parser.error('--output required')
        result = run()
    except Exception:
        result = {'status': 'failed', 'scope': __doc__, 'traceback': traceback.format_exc()}
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
