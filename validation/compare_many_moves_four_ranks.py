"""CUDA 129-move S2/S3 and four-rank interpreted Pallas fixed-score depth.

The CUDA adapter executes real pinned donor kernels on one local GPU, routing
each source-rank fixture separately with world_size=4. Pallas runs on four
simulated CPU devices with race-detecting Mosaic interpretation, including its
remote-DMA protocol, pressure service, final selection, and publication.
Neither side is an actual four-GPU/NCCL or physical-TPU measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
CUDA_ORACLE = ROOT / '.local/cuda_many_moves_4fad51/s2s3_route_oracle.exe'
MOVES, RANKS, BEAM, WIDTH = 129, 4, 64, 128


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = list((ROOT / 'src/tpu_beam_search').glob('beam_*.py'))
    paths += [ROOT / 'src/tpu_beam_search/native_artifacts.py',
              ROOT / 'src/tpu_beam_search/tpu_layout.py', Path(__file__),
              ROOT / 'validation/cuda_multidepth/s2s3_route_oracle.cu',
              ROOT / 'validation/cuda_multidepth/build_many_moves.cmd',
              ROOT / '.local/multigpu-4fad51-source/cuda/stream2.cu',
              ROOT / '.local/multigpu-4fad51-source/cuda/stream3.cu', CUDA_ORACLE]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def fixture():
    from tpu_beam_search.native_artifacts import make_zobrist_words

    rng = np.random.default_rng(2026111501)
    parents = np.zeros((RANKS, 1, WIDTH), np.uint8)
    parents[0, 0, :16] = np.arange(16, dtype=np.uint8)
    parents[1] = parents[0]
    parents[2, 0, :16] = rng.permutation(16)
    counts = np.array([1, 1, 1, 0], np.uint32)
    generators = np.broadcast_to(np.arange(WIDTH, dtype=np.int32), (MOVES, WIDTH)).copy()
    generators[:128, :16] = np.array([rng.permutation(16) for _ in range(128)])
    generators[128] = generators[0]  # identical hash on opposite sides of the S3 split
    goal = parents[0, 0].copy()
    goal[:16] = goal[:16][::-1]
    children = parents[:, 0, generators]
    assert all(not np.array_equal(child, goal) for rank in range(3) for child in children[rank])
    assert len({row.tobytes() for row in children[0, :128]}) == 128
    assert len({row.tobytes() for row in children[2, :128]}) == 128
    assert not ({row.tobytes() for row in children[0, :128]}
                & {row.tobytes() for row in children[2, :128]})
    scores = np.full((RANKS, 256), 240, np.uint32)
    scores[0, 1:128] = np.arange(21, 148, dtype=np.uint32)
    scores[1, 1:128] = np.arange(31, 158, dtype=np.uint32)
    scores[2, :129] = 180 + np.arange(129, dtype=np.uint32) % 50
    scores[0, 0], scores[0, 128] = 160, 0
    scores[1, 0], scores[1, 128] = 159, 2
    scores[2, 127] = 1
    return dict(parents=parents, counts=counts, generators=generators, goal=goal,
                zobrist=make_zobrist_words(16, 16, seed=2026111502), scores=scores)


def state_hash(state, table):
    return tuple(map(int, np.bitwise_xor.reduce(table[:, np.arange(WIDTH) * 16 + state], axis=1)))


def owner_for(words):
    # Independent scalar implementation of the donor's fixed routing mix.
    mask = (1 << 64) - 1
    def mix(value):
        value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & mask
        value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & mask
        return value ^ (value >> 31)
    lo = words[0] | words[1] << 32
    hi = words[2] | words[3] << 32
    rotate = ((hi << 32) | (hi >> 32)) & mask
    return mix(lo ^ rotate ^ 0x243f6a8885a308d3
               ^ mix((hi + 0x9e3779b97f4a7c15) & mask)) % RANKS


def candidate_rows(data, rank):
    groups = {}
    if not data['counts'][rank]:
        return groups
    for move in range(MOVES):
        state = data['parents'][rank, 0, data['generators'][move]]
        key = state_hash(state, data['zobrist'])
        order = (int(data['scores'][rank, move]), move)
        route = (rank << 16) | (owner_for(key) << 8) | move
        row = (*key, 0, 0, order[0], route)
        if key not in groups or order < groups[key][0]:
            groups[key] = (order, row)
    return {key: row for key, (_, row) in groups.items()}


def cuda_input(data, rank):
    table = np.zeros((WIDTH, WIDTH, 4), dtype='<u4')
    table[:, :16, :] = data['zobrist'].reshape(4, WIDTH, 16).transpose(1, 2, 0)
    return (b'TBSDEP01' + struct.pack('<4I', 1, int(data['counts'][rank]), 1, 1)
            + data['parents'][rank].tobytes() + data['generators'].astype(np.uint8).tobytes()
            + data['goal'].tobytes() + table.tobytes()
            + data['scores'][rank, :MOVES].astype('<u4').tobytes())


def capture(directory):
    directory.mkdir(parents=True, exist_ok=False)
    data = fixture()
    np.savez_compressed(directory / 'fixture.npz', **data)
    results = []
    for rank in range(RANKS):
        path = directory / f'rank-{rank}-input.bin'
        path.write_bytes(cuda_input(data, rank))
        process = subprocess.run([str(CUDA_ORACLE), str(path), str(rank)],
                                 check=True, capture_output=True, text=True)
        parsed = json.loads(process.stdout)
        (directory / f'rank-{rank}-cuda.json').write_text(
            json.dumps(parsed, indent=2) + '\n', encoding='utf-8')
        batch = parsed['batches'][0]
        assert len(batch['hashes']) == int(data['counts'][rank]) * MOVES
        expected_hashes = [state_hash(data['parents'][rank, 0, data['generators'][m]], data['zobrist'])
                           for m in range(MOVES)] if data['counts'][rank] else []
        assert list(map(tuple, batch['hashes'])) == expected_hashes
        assert batch['solved_count'] == batch['solved_overflow'] == 0
        rows = [tuple(map(int, row)) for row in batch['records'] + batch['remote']]
        expected = candidate_rows(data, rank)
        assert len(rows) == len(expected)
        assert {row[:4]: row for row in rows} == expected
        results.append({'rank': rank, 'candidates': len(expected_hashes),
                        'unique': len(expected), 'local': len(batch['records']),
                        'remote': len(batch['remote'])})
        print('CUDA rank', rank, results[-1], flush=True)
    assert candidate_rows(data, 0)[state_hash(data['parents'][0, 0, data['generators'][0]],
                                               data['zobrist'])][-1] & 255 == 128
    files = sorted(p for p in directory.iterdir() if p.is_file())
    receipt = {'scope': 'actual CUDA S2/S3 on one GPU with four virtual rank inputs; no NCCL',
               'cuda_commit': '4fad51d7a9dfccb5938ca1a1249f3d6e2b95f494',
               'counts': results, 'files_sha256': {p.name: sha(p) for p in files},
               'source_sha256': source_hashes()}
    (directory / 'cuda-capture.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print('CUDA capture verified against independent scalar hash and S3 oracle', flush=True)


def replay(directory):
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call
    from tpu_beam_search.beam_final_publication import (PublishedBeamDepth, commit_final_epoch_states,
                                                        split_sharded_final_epoch_states)
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_beam_search.beam_search_api import _empty_depth_inputs

    receipt = json.loads((directory / 'cuda-capture.json').read_text(encoding='utf-8'))
    if receipt['source_sha256'] != source_hashes():
        raise ValueError('sources or CUDA executable changed after capture')
    for name, digest in receipt['files_sha256'].items():
        if sha(directory / name) != digest:
            raise ValueError(f'captured input or CUDA response changed: {name}')
    with np.load(directory / 'fixture.npz', allow_pickle=False) as loaded:
        data = {key: loaded[key] for key in loaded.files}
    devices = tuple(jax.local_devices(backend='cpu'))
    if len(devices) != RANKS or len(set(devices)) != RANKS:
        raise RuntimeError('start with JAX_NUM_CPU_DEVICES=4')

    # The native CUDA S3 calls deduplicated each entire 129-candidate batch.
    # Merge across source ranks with donor S4 ordering, then select the beam.
    winners = {}
    for rank in range(RANKS):
        batch = json.loads((directory / f'rank-{rank}-cuda.json').read_text())['batches'][0]
        for raw in batch['records'] + batch['remote']:
            row = tuple(map(int, raw))
            key = row[:4]
            order = (row[6], row[4] | row[5] << 32, row[7])
            if key not in winners or order < winners[key][0]:
                winners[key] = (order, row)
    ordered = sorted(winners.values(), key=lambda item: item[0])
    assert len(ordered) >= BEAM and len({order[0] for order, _ in ordered[:BEAM + 1]}) == BEAM + 1
    selected = {row[:4]: row for _, row in ordered[:BEAM]}
    cutoff = ordered[BEAM - 1][0][0]
    assert cutoff == 82
    assert any((row[7] & 255) == 128 for row in selected.values())
    assert any((row[7] >> 16) == 2 for row in selected.values())

    args = list(_empty_depth_inputs(data['parents'], data['counts'], data['generators'],
        data['goal'], data['zobrist'], bank_capacity=512, beam_width=BEAM, depth=1, bins=256))
    args.insert(5, data['scores'][:, None, None, :])
    args[-3][:, 0] = 2  # force exact request-2 pressure on both transport rounds
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, args[0])
    destination_specs = jax.tree.map(lambda _: part, args[-1])
    out_specs = FixedScoreDepthAttempt(state_specs, destination_specs, *(part,) * 6)
    run = make_fixed_score_depth_call(mesh, state_len=120, move_count=MOVES,
        parent_batch=1, bins=256, period=1000000, clean_ready_threshold=512,
        dirty_trigger=513, stream3_batch_candidates=128, recv_slot_capacity=384,
        interpret=pltpu.InterpretParams(detect_races=True), stop_on_found=False)

    def local(*values):
        values = jax.tree.map(lambda x: x[0], values)
        return jax.tree.map(lambda x: x[None], run(*values))

    mapped = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(state_specs, *(part,) * (len(args) - 2), destination_specs),
        out_specs=out_specs, check_vma=False))
    start = time.perf_counter()
    print('Compiling and executing 4-rank Pallas depth with forced pressure', flush=True)
    attempt = mapped(*args)
    jax.block_until_ready(attempt)
    errors = jax.device_get((attempt.candidates.error, attempt.final.error,
                             attempt.response_error, attempt.history_error))
    assert not any(np.any(error) for error in errors), errors
    target_rows, epochs, cutoffs, solved = jax.device_get((attempt.target_counts,
        attempt.candidates.streams.epoch, attempt.cutoff, attempt.candidates.solved_control))
    assert np.all(target_rows == target_rows[0]) and int(target_rows[0].sum()) == BEAM
    assert np.all(epochs[:, 1, 0] == 2), epochs[:, :, 0]
    assert np.all(cutoffs == cutoff), (cutoffs, cutoff)
    assert not solved[:, 0, 0].any()
    states = split_sharded_final_epoch_states(attempt.final, world_size=RANKS)
    current = PublishedBeamDepth(0, tuple(jnp.asarray(data['parents'][rank]) for rank in range(RANKS)),
                                 tuple(map(int, data['counts'])), RankHistoryStore(world_size=RANKS))
    result = commit_final_epoch_states(current, states_by_rank=states,
        target_counts=np.asarray(target_rows[0], np.uint32), move_count=MOVES, interpret=True)
    assert result.depth == 1 and sum(result.counts) == BEAM
    actual = {}
    for rank, count in enumerate(result.counts):
        rows = np.asarray(result.frontiers[rank])
        for index in range(count):
            entry = result.history.read_entry(rank, 0, index)
            source, move = entry.route_packed >> 16, entry.route_packed & 255
            expected_state = data['parents'][source, entry.parent_idx, data['generators'][move]]
            np.testing.assert_array_equal(rows[index], expected_state)
            key = state_hash(rows[index], data['zobrist'])
            assert key not in actual
            actual[key] = (entry.parent_idx, entry.route_packed)
    assert actual == {key: (row[4] | row[5] << 32, row[7]) for key, row in selected.items()}
    report = {'scope': 'four simulated CPU devices with race-detecting Pallas interpreter; '
                       'actual CUDA S2/S3 on one GPU and four virtual source ranks; '
                       'no physical TPU or NCCL',
              'status': 'passed', 'fixture_sha256': sha(directory / 'fixture.npz'),
              'cuda_capture_sha256': sha(directory / 'cuda-capture.json'),
              'source_sha256': source_hashes(), 'candidate_positions': 3 * MOVES,
              'cross_tile_duplicate': [0, 128], 'counts': list(result.counts),
              'pressure_updates_per_rank': epochs[:, 1, 0].tolist(), 'cutoff': int(cutoff),
              'selected': len(actual), 'seconds_with_compile': time.perf_counter() - start,
              'jax_version': jax.__version__}
    path = directory / 'four-rank-pallas.json'
    with path.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2)
        output.write('\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('capture', 'replay'))
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    (capture if args.mode == 'capture' else replay)(args.directory)


if __name__ == '__main__':
    main()
