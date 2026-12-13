"""Replay three sequential CUDA-oracle depths on four physical v5e devices.

The CUDA oracle uses serial virtual ranks on one GPU and a host global prefix.
This replay uses real four-v5e transport and carries the published frontier and
history between depths; it is not the full CUDA dispatcher or NCCL.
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
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'validation')]
RANKS, CAPACITY, BATCH, BEAM, WIDTH, DEPTHS = 4, 64, 4, 192, 128, 3


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked_fixture(directory):
    capture_path = directory / 'cuda-capture.json'
    capture = json.loads(capture_path.read_text(encoding='utf-8'))
    assert capture['status'] == 'passed' and capture['depths'] == DEPTHS
    assert capture['cuda_commit'] == '4fad51d7a9dfccb5938ca1a1249f3d6e2b95f494'
    assert capture['beam'] == BEAM and capture['capacity_per_rank'] == CAPACITY
    for name in ('fixture.npz', 'depths.json'):
        assert digest(directory / name) == capture['files_sha256'][name], name
    with np.load(directory / 'fixture.npz', allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    depths = json.loads((directory / 'depths.json').read_text(encoding='utf-8'))
    assert len(depths) == DEPTHS
    for depth, row in enumerate(depths, 1):
        assert row['depth'] == depth and len(row['selected']) == BEAM
        assert row['less'] + row['equal_kept'] == BEAM
        assert 0 < row['equal_kept'] < row['equal']
        if depth > 1:
            np.testing.assert_array_equal(data[f'd{depth}_parents'], data[f'd{depth-1}_frontier'])
        for rank in range(RANKS):
            for index in range(BEAM // RANKS):
                selected = row['selected'][rank * (BEAM // RANKS) + index]
                np.testing.assert_array_equal(data[f'd{depth}_history'][rank, index],
                                              [selected[4], selected[7]])
                source, move = selected[7] >> 16, selected[7] & 255
                expected = data[f'd{depth}_parents'][source, selected[4], data['moves'][move]]
                np.testing.assert_array_equal(data[f'd{depth}_frontier'][rank, index], expected)
    return data, depths, {'fixture_sha256': digest(directory / 'fixture.npz'),
                          'cuda_depths_sha256': digest(directory / 'depths.json'),
                          'cuda_capture_sha256': digest(capture_path)}


def packed_scores(scores):
    packed = np.zeros((RANKS, CAPACITY // BATCH, 1, WIDTH), np.uint32)
    for batch in range(CAPACITY // BATCH):
        packed[:, batch, 0, :BATCH * 2] = scores[:, batch * BATCH:(batch + 1) * BATCH].reshape(RANKS, -1)
    return packed


def run(directory):
    import jax
    import jax.numpy as jnp
    from tpu_beam_search.beam_final_publication import (PublishedBeamDepth, commit_final_epoch_states,
                                                        split_sharded_final_epoch_states)
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_v5e4_fixed_depth import build_args, make_call

    data, expected_depths, hashes = checked_fixture(directory)
    devices = tuple(jax.local_devices(backend='tpu'))
    assert len(devices) == len(set(devices)) == RANKS
    assert all(device.device_kind == 'TPU v5 lite' for device in devices)
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
    call = make_call(mesh, BATCH, 256, False)
    initial = data['d1_parents']
    current = PublishedBeamDepth(0, tuple(jax.device_put(initial[r], devices[r]) for r in range(RANKS)),
                                 tuple(map(int, data['d1_counts'])), RankHistoryStore(world_size=RANKS))
    parents = jax.make_array_from_single_device_arrays(
        initial.shape, sharding, [jax.device_put(initial[r:r + 1], devices[r]) for r in range(RANKS)])
    generators = np.broadcast_to(data['moves'], (RANKS, 2, WIDTH)).astype(np.int32).copy()
    central = np.broadcast_to(data['goal'], (RANKS, WIDTH)).copy()
    zobrist = np.broadcast_to(data['zobrist'], (RANKS, *data['zobrist'].shape)).copy()
    events = []
    started = time.perf_counter()
    for depth, expected in enumerate(expected_depths, 1):
        np.testing.assert_array_equal(np.asarray(parents), data[f'd{depth}_parents'])
        counts = np.asarray(current.counts, np.uint32)
        np.testing.assert_array_equal(counts, data[f'd{depth}_counts'])
        args = list(build_args(np.zeros_like(data[f'd{depth}_parents']), generators, central, zobrist,
                               packed_scores(data[f'd{depth}_scores']), counts[:, None],
                               BATCH, 256, BEAM, depth))
        args[1] = parents
        args[9][:, 0] = 2  # Exact request-2 on every batch, on every rank.
        print(f'physical TPU depth {depth}', flush=True)
        attempt = call(*args)
        jax.block_until_ready(attempt)
        errors = jax.device_get((attempt.candidates.error, attempt.candidates.stop,
                                 attempt.final.error, attempt.response_error, attempt.history_error))
        assert not any(np.any(value) for value in errors), errors
        target_rows, epochs, cutoff = jax.device_get((attempt.target_counts,
                                                       attempt.candidates.streams.epoch, attempt.cutoff))
        assert np.all(target_rows == target_rows[0])
        assert target_rows[0].tolist() == [BEAM // RANKS] * RANKS
        assert np.all(cutoff == expected['cutoff'])
        assert np.all(epochs[:, 1, 0] == CAPACITY // BATCH), epochs[:, :, 0]
        states = split_sharded_final_epoch_states(attempt.final, world_size=RANKS)
        current = commit_final_epoch_states(current, states_by_rank=states,
                    target_counts=np.asarray(target_rows[0], np.uint32), move_count=2, interpret=False)
        assert current.depth == depth
        for rank, count in enumerate(current.counts):
            np.testing.assert_array_equal(np.asarray(current.frontiers[rank])[:count],
                                          data[f'd{depth}_frontier'][rank, :count])
            for index in range(count):
                entry = current.history.read_entry(rank, depth - 1, index)
                assert [entry.parent_idx, entry.route_packed] == (
                    data[f'd{depth}_history'][rank, index].tolist())
        shards = [current.frontiers[r][:CAPACITY][None] for r in range(RANKS)]
        parents = jax.make_array_from_single_device_arrays(initial.shape, sharding, shards)
        events.append({'depth': depth, 'counts': list(current.counts),
                       'cutoff': int(expected['cutoff']),
                       'tie_boundary': {key: int(expected[key]) for key in ('less', 'equal', 'equal_kept')},
                       'pressure_updates_per_rank': epochs[:, 1, 0].astype(int).tolist(),
                       'matched_history_entries': int(sum(current.counts))})

    for rank in range(RANKS):
        for index in range(current.counts[rank]):
            source, parent, moves = rank, index, []
            for layer in range(DEPTHS - 1, -1, -1):
                entry = current.history.read_entry(source, layer, parent)
                moves.append(entry.route_packed & 255)
                source, parent = entry.route_packed >> 16, entry.parent_idx
            state = initial[source, parent]
            for move in reversed(moves):
                state = state[data['moves'][move]]
            np.testing.assert_array_equal(state, np.asarray(current.frontiers[rank][index]))
    tracked = sorted((ROOT / 'src/tpu_beam_search').glob('*.py'))
    tracked += [Path(__file__), ROOT / 'validation/tpu_v5e4_fixed_depth.py', ROOT / 'tests/test_beam_hash.py']
    return {'status': 'passed', 'scope': __doc__, **hashes,
            'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices],
            'jax_version': jax.__version__, 'beam': BEAM, 'events': events,
            'replayed_final_histories': BEAM, 'seconds_with_compile': time.perf_counter() - started,
            'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in tracked}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify-inputs', action='store_true')
    args = parser.parse_args()
    if args.verify_inputs:
        _, depths, hashes = checked_fixture(args.directory)
        print(json.dumps({'status': 'verified', 'depths': len(depths), **hashes}, indent=2))
        return
    if args.output is None:
        parser.error('--output is required for TPU execution')
    try:
        result = run(args.directory)
    except Exception:
        result = {'status': 'failed', 'scope': __doc__, 'traceback': traceback.format_exc()}
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
