"""Replay a source-pinned, 129-move CUDA oracle on four physical v5e devices.

The CUDA source ranks and owner unions were run serially on one local GPU;
global top-k is selected on the host. This test compares the actual TPU
fixed-score depth, transport, request-2 pressure and publication to those
results, including a duplicate across the 128-candidate S3 split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
RANKS, MOVES, BEAM, WIDTH = 4, 129, 64, 128


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_hash(state, table):
    return tuple(map(int, np.bitwise_xor.reduce(table[:, np.arange(WIDTH) * 16 + state], axis=1)))


def checked_fixture(directory):
    capture_path = directory / 'cuda-capture.json'
    union_path = directory / 'cuda-union-four-owners.json'
    capture = json.loads(capture_path.read_text(encoding='utf-8'))
    union = json.loads(union_path.read_text(encoding='utf-8'))
    assert union['cuda_capture_sha256'] == sha(capture_path)
    assert union['fixture_sha256'] == sha(directory / 'fixture.npz')
    for name, digest in capture['files_sha256'].items():
        assert sha(directory / name) == digest, name
    with np.load(directory / 'fixture.npz', allow_pickle=False) as loaded:
        data = {name: loaded[name] for name in loaded.files}
    rows = [tuple(map(int, row)) for row in union['global_selected']]
    selected = {row[:4]: row for row in rows}
    assert len(rows) == len(selected) == BEAM
    assert union['global_cutoff'] == rows[-1][6] == 82
    assert len({row[6] for row in rows}) == BEAM
    assert any(row[7] & 255 == 128 for row in rows)
    assert data['counts'].tolist() == [1, 1, 1, 0]
    assert np.array_equal(data['generators'][0], data['generators'][128])
    return data, selected, {'fixture_sha256': sha(directory / 'fixture.npz'),
        'cuda_capture_sha256': sha(capture_path), 'cuda_union_sha256': sha(union_path)}


def run(directory):
    import jax
    import jax.numpy as jnp
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call
    from tpu_beam_search.beam_final_publication import (PublishedBeamDepth, commit_final_epoch_states,
                                                        split_sharded_final_epoch_states)
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_beam_search.beam_search_api import _empty_depth_inputs

    data, selected, hashes = checked_fixture(directory)
    devices = tuple(jax.local_devices(backend='tpu'))
    assert len(devices) == RANKS and len(set(devices)) == RANKS, devices
    assert all(device.device_kind == 'TPU v5 lite' for device in devices), devices
    args = list(_empty_depth_inputs(data['parents'], data['counts'], data['generators'],
        data['goal'], data['zobrist'], bank_capacity=512, beam_width=BEAM, depth=1, bins=256))
    args.insert(5, data['scores'][:, None, None, :])
    args[-3][:, 0] = 2
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, args[0])
    destination_specs = jax.tree.map(lambda _: part, args[-1])
    out_specs = FixedScoreDepthAttempt(state_specs, destination_specs, *(part,) * 6)
    depth = make_fixed_score_depth_call(mesh, state_len=120, move_count=MOVES,
        parent_batch=1, bins=256, period=1000000, clean_ready_threshold=512,
        dirty_trigger=513, stream3_batch_candidates=128, recv_slot_capacity=384,
        interpret=False, stop_on_found=False)

    def local(*values):
        values = jax.tree.map(lambda x: x[0], values)
        return jax.tree.map(lambda x: x[None], depth(*values))

    mapped = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(state_specs, *(part,) * (len(args) - 2), destination_specs),
        out_specs=out_specs, check_vma=False))
    start = time.perf_counter()
    print('Compiling and executing 129-move depth on four physical TPU v5e chips', flush=True)
    attempt = mapped(*args)
    jax.block_until_ready(attempt)
    errors = jax.device_get((attempt.candidates.error, attempt.final.error,
                             attempt.response_error, attempt.history_error))
    assert not any(np.any(error) for error in errors), errors
    target_rows, epochs, cutoffs, solved = jax.device_get((attempt.target_counts,
        attempt.candidates.streams.epoch, attempt.cutoff, attempt.candidates.solved_control))
    assert np.all(target_rows == target_rows[0]) and int(target_rows[0].sum()) == BEAM
    assert np.all(epochs[:, 1, 0] == 2), epochs[:, :, 0]
    assert np.all(cutoffs == 82), cutoffs
    assert not solved[:, 0, 0].any()
    states = split_sharded_final_epoch_states(attempt.final, world_size=RANKS)
    current = PublishedBeamDepth(0, tuple(jnp.asarray(data['parents'][rank]) for rank in range(RANKS)),
                                 tuple(map(int, data['counts'])), RankHistoryStore(world_size=RANKS))
    result = commit_final_epoch_states(current, states_by_rank=states,
        target_counts=np.asarray(target_rows[0], np.uint32), move_count=MOVES, interpret=False)
    assert result.depth == 1 and sum(result.counts) == BEAM
    actual = {}
    for rank, count in enumerate(result.counts):
        for index in range(count):
            row = np.asarray(result.frontiers[rank][index])
            entry = result.history.read_entry(rank, 0, index)
            source, move = entry.route_packed >> 16, entry.route_packed & 255
            np.testing.assert_array_equal(row, data['parents'][source, entry.parent_idx,
                                                            data['generators'][move]])
            key = state_hash(row, data['zobrist'])
            assert key not in actual
            actual[key] = (entry.parent_idx, entry.route_packed)
    assert actual == {key: (row[4] | row[5] << 32, row[7]) for key, row in selected.items()}
    sources = sorted((ROOT / 'src/tpu_beam_search').glob('beam_*.py'))
    sources += [ROOT / 'src/tpu_beam_search/native_artifacts.py',
                ROOT / 'src/tpu_beam_search/tpu_layout.py', Path(__file__)]
    return {'status': 'passed', 'scope': __doc__, **hashes,
            'source_sha256': {str(path.relative_to(ROOT)): sha(path) for path in sources},
            'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices],
            'jax_version': jax.__version__, 'candidate_positions': 3 * MOVES,
            'cross_tile_duplicate': [0, 128], 'counts': list(result.counts),
            'pressure_updates_per_rank': epochs[:, 1, 0].tolist(), 'cutoff': 82,
            'selected': len(actual), 'seconds_with_compile': time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify-inputs', action='store_true')
    args = parser.parse_args()
    if args.verify_inputs:
        _, selected, hashes = checked_fixture(args.directory)
        print(json.dumps({'status': 'verified', 'selected': len(selected), **hashes}))
        return
    if args.output is None:
        parser.error('--output is required when running on TPU')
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
