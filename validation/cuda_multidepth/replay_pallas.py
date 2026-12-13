"""Replay the actual CUDA capture through the one-rank Pallas CPU interpreter.

The supplied fixed scores isolate search semantics from FP16/BF16 inference.
The Pallas path is interpreted on CPU: this does not test a physical TPU.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
from test_beam_candidate_round import fixture  # noqa: E402
from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call  # noqa: E402
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState  # noqa: E402
from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states  # noqa: E402
from tpu_beam_search.beam_history import RankHistoryStore, reconstruct_history  # noqa: E402
from tpu_beam_search.beam_stream2 import pallas_hash_goal  # noqa: E402

RUN = ROOT / 'test_results/cuda-multidepth-20261115'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logical_bank_union(streams):
    """Read the completed local S4 banks using their actual live counts."""
    controls = np.asarray(streams.controls)[0, :4, 0]
    assert not controls[2:].any(), ('banks still contain dirty records', controls)
    winners = {}
    for bank, count in zip((streams.a, streams.b), controls[:2], strict=True):
        for words in np.asarray(bank)[0, :, :int(count)].T:
            row = [int(x) for x in words]
            key = tuple(row[:4])
            order = (row[6], row[4] | (row[5] << 32), row[7])
            if key not in winners or order < winners[key][0]:
                winners[key] = (order, row)
    return [row for _, row in sorted(winners.values(), key=lambda item:
            (item[1][3], item[1][2], item[1][1], item[1][0]))]


def main():
    fixture_path = RUN / 'fixture.json'
    captured = json.loads(fixture_path.read_text(encoding='utf-8'))
    for depth in captured['depths']:
        for name, digest in depth['files_sha256'].items():
            if sha(RUN / name) != digest:
                raise ValueError(f'corrupted captured input/response: {name}')
    capacity, batch, beam_size = (captured[k] for k in ('capacity', 'batch', 'beam'))
    moves = jnp.asarray(captured['moves'], dtype=jnp.int32)
    central = jnp.asarray(captured['central'], dtype=jnp.uint8)
    zobrist = jnp.asarray(captured['zobrist'], dtype=jnp.uint32)
    initial = np.asarray(captured['depths'][0]['parents'], dtype=np.uint8)
    parents = jnp.asarray(initial)

    hash_call = jax.jit(lambda p, n: pallas_hash_goal(
        p, moves, central, zobrist, n, interpret=True))
    depth_call = jax.jit(make_fixed_score_depth_call(
        SimpleNamespace(size=1), state_len=120, move_count=2, parent_batch=batch,
        bins=8, period=1000000, clean_ready_threshold=128, dirty_trigger=129,
        stream3_batch_candidates=batch * 2, recv_slot_capacity=batch * 2,
        interpret=True))
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(beam_size)
    zero = jnp.zeros((1, 128), jnp.uint32)
    destination = FinalMaterializationState(
        jnp.zeros((128, 128), jnp.uint8), jnp.zeros((1, 5, 128), jnp.uint32),
        zero, jnp.zeros((2, 128), jnp.uint32), zero, jnp.zeros((2, 128), jnp.uint32), zero)
    current = PublishedBeamDepth(0, (parents,), (capacity,), RankHistoryStore(world_size=1))
    verified = []
    for depth in captured['depths']:
        number, count = depth['depth'], depth['count']
        assert current.depth == number - 1 and current.counts == (count,)
        np.testing.assert_array_equal(np.asarray(parents), depth['parents'])
        for expected in depth['batches']:
            base, live = expected['base'], expected['count']
            h, goal, valid = hash_call(parents[base:base + batch], jnp.asarray([live], jnp.uint32))
            np.testing.assert_array_equal(np.asarray(h)[:, :live * 2].T, expected['hashes'])
            assert not np.asarray(goal).any()
            np.testing.assert_array_equal(np.asarray(valid)[0], np.arange(128) < live * 2)
        print(f'depth={number}: CUDA and Pallas S2 hashes agree; compiling/running depth', flush=True)
        state, args = fixture()
        neutral = args[-1]
        native_scores = np.asarray(depth['scores'], dtype=np.uint32)
        scores = np.zeros((capacity // batch, 1, 128), np.uint32)
        for i in range(capacity // batch):
            scores[i, 0, :batch * 2] = native_scores[i * batch:(i + 1) * batch].reshape(-1)
        result = depth_call(state, parents, moves, central, zobrist, jnp.asarray(scores),
            jnp.asarray([count], jnp.uint32), jnp.asarray([number], jnp.uint32), beam,
            jnp.asarray([0], jnp.uint32), neutral, destination)
        jax.block_until_ready(result)
        for error in (result.candidates.error, result.final.error,
                      result.response_error, result.history_error):
            assert not np.asarray(error).any(), np.asarray(error)
        assert logical_bank_union(result.candidates.streams) == depth['cuda']['union'], number
        assert int(np.asarray(result.cutoff)[0]) == depth['cuda']['threshold']
        assert int(np.asarray(result.target_counts)[0]) == len(depth['cuda']['selected'])
        published = commit_final_epoch_states(current, states_by_rank=(result.final,),
            target_counts=result.target_counts, move_count=2, interpret=True)
        assert published.depth == number
        for target, row in enumerate(depth['cuda']['selected']):
            entry = published.history.read_entry(0, number - 1, target)
            assert (entry.parent_idx, entry.route_packed) == (row[4] | (row[5] << 32), row[7]), (
                number, target, entry, row)
            path = reconstruct_history(entry, depth=number, world_size=1, move_count=2,
                                       read_entry=published.history.read_entry)
            replay = initial[path.parent_indices[0]]
            for move in path.moves:
                replay = replay[np.asarray(moves)[move]]
            np.testing.assert_array_equal(replay, np.asarray(published.frontiers[0])[target])
        expected_frontier = np.asarray(depth['frontier'], dtype=np.uint8)
        np.testing.assert_array_equal(np.asarray(published.frontiers[0])[:capacity], expected_frontier)
        parents = published.frontiers[0][:capacity]
        current = published
        verified.append({'depth': number, 'parent_count': count,
                         'cutoff': int(np.asarray(result.cutoff)[0]),
                         'selected': int(np.asarray(result.target_counts)[0]),
                         'hashes': sum(len(b['hashes']) for b in depth['batches'])})
        print(f'depth={number}: full A/B union, cutoff, history, frontier and path replay agree', flush=True)
    receipt = {
        'scope': 'one-rank actual CUDA kernels vs Pallas CPU interpreter, fixed scores; '
                 'no NCCL, CUDA dispatcher, model inference or physical TPU',
        'fixture_sha256': sha(fixture_path), 'jax_version': jax.__version__,
        'replay_source_sha256': sha(Path(__file__)),
        'tpu_source_sha256': {p.name: sha(p) for p in sorted((ROOT / 'src/tpu_beam_search').glob('beam_*.py'))},
        'devices': [str(d) for d in jax.devices()], 'verified': verified,
    }
    with (RUN / 'pallas-replay-resident.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
