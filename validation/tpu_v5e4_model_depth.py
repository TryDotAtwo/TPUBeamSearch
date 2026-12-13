"""Four-v5e model -> bounded beam depth, goal collector and history replay.

The tiny deterministic model has a 128-wide hidden state and two move outputs.
It exercises the production 300*1024+1 score range, not a trained checkpoint.
"""
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'validation'))
import tpu_v5e4_fixed_depth as fixture
from tpu_beam_search.beam_candidate_round import CandidateRoundState
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt
from tpu_beam_search.beam_final_publication import (
    PublishedBeamDepth, commit_final_epoch_states, split_sharded_final_epoch_states)
from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore, reconstruct_history
from tpu_beam_search.beam_model_depth import make_model_score_depth_call, prepare_model_score_batches
from tpu_beam_search.beam_runner import StreamRoundState
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights

fixture.BINS = 300 * 1024 + 1
TILES = dict(bm=128, bk_input=128, bn_input=128, bk_hidden=128,
             bn_hidden=128, bk_residual=128, bn_residual=128,
             bk_output=128, bn_output=128)
ARCH = Stream1Architecture(STATE_LEN=120, STATE_STORAGE_LEN=128, NUM_CLASSES=5,
                           HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=2)


def model_weights():
    iw = np.zeros((600, 128), np.float32)
    for bit in range(8):
        iw[bit * 5 + 1, 0] = 2**bit / 256
    hw = np.zeros((128, 128), np.float32)
    hw[0, 0] = 1
    ow = np.zeros((128, 2), np.float32)
    ow[0] = 1
    arrays = (iw, np.zeros(128, np.float32), hw, np.zeros(128, np.float32),
              ow, np.array([0, 1 / 512], np.float32))
    a, b, c, d, e, f = (np.asarray(x, dtype=ml_dtypes.bfloat16) for x in arrays)
    return Stream1Weights(DenseWeights(a, b), DenseWeights(c, d), (), DenseWeights(e, f))


def independent_scores(parents):
    result = np.zeros((4, parents.shape[1] // 16, 1, 128), np.uint32)
    for rank in range(4):
        for parent in range(parents.shape[1]):
            code = sum((int(parents[rank, parent, bit]) == 1) * 2**bit for bit in range(8))
            for move in range(2):
                dot = np.float32(np.asarray(code / 256, dtype=ml_dtypes.bfloat16))
                q = np.float32(dot + np.float32(move / 512))
                result[rank, parent // 16, 0, (parent % 16) * 2 + move] = np.uint32(np.rint(q * 1024))
    return result


def make_fixture():
    values = list(fixture.make_inputs(parent_capacity=64, parent_batch=16,
                                      bank_capacity=128, beam_width=80))
    parents = values[1].copy()
    for rank in range(4):
        for parent in range(64):
            code = 4 * parent + rank
            parents[rank, parent, :8] = [(code >> bit) & 1 for bit in range(8)]
    parents[1, 0] = parents[0, 0]
    values[1] = parents
    values[3] = np.broadcast_to(parents[0, 0], (4, 128)).copy()
    values[5] = independent_scores(parents)
    return tuple(values)


def check_with_ties(attempt, values):
    """Check all strict winners and an admissible set at the cutoff."""
    _, parents, generators, _, zobrist, scores, counts, _, beam, _, _, _ = values
    best = {}
    for source in range(4):
        for parent in range(int(counts[source, 0])):
            for move in range(2):
                child = parents[source, parent, generators[source, move]]
                address = np.arange(128) * 5 + child.astype(np.int64)
                h = tuple(int(x) for x in np.bitwise_xor.reduce(zobrist[source][:, address], axis=1))
                lo, hi = h[0] | (h[1] << 32), h[2] | (h[3] << 32)
                owner = fixture.route_hash(lo, hi, fixture.SALT) % 4
                route = (source << 16) | (owner << 8) | move
                score = int(scores[source, parent // 16, 0, (parent % 16) * 2 + move])
                candidate = (score, parent, route, bytes(child))
                if h not in best or candidate[:3] < best[h][:3]:
                    best[h] = candidate
    width = int(beam[0, 0, 0])
    if len(best) < width:
        raise AssertionError('fixture has too few unique states')
    expected_scores = sorted(item[0] for item in best.values())[:width]
    for value in (attempt.candidates.error, attempt.candidates.stop, attempt.final.error,
                  attempt.response_error, attempt.history_error):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(attempt.cutoff[:, 0], expected_scores[-1])
    target_counts = np.asarray(attempt.target_counts)
    np.testing.assert_array_equal(target_counts, np.broadcast_to(target_counts[0], target_counts.shape))
    observed = []
    for dest, count in enumerate(target_counts[0]):
        for target in range(int(count)):
            lo, hi, route, target_in_record, valid = map(int, attempt.final.history[dest, 0, :, target])
            source, move = route >> 16, route & 255
            assert hi == 0 and valid == 1 and target_in_record == target
            assert source < 4 and move < 2 and lo < int(counts[source, 0])
            child = np.asarray(attempt.final.frontier[dest, target])
            np.testing.assert_array_equal(child, parents[source, lo, generators[source, move]])
            score = int(scores[source, lo // 16, 0, (lo % 16) * 2 + move])
            observed.append((score, lo, route, bytes(child)))
        np.testing.assert_array_equal(attempt.final.frontier[dest, int(count):], 0)
    assert len(observed) == width and len(set(observed)) == width
    assert set(observed) <= set(best.values())
    assert sorted(x[0] for x in observed) == expected_scores
    return {'winners': width, 'cutoff': expected_scores[-1],
            'target_counts': target_counts[0].astype(int).tolist()}


def check_solved(attempt, values):
    _, parents, generators, central, zobrist, _, counts, depth, _, _, _, _ = values
    totals = []
    for rank in range(4):
        expected = []
        for parent in range(int(counts[rank, 0])):
            for move in range(2):
                child = parents[rank, parent, generators[rank, move]]
                if np.array_equal(child, central[rank]):
                    address = np.arange(128) * 5 + child.astype(np.int64)
                    h = np.bitwise_xor.reduce(zobrist[rank][:, address], axis=1)
                    expected.append(tuple(map(int, [*h, parent, 0, 0,
                        (rank << 16) | (rank << 8) | move, int(depth[rank, 0]), 0])))
        ctl = np.asarray(attempt.candidates.solved_control[rank, :, 0])
        assert int(ctl[0]) == len(expected) and int(ctl[1]) == 0
        assert int(ctl[2]) == int(bool(expected)) and int(ctl[3]) == 0
        actual = [tuple(map(int, attempt.candidates.solved[rank, :, i])) for i in range(len(expected))]
        assert sorted(actual) == sorted(expected)
        totals.append(len(expected))
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-only', action='store_true')
    parser.add_argument('--publication', action='store_true')
    args = parser.parse_args()
    report = {'status': 'initializing', 'events': [], 'score_bins': fixture.BINS}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(args.output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError(f'expected four distinct v5e devices: {devices}')
        values = make_fixture()
        weights = jax.tree.map(lambda x: np.broadcast_to(x, (4, *x.shape)).copy(), model_weights())
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve(),
            ROOT / 'validation/tpu_v5e4_fixed_depth.py', ROOT / 'tests/test_beam_hash.py']
        report.update(runtime={'backend': 'tpu', 'jax': jax.__version__,
            'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
            'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
            initial_input_sha256=fixture.input_digest((values, weights)),
            source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked})
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)
        weight_specs = jax.tree.map(lambda _: part, weights)

        def local_score(parents, local_weights):
            return prepare_model_score_batches(parents[0],
                jax.tree.map(lambda x: x[0], local_weights), ARCH,
                parent_batch=16, pallas_options=TILES)[None]

        score_call = jax.jit(jax.shard_map(local_score, mesh=mesh,
            in_specs=(part, weight_specs), out_specs=part, check_vma=False))
        report['status'] = 'compiling_model'
        save()
        start = time.perf_counter()
        score_exe = score_call.lower(*jax.device_put((values[1], weights), sharding)).compile()
        report['model_compile_seconds'] = time.perf_counter() - start
        got = jax.device_get(score_exe(*jax.device_put((values[1], weights), sharding)))
        np.testing.assert_array_equal(got, values[5])
        report['events'].append({'case': 'production_model_scores', 'parents_per_rank': 64,
                                 'compared': 'every score key and padding'})
        if args.model_only:
            report['status'] = 'passed'
            return

        stream_specs = StreamRoundState(*(part,) * len(StreamRoundState._fields))
        candidate_specs = CandidateRoundState(stream_specs, *(part,) * 4)
        final_specs = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
        result_specs = FixedScoreDepthAttempt(candidate_specs, final_specs, *(part,) * 6)
        depth = make_model_score_depth_call(mesh, ARCH, parent_batch=16, bins=fixture.BINS,
            period=2**31, clean_ready_threshold=128, dirty_trigger=129,
            stream3_batch_candidates=32, recv_slot_capacity=64, pallas_options=TILES)

        def local_depth(state, parents, gen, central, z, model, count, number, beam, force, neutral, dest):
            local = jax.tree.map(lambda x: x[0], (state, parents, gen, central, z, model,
                                                   count, number, beam, force, neutral, dest))
            return jax.tree.map(lambda x: x[None], depth(*local))

        call = jax.jit(jax.shard_map(local_depth, mesh=mesh,
            in_specs=(candidate_specs, part, part, part, part, weight_specs,
                      part, part, part, part, part, final_specs),
            out_specs=result_specs, check_vma=False))

        def call_values(v):
            return (v[0], v[1], v[2], v[3], v[4], weights, v[6], v[7], v[8], v[9], v[10], v[11])

        report['status'] = 'compiling_model_depth'
        save()
        start = time.perf_counter()
        exe = call.lower(*jax.device_put(call_values(values), sharding)).compile()
        report['depth_compile_seconds'] = time.perf_counter() - start
        report['status'] = 'running'
        save()
        if args.publication:
            published = PublishedBeamDepth(0,
                tuple(jax.device_put(values[1][r], devices[r]) for r in range(4)),
                tuple(int(x) for x in values[6][:, 0]), RankHistoryStore(world_size=4))
        for case in ('initial', 'next_depth', 'one_empty_rank'):
            current = list(values if case != 'next_depth' else fixture.next_depth_inputs(
                values, prior, 16, 128, 80))
            if case == 'one_empty_rank':
                current[6] = current[6].copy()
                current[6][3, 0] = 0
            current[5] = independent_scores(current[1])
            start = time.perf_counter()
            device_attempt = exe(*jax.device_put(call_values(current), sharding))
            attempt = jax.device_get(device_attempt)
            checked = check_with_ties(attempt, current)
            checked['solved_per_rank'] = check_solved(attempt, current)
            if args.publication and case in ('initial', 'next_depth'):
                states = split_sharded_final_epoch_states(device_attempt.final, world_size=4)
                targets = device_attempt.target_counts[0]
                if case == 'initial':
                    bad = list(states)
                    bad[2] = bad[2]._replace(error=bad[2].error.at[0, 0].set(1))
                    retained = commit_final_epoch_states(published, states_by_rank=bad,
                                                          target_counts=targets, move_count=2)
                    assert retained is published and retained.depth == 0
                published = commit_final_epoch_states(published, states_by_rank=states,
                                                       target_counts=targets, move_count=2)
                assert published.depth == (1 if case == 'initial' else 2)
                assert published.counts == tuple(int(x) for x in attempt.target_counts[0])
                checked['published_depth'] = published.depth
                if case == 'next_depth':
                    rank = next(r for r, n in enumerate(checked['solved_per_rank']) if n)
                    record = attempt.candidates.solved[rank, :, 0]
                    parent = int(record[4]) | (int(record[5]) << 32)
                    solved = HistoryEntry(parent, int(record[7]))
                    path = reconstruct_history(solved, depth=2, world_size=4, move_count=2,
                                               read_entry=published.history.read_entry)
                    source = solved.route_packed >> 16
                    previous = published.history.read_entry(source, 0, solved.parent_idx)
                    origin = previous.route_packed >> 16
                    replay = values[1][origin, previous.parent_idx]
                    replay = replay[values[2][origin, path.moves[0]]]
                    replay = replay[values[2][source, path.moves[1]]]
                    np.testing.assert_array_equal(replay, current[3][rank])
                    checked['solution_replay'] = {'moves': list(path.moves),
                        'origin_rank': origin, 'origin_parent': previous.parent_idx}
            report['events'].append({'case': case, 'seconds': time.perf_counter() - start, **checked})
            if case == 'initial':
                assert sum(checked['solved_per_rank']) > 0
                prior = attempt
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
