"""Four-rank fixed-score S2-to-final replay with an independent host oracle.

The physical mode requires one host and four distinct v5e devices. It checks
two consecutive depths, one with an empty rank, and a coordinated rejection
when a single rank reports too many parents. A status of prepared or lowered
never represents execution on a physical TPU.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

from test_beam_hash import oracle as route_hash
from tpu_beam_search.beam_candidate_round import CandidateRoundState
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call
from tpu_beam_search.beam_runner import StreamRoundState


RANKS = 4
STATE_LEN = 120
WIDTH = 128
MOVES = 2
BINS = 4096
INVALID = np.uint32(0xffffffff)
SALT = 0x243f6a8885a308d3


def make_inputs(parent_capacity=256, parent_batch=16, bank_capacity=128, beam_width=80,
                saturated_scores=False, tied_winner_scores=False):
    if (parent_capacity < 1 or parent_capacity % parent_batch
            or parent_batch * MOVES > WIDTH or bank_capacity < 128 or bank_capacity % 128
            or RANKS * parent_batch * MOVES > bank_capacity
            or not 1 <= beam_width <= min(RANKS * parent_capacity, 2 * RANKS * bank_capacity)
            or (parent_capacity * 8 > BINS and not saturated_scores)):
        raise ValueError('unsupported fixed-depth fixture geometry')
    rng = np.random.default_rng(26014)
    parents = np.zeros((RANKS, parent_capacity, WIDTH), np.uint8)
    parents[:, :, :STATE_LEN] = rng.integers(0, 5, (RANKS, parent_capacity, STATE_LEN), np.uint8)
    parents[1, 0] = parents[0, 0]  # cross-rank, cross-batch-capable duplicate
    generators = np.broadcast_to(np.arange(WIDTH, dtype=np.int32),
                                 (RANKS, MOVES, WIDTH)).copy()
    generators[:, 1, :3] = [2, 0, 1]
    central = np.zeros((RANKS, WIDTH), np.uint8)
    central[:, :STATE_LEN] = np.arange(STATE_LEN, dtype=np.uint8) % 5
    z = rng.integers(0, 1 << 32, (4, WIDTH * 5), np.uint32)
    z[:, STATE_LEN * 5:] = 0
    zobrist = np.broadcast_to(z, (RANKS, *z.shape)).copy()
    scores = np.zeros((RANKS, parent_capacity // parent_batch, 1, WIDTH), np.uint32)
    for rank in range(RANKS):
        for parent in range(parent_capacity):
            batch, local = divmod(parent, parent_batch)
            score_base = min(parent * 8, BINS - 8) if saturated_scores else parent * 8
            scores[rank, batch, 0, local * MOVES:local * MOVES + MOVES] = (
                [min(parent // 64, BINS - 1)] * MOVES if tied_winner_scores else
                [score_base + rank * 2, score_base + rank * 2 + 1])
    return build_args(parents, generators, central, zobrist, scores,
                      np.full((RANKS, 1), parent_capacity, np.uint32),
                      parent_batch, bank_capacity, beam_width, depth=1)


def input_digest(values):
    digest = sha256()
    for leaf in jax.tree.leaves(values):
        array = np.ascontiguousarray(leaf)
        digest.update(str(array.shape).encode('ascii'))
        digest.update(array.dtype.str.encode('ascii'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def next_depth_inputs(values, attempt, parent_batch, bank_capacity, beam_width):
    counts = np.asarray(attempt.target_counts[0], dtype=np.uint32)
    parents = np.zeros_like(values[1])
    if np.any(counts > parents.shape[1]):
        raise AssertionError('next frontier exceeds parent capacity')
    for rank, count in enumerate(counts):
        parents[rank, :count] = np.asarray(attempt.final.frontier[rank, :count])
    return build_args(parents, values[2], values[3], values[4], values[5],
                      counts[:, None], parent_batch, bank_capacity, beam_width, depth=2)


def build_args(parents, generators, central, zobrist, scores, counts,
               parent_batch, bank_capacity, beam_width, depth):
    banks = np.zeros((RANKS, 1, 8, bank_capacity), np.uint32)
    banks[:, :, 6, :] = INVALID
    zero = np.zeros((RANKS, 1, WIDTH), np.uint32)
    controls = np.zeros((RANKS, 1, 8, WIDTH), np.uint32)
    hist = np.zeros((RANKS, 2, (BINS + 127) // 128 * 128), np.uint32)
    hist_active = np.zeros((RANKS, 1, WIDTH), np.uint32)
    hist_active[:, 0, :2] = [1, 0]
    threshold_a = np.zeros((RANKS, 2, WIDTH), np.uint32)
    threshold_a[:, 0, 0] = INVALID
    streams = StreamRoundState(banks, banks.copy(), controls, hist, hist.copy(), hist_active,
        np.zeros((RANKS, 4, WIDTH), np.uint32), threshold_a,
        np.zeros_like(threshold_a), zero.copy())
    candidate = CandidateRoundState(streams, np.zeros((RANKS, 10, WIDTH), np.uint32),
        np.zeros((RANKS, 4, WIDTH), np.uint32), zero.copy(), zero.copy())
    beam = np.zeros((RANKS, 2, WIDTH), np.uint32)
    beam[:, 0, 0] = beam_width
    neutral = np.zeros((RANKS, 8, WIDTH), np.uint32)
    neutral[:, 6] = INVALID
    target_capacity = max(WIDTH, ((beam_width + RANKS * WIDTH - 1) // (RANKS * WIDTH)) * WIDTH)
    marks = np.zeros((RANKS, 1, target_capacity), np.uint32)
    destination = FinalMaterializationState(np.zeros((RANKS, target_capacity, WIDTH), np.uint8),
        np.zeros((RANKS, target_capacity // WIDTH, 5, WIDTH), np.uint32), marks,
        np.zeros((RANKS, 2, WIDTH), np.uint32), marks.copy(),
        np.zeros((RANKS, 2, WIDTH), np.uint32), zero.copy())
    return (candidate, parents, generators, central, zobrist, scores, counts,
            np.full((RANKS, 1), depth, np.uint32), beam,
            np.zeros((RANKS, 1), np.uint32), neutral, destination)


def select_expected_winners(best, width, *, allow_ties=False):
    """Apply the CUDA final less/equal phases to a host hash-to-winner map."""
    if len(best) < width:
        raise AssertionError('fixture requires at least beam_width unique candidates')
    if not allow_ties:
        winners = sorted(best.values(), key=lambda item: item[:3])[:width]
        if len({item[0] for item in winners}) != width:
            raise AssertionError('fixture requires distinct winner scores')
        return winners
    cutoff = sorted(item[0] for item in best.values())[width - 1]

    def owner_hash(item):
        key, candidate = item
        # Candidate route has owner in bits 8..15; hash words are lo32,
        # lo64-high32, hi32, hi64-high32. Native final selection traverses
        # owners by rank and each owner's deduplicated hash-sorted rows.
        return ((candidate[2] >> 8) & 0xff, key[3], key[2], key[1], key[0])

    less = sorted((item for item in best.items() if item[1][0] < cutoff), key=owner_hash)
    equal = sorted((item for item in best.items() if item[1][0] == cutoff), key=owner_hash)
    return [candidate for _, candidate in (less + equal)[:width]]


def expected_winners(args, parent_batch, *, allow_ties=False, return_stats=False,
                     require_cutoff_split=False):
    _, parents, generators, _, zobrist, scores, counts, _, beam, _, _, _ = args
    best = {}
    for source in range(RANKS):
        for parent in range(int(counts[source, 0])):
            batch, local = divmod(parent, parent_batch)
            for move in range(MOVES):
                child = parents[source, parent, generators[source, move]]
                addresses = np.arange(WIDTH) * 5 + child.astype(np.int64)
                words = np.bitwise_xor.reduce(zobrist[source][:, addresses], axis=1)
                key = tuple(int(x) for x in words)
                lo, hi = key[0] | (key[1] << 32), key[2] | (key[3] << 32)
                owner = route_hash(lo, hi, SALT) % RANKS
                route = (source << 16) | (owner << 8) | move
                score = int(scores[source, batch, 0, local * MOVES + move])
                candidate = (score, parent, route, bytes(child))
                if key not in best or candidate[:3] < best[key][:3]:
                    best[key] = candidate
    width = int(beam[0, 0, 0])
    winners = select_expected_winners(best, width, allow_ties=allow_ties)
    if not allow_ties:
        return winners
    cutoff = max(item[0] for item in winners)
    stats = {'cutoff': cutoff,
        'less_total': sum(item[0] < cutoff for item in best.values()),
        'equal_total': sum(item[0] == cutoff for item in best.values()),
        'equal_kept': sum(item[0] == cutoff for item in winners)}
    if require_cutoff_split and not 0 < stats['equal_kept'] < stats['equal_total']:
        raise AssertionError('fixture must cut through a nonempty equal-score group')
    return (winners, stats) if return_stats else winners


def make_call(mesh, parent_batch, bank_capacity, interpret):
    part = jax.sharding.PartitionSpec('core')
    stream_specs = StreamRoundState(*(part,) * len(StreamRoundState._fields))
    candidate_specs = CandidateRoundState(stream_specs, *(part,) * 4)
    final_specs = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
    result_specs = FixedScoreDepthAttempt(candidate_specs, final_specs, *(part,) * 6)
    call = make_fixed_score_depth_call(mesh, state_len=STATE_LEN, move_count=MOVES,
        parent_batch=parent_batch, bins=BINS, period=2**31,
        clean_ready_threshold=bank_capacity, dirty_trigger=bank_capacity + 1,
        stream3_batch_candidates=parent_batch * MOVES,
        recv_slot_capacity=(RANKS - 1) * parent_batch * MOVES, interpret=interpret)

    def local(*args):
        result = call(*jax.tree.map(lambda value: value[0], args))
        return jax.tree.map(lambda value: value[None], result)
    return jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(candidate_specs, *(part,) * 10, final_specs),
        out_specs=result_specs, check_vma=False))


def check_success(attempt, args, parent_batch, *, allow_ties=False):
    result = expected_winners(args, parent_batch, allow_ties=allow_ties, return_stats=allow_ties)
    expected, tie_stats = result if allow_ties else (result, None)
    state = attempt.candidates
    for value in (state.error, state.stop, attempt.final.error,
                  attempt.response_error, attempt.history_error):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(state.streams.controls[:, :, 2:6, 0], 0)
    np.testing.assert_array_equal(attempt.cutoff[:, 0], expected[-1][0])
    target_counts = np.asarray(attempt.target_counts)
    np.testing.assert_array_equal(target_counts, np.broadcast_to(target_counts[0], target_counts.shape))
    assert int(target_counts[0].sum()) == len(expected)
    observed = []
    for dest, count in enumerate(target_counts[0]):
        for target in range(int(count)):
            parent_lo, parent_hi, route, written_target, valid = map(
                int, attempt.final.history[dest, target // WIDTH, :, target % WIDTH])
            assert parent_hi == 0 and valid == 1 and written_target == target
            source, owner, move = route >> 16, (route >> 8) & 255, route & 255
            assert source < RANKS and owner < RANKS and move < MOVES
            parent = parent_lo
            assert parent < int(args[6][source, 0])
            row = np.asarray(attempt.final.frontier[dest, target])
            expected_child = args[1][source, parent, args[2][source, move]]
            np.testing.assert_array_equal(row, expected_child)
            np.testing.assert_array_equal(row[STATE_LEN:], 0)
            if allow_ties:
                global_index = (dest * len(expected) + RANKS - 1) // RANKS + target
                selected = expected[global_index]
                if (parent, route, bytes(row)) != (selected[1], selected[2], selected[3]):
                    raise AssertionError(
                        f'tied-cutoff order mismatch at destination {dest}, slot {target}, '
                        f'global {global_index}: got parent={parent}, route={route}; '
                        f'expected parent={selected[1]}, route={selected[2]}')
            observed.append((parent, route, bytes(row)))
        np.testing.assert_array_equal(attempt.final.frontier[dest, int(count):], 0)
    assert sorted(observed) == sorted((parent, route, child) for _, parent, route, child in expected)
    result = {'expected_cutoff': max(item[0] for item in expected), 'winners': len(expected),
            'target_counts': target_counts[0].astype(int).tolist(),
            'pressure_updates_per_rank': np.asarray(state.streams.epoch[:, 1, 0]).astype(int).tolist()}
    if tie_stats is not None:
        result['tie_boundary'] = tie_stats
    return result


def check_rejected(attempt, args):
    np.testing.assert_array_equal(attempt.candidates.error[:, 0, 0], 1)
    np.testing.assert_array_equal(attempt.final.error[:, 0, 0], 1)
    np.testing.assert_array_equal(attempt.candidates.streams.a, args[0].streams.a)
    np.testing.assert_array_equal(attempt.candidates.streams.b, args[0].streams.b)
    np.testing.assert_array_equal(attempt.final.frontier, 0)
    np.testing.assert_array_equal(attempt.final.history, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent-capacity', type=int, default=256)
    parser.add_argument('--parent-batch', type=int, default=16)
    parser.add_argument('--bank-capacity', type=int, default=128)
    parser.add_argument('--beam-width', type=int, default=80)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--abstract-lower', action='store_true')
    parser.add_argument('--cpu-interpret', action='store_true')
    parser.add_argument('--require-pressure', action='store_true')
    parser.add_argument('--saturated-scores', action='store_true',
                        help='saturate nonwinning scores to scale the frontier beyond the score bins')
    parser.add_argument('--tied-winner-scores', action='store_true',
                        help='cut through a group of equal-score winners using native rank/hash order')
    args = parser.parse_args()
    values = make_inputs(args.parent_capacity, args.parent_batch, args.bank_capacity, args.beam_width,
                         saturated_scores=args.saturated_scores, tied_winner_scores=args.tied_winner_scores)
    oracle_result = expected_winners(values, args.parent_batch, allow_ties=args.tied_winner_scores,
                                     return_stats=args.tied_winner_scores,
                                     require_cutoff_split=args.tied_winner_scores)
    expected, tie_stats = oracle_result if args.tied_winner_scores else (oracle_result, None)
    tracked = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / 'tests/test_beam_hash.py', Path(__file__).resolve()]
    report = {'status': 'prepared', 'ranks': RANKS, 'parent_capacity_per_rank': args.parent_capacity,
        'candidate_batch': args.parent_batch * MOVES, 'bank_capacity': args.bank_capacity,
        'beam_width': args.beam_width, 'saturated_scores': args.saturated_scores,
        'tied_winner_scores': args.tied_winner_scores,
        'prepared_cutoff': max(item[0] for item in expected), 'prepared_tie_boundary': tie_stats,
        'initial_input_sha256': input_digest(values), 'events': [],
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked}}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(args.output.name + '.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, args.output)
    save()
    try:
        if args.prepare_only:
            return
        if args.abstract_lower:
            from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
            mesh = AbstractMesh((RANKS,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
            sharding = NamedSharding(mesh, PartitionSpec('core'))
            structs = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding), values)
            with jax.sharding.use_abstract_mesh(mesh):
                lowered = make_call(mesh, args.parent_batch, args.bank_capacity, False).trace(*structs).lower(
                    lowering_platforms=('tpu',))
                assert 'tpu_custom_call' in lowered.as_text()
            report['status'] = 'lowered'
            return
        backend = 'cpu' if args.cpu_interpret else 'tpu'
        devices = jax.local_devices(backend=backend)
        if (jax.process_count() != 1 or len(devices) != RANKS or len({d.id for d in devices}) != RANKS
                or (backend == 'tpu' and any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices))):
            raise RuntimeError(f'expected four distinct {backend} devices on one host: {devices}')
        interpret = False
        if args.cpu_interpret:
            from jax.experimental.pallas import tpu as pltpu
            interpret = pltpu.InterpretParams(detect_races=True)
        report['runtime'] = {'backend': backend, 'python': platform.python_version(),
            'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        if backend == 'tpu':
            report['runtime']['libtpu'] = version('libtpu')
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
        report['status'] = 'compiling'
        save()
        start = time.perf_counter()
        executable = make_call(mesh, args.parent_batch, args.bank_capacity, interpret).lower(
            *jax.device_put(values, sharding)).compile()
        report['compile_seconds'] = time.perf_counter() - start
        report['status'] = 'running'
        save()
        prior = None
        for case in ('all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow'):
            case_values = list(values) if case != 'next_depth' else list(next_depth_inputs(
                values, prior, args.parent_batch, args.bank_capacity, args.beam_width))
            if case == 'one_empty_rank':
                case_values[6] = case_values[6].copy()
                case_values[6][3, 0] = 0
            if case == 'parent_count_overflow':
                case_values[6] = case_values[6].copy()
                case_values[6][1, 0] = args.parent_capacity + 1
            start = time.perf_counter()
            attempt = jax.device_get(executable(*jax.device_put(case_values, sharding)))
            result = {} if case == 'parent_count_overflow' else check_success(
                attempt, case_values, args.parent_batch, allow_ties=args.tied_winner_scores)
            if case == 'all_ranks' and args.require_pressure and min(result['pressure_updates_per_rank']) < 1:
                raise AssertionError('the fixture did not exercise request 2 on every rank')
            if case == 'parent_count_overflow':
                check_rejected(attempt, case_values)
            if case == 'all_ranks':
                prior = attempt
            report['events'].append({'case': case, 'seconds': time.perf_counter() - start,
                                     'input_sha256': input_digest(case_values), **result})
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
