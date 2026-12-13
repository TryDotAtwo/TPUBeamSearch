"""Physical v5e-4 gate for first-solution stop before depth publication.

The fixture has 64 possible candidate-ring epochs per rank and puts one exact
direct solution at rank 2, parent 4096 (epoch 32). The real sharded scheduler
must drain that ring, broadcast stop, skip the remaining 31 epochs, and return
the original published depth without entering exact final selection. This is
a fixed-score control-flow gate, not trained-model or CUDA-parity acceptance.
"""
from dataclasses import dataclass
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
from tpu_beam_search.beam_depth_driver import (
    initialize_candidate_round_state,
    make_sharded_search_calls,
    reconstruct_solved_paths,
    run_sharded_search,
)
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_publication import PublishedBeamDepth
from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs
from tpu_beam_search.beam_history import RankHistoryStore
from tpu_beam_search.beam_solution import replay_move_sequence


RANKS = 4
STATE_WIDTH = 16
MOVE_COUNT = 2
PARENTS_PER_SLOT = 64
SLOT_COUNT = 2
PARENTS_PER_RING = PARENTS_PER_SLOT * SLOT_COUNT
FRONTIER_COUNT = 8192
FRONTIER_CAPACITY = FRONTIER_COUNT
RING_EPOCHS = (FRONTIER_COUNT + PARENTS_PER_RING - 1) // PARENTS_PER_RING
SOLUTION_RANK = 2
SOLUTION_PARENT = 4096
SOLUTION_RING = SOLUTION_PARENT // PARENTS_PER_RING
CANDIDATE_CAPACITY = PARENTS_PER_RING * MOVE_COUNT
RECEIVE_CAPACITY = (RANKS - 1) * CANDIDATE_CAPACITY
RESIDENT_RESERVE = 1024
BANK_CAPACITY = 4096
BINS = 16384
CLEAN_READY_THRESHOLD = BANK_CAPACITY
DIRTY_TRIGGER = BANK_CAPACITY
BEAM_COUNT = 1000
RING_COUNT = 1


@dataclass(frozen=True)
class StopProblem:
    frontier: np.ndarray
    rank_counts: tuple[int, ...]
    generators: np.ndarray
    central: np.ndarray
    zobrist: np.ndarray
    ring_epochs: int


class ObservedPool(CandidateOuterRingPool):
    """Record submitted epochs using host scheduler metadata only."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.consumer_epochs = []

    def begin_stream3(self, *, epoch):
        ring = super().begin_stream3(epoch=epoch)
        self.consumer_epochs.append(epoch)
        return ring


def _build_problem():
    """Build 32K padded rank-sharded parents with one late exact child."""
    bits = np.asarray(
        [0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1],
        dtype=np.uint8)
    frontier = np.ones((RANKS, FRONTIER_CAPACITY, STATE_WIDTH), np.uint8)
    frontier[SOLUTION_RANK, SOLUTION_PARENT] = bits
    central = bits.copy()
    identity = np.arange(STATE_WIDTH, dtype=np.int32)
    generators = np.stack((identity, np.roll(identity, 1))).astype(np.int32)
    zobrist = np.random.default_rng(0x5E4_510F).integers(
        0, 1 << 32, (4, STATE_WIDTH * 2), dtype=np.uint32)
    return StopProblem(
        frontier, (FRONTIER_COUNT,) * RANKS, generators, central, zobrist,
        (FRONTIER_COUNT + PARENTS_PER_RING - 1) // PARENTS_PER_RING)


def _cpu_solved_hits(problem, ring_index):
    """Independent byte oracle: return exact direct goal transitions."""
    if type(ring_index) is not int or not 0 <= ring_index < problem.ring_epochs:
        raise ValueError('ring_index is outside the logical frontier')
    first = ring_index * PARENTS_PER_RING
    last = min(first + PARENTS_PER_RING, max(problem.rank_counts))
    hits = []
    for rank, count in enumerate(problem.rank_counts):
        for parent_index in range(first, min(last, count)):
            parent = problem.frontier[rank, parent_index]
            for move in range(problem.generators.shape[0]):
                if np.array_equal(parent[problem.generators[move]], problem.central):
                    hits.append((rank, parent_index, move))
    return hits


def _hash_state(state, zobrist):
    state = np.asarray(state)
    table = np.asarray(zobrist)
    classes = table.shape[1] // state.shape[0]
    if np.any(state >= classes):
        raise ValueError('fixture state exceeds the Zobrist class count')
    positions = np.arange(state.shape[0], dtype=np.int64) * classes
    return tuple(int(value) for value in np.bitwise_xor.reduce(
        table[:, positions + state.astype(np.int64)], axis=1))


def _round_state_template():
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    from tpu_beam_search.beam_runner import StreamRoundState

    streams = StreamRoundState(
        jnp.zeros((RANKS, 1, 8, BANK_CAPACITY), jnp.uint32),
        jnp.zeros((RANKS, 1, 8, BANK_CAPACITY), jnp.uint32),
        jnp.zeros((RANKS, 1, 8, 128), jnp.uint32),
        jnp.zeros((RANKS, 2, BINS), jnp.uint32),
        jnp.zeros((RANKS, 2, BINS), jnp.uint32),
        jnp.zeros((RANKS, 1, 128), jnp.uint32),
        jnp.zeros((RANKS, 4, 128), jnp.uint32),
        jnp.zeros((RANKS, 2, 128), jnp.uint32),
        jnp.zeros((RANKS, 2, 128), jnp.uint32),
        jnp.zeros((RANKS, 1, 128), jnp.uint32),
    )
    return CandidateRoundState(
        streams,
        jnp.zeros((RANKS, 10, 128), jnp.uint32),
        jnp.zeros((RANKS, 4, 128), jnp.uint32),
        jnp.zeros((RANKS, 1, 128), jnp.uint32),
        jnp.zeros((RANKS, 1, 128), jnp.uint32),
    )


def _rank_local_frontiers(frontier, mesh):
    shards = {(shard.device.process_index, shard.device.id): shard.data[0]
              for shard in frontier.addressable_shards}
    devices = tuple(np.asarray(mesh.devices, dtype=object).reshape(-1))
    keys = tuple((device.process_index, device.id) for device in devices)
    if len(devices) != mesh.size or set(shards) != set(keys):
        raise AssertionError('frontier is not one-to-one sharded over the TPU mesh')
    return tuple(shards[key] for key in keys)


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sha256(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _save(report, output):
    path = output / 'beam_stop_publication_physical_gate.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding='utf-8')
    temporary.replace(path)


def run_gate(output, *, source_head='unknown', donor_head='unknown',
             source_bundle_sha256='unknown'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        'status': 'running',
        'exact': False,
        'source_head': source_head,
        'donor_head': donor_head,
        'source_bundle_sha256': source_bundle_sha256,
        'scope': (
            'four physical TPU v5e devices; 8192 parents per rank; 64 logical '
            'candidate-ring epochs; late exact direct solution; common stop, '
            'ring drain/reuse, CPU move replay, and no final selection or '
            'frontier/history publication; fixed synthetic scorer'),
        'jax': jax.__version__,
        'jaxlib': _version('jaxlib'),
        'libtpu': _version('libtpu'),
    }
    _save(report, output)
    try:
        devices = jax.devices()
        report['devices'] = [
            {'id': device.id, 'kind': device.device_kind,
             'platform': device.platform, 'process_index': device.process_index}
            for device in devices
        ]
        if len(devices) != RANKS or any(device.platform != 'tpu' for device in devices):
            raise RuntimeError(
                f'requires four physical TPU devices; got '
                f'{[(device.platform, device.device_kind) for device in devices]}')
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        P = jax.sharding.PartitionSpec
        replicated = jax.sharding.NamedSharding(mesh, P())
        rank_sharding = jax.sharding.NamedSharding(mesh, P('core', None, None))
        problem = _build_problem()
        report['fixture'] = {
            'frontier_shape': list(problem.frontier.shape),
            'rank_counts': list(problem.rank_counts),
            'logical_ring_epochs': problem.ring_epochs,
            'parents_per_ring': PARENTS_PER_RING,
            'candidate_capacity_per_rank_ring': CANDIDATE_CAPACITY,
            'receive_capacity_per_rank': RECEIVE_CAPACITY,
            'resident_reserve_per_rank': RESIDENT_RESERVE,
            'bank_capacity_per_rank': BANK_CAPACITY,
            'beam_count': BEAM_COUNT,
            'expected_solution': {
                'rank': SOLUTION_RANK,
                'parent': SOLUTION_PARENT,
                'ring_epoch': SOLUTION_RING,
                'move': 0,
            },
            'sha256': {
                'frontier': _sha256(problem.frontier),
                'generators': _sha256(problem.generators),
                'central': _sha256(problem.central),
                'zobrist': _sha256(problem.zobrist),
            },
        }
        if (problem.ring_epochs != 64
                or _cpu_solved_hits(problem, SOLUTION_RING) != [
                    (SOLUTION_RANK, SOLUTION_PARENT, 0)]
                or _cpu_solved_hits(problem, SOLUTION_RING - 1)
                or _cpu_solved_hits(problem, SOLUTION_RING + 1)):
            raise AssertionError('CPU exact-goal fixture has unexpected direct solutions')

        frontier = jax.device_put(problem.frontier, rank_sharding)
        current = PublishedBeamDepth(
            0, _rank_local_frontiers(frontier, mesh), problem.rank_counts,
            RankHistoryStore(world_size=RANKS))
        weights = jax.device_put(np.zeros((1,), np.float32), replicated)
        generators = jax.device_put(problem.generators, replicated)
        central = jax.device_put(problem.central, replicated)
        zobrist = jax.device_put(problem.zobrist, replicated)
        beam_array = np.zeros((2, 128), np.uint32)
        beam_array[0, 0] = np.uint32(BEAM_COUNT)
        beam = jax.device_put(beam_array, replicated)
        force = jax.device_put(np.zeros((1,), np.uint32), replicated)
        neutral_array = np.zeros((8, CANDIDATE_CAPACITY), np.uint32)
        neutral_array[6] = np.uint32(0xffffffff)
        neutral = jax.device_put(neutral_array, replicated)

        def fixed_score(parents, unused_weights):
            del unused_weights
            return jnp.zeros((parents.shape[0], MOVE_COUNT), jnp.float32)

        calls = make_sharded_search_calls(
            mesh,
            bins=BINS,
            period=10000,
            clean_ready_threshold=CLEAN_READY_THRESHOLD,
            dirty_trigger=DIRTY_TRIGGER,
            stop_on_found=True,
            candidate_capacity=CANDIDATE_CAPACITY,
            bank_capacity=BANK_CAPACITY,
            resident_reserve=RESIDENT_RESERVE,
            max_beam_count=BEAM_COUNT,
            parents_per_slot=PARENTS_PER_SLOT,
            slot_count=SLOT_COUNT,
            move_count=MOVE_COUNT,
            state_len=STATE_WIDTH,
            weights_example=weights,
            score_one_slot=fixed_score,
            receive_capacity=RECEIVE_CAPACITY,
            interpret=False,
        )
        round_specs = candidate_round_state_specs()
        round_sharding = jax.tree.map(
            lambda spec: jax.sharding.NamedSharding(mesh, spec), round_specs)
        round_state = jax.device_put(
            initialize_candidate_round_state(_round_state_template()), round_sharding)

        materialization = FinalMaterializationState(
            jnp.zeros((RANKS, 128, STATE_WIDTH), jnp.uint8),
            jnp.zeros((RANKS, 1, 5, 128), jnp.uint32),
            jnp.zeros((RANKS, 1, 128), jnp.uint32),
            jnp.zeros((RANKS, 2, 128), jnp.uint32),
            jnp.zeros((RANKS, 1, 128), jnp.uint32),
            jnp.zeros((RANKS, 2, 128), jnp.uint32),
            jnp.zeros((RANKS, 1, 128), jnp.uint32),
        )
        final_sharding = jax.tree.map(
            lambda _: jax.sharding.NamedSharding(mesh, P('core')),
            materialization)
        materialization = jax.device_put(materialization, final_sharding)
        pool = ObservedPool(
            ring_count=RING_COUNT,
            candidate_capacity=CANDIDATE_CAPACITY,
            rank_count=RANKS,
        )

        def forbidden_final_call(*args, **kwargs):
            del args, kwargs
            raise AssertionError('stop path entered final exact selection/publication')

        calls = calls._replace(final_depth_call=forbidden_final_call)
        print('RUN late_solution_stop_before_publication', flush=True)
        started = time.perf_counter()
        result = run_sharded_search(
            current, calls, pool, round_state, materialization,
            weights, generators, central, zobrist,
            max_depth=3,
            beam=beam,
            force=force,
            neutral=neutral,
            parents_per_slot=PARENTS_PER_SLOT,
            slot_count=SLOT_COUNT,
        )
        jax.block_until_ready((result.published.frontiers, result.round_state))
        elapsed = time.perf_counter() - started

        stop = np.asarray(jax.device_get(result.round_state.stop[:, 0, 0]))
        error = np.asarray(jax.device_get(result.round_state.error[:, 0, 0]))
        solved_control = np.asarray(
            jax.device_get(result.round_state.solved_control[:, :, 0]))
        solved_summary = {
            'attempted_by_rank': list(result.solved.attempted_by_rank),
            'overflow_by_rank': list(result.solved.overflow_by_rank),
            'controls_lane_zero': solved_control.tolist(),
            'hit_count': len(result.solved.hits),
            'hit': None,
        }
        path_summary = None
        if result.solved.hits:
            hit = result.solved.hits[0]
            solved_path = reconstruct_solved_paths(
                result.solved, current.history, world_size=RANKS,
                move_count=MOVE_COUNT)[0]
            initial = np.asarray(jax.device_get(current.frontiers[hit.rank]))[
                hit.parent.parent_idx]
            replay = replay_move_sequence(
                initial, problem.generators, solved_path.moves, problem.central)
            solved_summary['hit'] = {
                'rank': hit.rank,
                'parent': hit.parent.parent_idx,
                'route_packed': hit.parent.route_packed,
                'depth': hit.depth,
                'suffix_id': hit.suffix_id,
                'solution_hash': list(hit.solution_hash),
            }
            path_summary = {
                'moves': list(solved_path.moves),
                'parent_indices': list(solved_path.prefix.parent_indices),
                'final_state': list(replay.final_state),
                'reached_goal': replay.reached_goal,
            }

        report['result'] = {
            'status': result.status,
            'depths_completed': result.depths_completed,
            'published_depth': result.published.depth,
            'published_is_original_object': result.published is current,
            'history_layers_after_stop': [
                len(layers) for layers in result.published.history._layers],
            'common_stop_lane_zero_by_rank': stop.tolist(),
            'common_error_lane_zero_by_rank': error.tolist(),
            'solved': solved_summary,
            'replayed_path': path_summary,
            'consumer_epochs': list(pool.consumer_epochs),
            'logical_epochs_skipped_after_stop': problem.ring_epochs - len(pool.consumer_epochs),
            'pool_next_epoch': pool.next_epoch,
            'pool_after_drain': [list(item) for item in pool.snapshot()],
            'elapsed_seconds': elapsed,
            'final_call_entered': False,
        }
        expected_controls = np.zeros((RANKS, 4), np.uint32)
        expected_controls[SOLUTION_RANK] = np.asarray([1, 0, 1, 1], np.uint32)
        expected_solution_hash = _hash_state(problem.central, problem.zobrist)
        expected_pool = ((32, 'Free'),)
        if (result.status != 'stop'
                or result.depths_completed != 0
                or result.published is not current
                or result.published.depth != 0
                or [len(layers) for layers in current.history._layers] != [0] * RANKS
                or stop.tolist() != [1] * RANKS
                or error.any()
                or not np.array_equal(solved_control, expected_controls)
                or result.solved.attempted_by_rank != (0, 0, 1, 0)
                or result.solved.overflow_by_rank != (False,) * RANKS
                or len(result.solved.hits) != 1
                or result.solved.hits[0].rank != SOLUTION_RANK
                or result.solved.hits[0].parent.parent_idx != SOLUTION_PARENT
                or result.solved.hits[0].parent.route_packed & 0xff != 0
                or result.solved.hits[0].depth != 1
                or result.solved.hits[0].suffix_id != 0
                or result.solved.hits[0].solution_hash != expected_solution_hash
                or path_summary is None
                or path_summary['moves'] != [0]
                or not path_summary['reached_goal']
                or pool.consumer_epochs != list(range(SOLUTION_RING + 1))
                or pool.next_epoch != SOLUTION_RING + 1
                or pool.snapshot() != expected_pool):
            raise AssertionError(
                'first-solution stop/publication gate failed: '
                + json.dumps(report.get('result', {}), sort_keys=True))
        report['exact'] = True
        report['status'] = 'passed'
        _save(report, output)
        print(f"PASS stop_publication consumers={len(pool.consumer_epochs)} "
              f"skipped={problem.ring_epochs-len(pool.consumer_epochs)} "
              f"seconds={elapsed:.3f}", flush=True)
        return report
    except BaseException as failure:
        report['status'] = 'failed'
        report['error'] = repr(failure)
        report['traceback'] = traceback.format_exc()
        _save(report, output)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--source-head', default='unknown')
    parser.add_argument('--donor-head', default='unknown')
    parser.add_argument('--source-bundle-sha256', default='unknown')
    args = parser.parse_args()
    run_gate(args.output, source_head=args.source_head,
             donor_head=args.donor_head,
             source_bundle_sha256=args.source_bundle_sha256)


if __name__ == '__main__':
    main()
