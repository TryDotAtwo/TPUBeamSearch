"""Physical outer-ring recovery after a fail-closed Stream3 reserve error.

The gate sends a full pressure case through the real rank-sharded scheduler
and StreamRoundCall. An insufficient A/B reserve must set a common sticky
fatal, leave bank bytes unchanged, and launch no S4 jobs. The same ring-pool
object is then reused with a fresh stream state to prove its slot was drained
and can accept a later epoch. This is not trained-model search or performance
acceptance.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import beam_stream_round_physical_gate as stream_gate
from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
from tpu_beam_search.beam_frontier_scheduler import run_sharded_frontier_depth
from tpu_beam_search.beam_runner import StreamRoundState, make_stream_round_call
from tpu_beam_search.beam_stream2_batch import Stream2Batch


RANKS = stream_gate.RANKS
CAPACITY = stream_gate.CANDIDATE_CAPACITY
BANK_CAPACITY = stream_gate.BANK_CAPACITY
RECEIVE_CAPACITY = stream_gate.RECEIVE_CAPACITY
BINS = stream_gate.BINS


class RecoveryState(NamedTuple):
    streams: StreamRoundState
    error: jax.Array
    stop: jax.Array


def _ring_from_case(case):
    """Build a complete CPU candidate-ring ABI from a pressure fixture."""
    words = np.asarray(case.words, dtype=np.uint32)
    payload = np.asarray(case.payload, dtype=np.uint32)
    count = np.asarray(case.count, dtype=np.uint32)
    if (words.shape != (RANKS, 8, CAPACITY)
            or payload.shape != (RANKS, 1, CAPACITY)
            or count.shape != (RANKS, 1)):
        raise ValueError('pressure fixture does not match the physical ring shape')
    error = np.zeros((RANKS, 2, 128), dtype=np.uint32)
    batch = Stream2Batch(
        words,
        payload,
        count,
        error.copy(),
        np.zeros((RANKS, 1, CAPACITY), dtype=np.uint32),
        np.zeros((RANKS, 4, CAPACITY), dtype=np.uint32),
        np.zeros((RANKS, 1, CAPACITY), dtype=np.uint32),
    )
    valid_mask = np.ones((RANKS, 1, CAPACITY), dtype=np.uint32)
    live_count = np.zeros((RANKS, 1, 128), dtype=np.uint32)
    live_count[:, 0, 0] = count[:, 0]
    return CandidateRingBatch(batch, valid_mask, live_count, error)


def _ring_specs(P):
    batch = Stream2Batch(
        P('core', None, None), P('core', None, None), P('core', None),
        P('core', None, None), P('core', None, None),
        P('core', None, None), P('core', None, None),
    )
    return CandidateRingBatch(
        batch, P('core', None, None), P('core', None, None),
        P('core', None, None))


def _state_specs(P):
    streams = StreamRoundState(
        P('core', None, None, None), P('core', None, None, None),
        P('core', None, None, None), P('core', None, None),
        P('core', None, None), P('core', None, None),
        P('core', None, None), P('core', None, None),
        P('core', None, None), P('core', None, None),
    )
    return RecoveryState(
        streams, P('core', None, None), P('core', None, None))


def _device_ring(case, mesh):
    from jax.sharding import NamedSharding, PartitionSpec as P

    ring = _ring_from_case(case)
    rank_words = NamedSharding(mesh, P('core', None, None))
    rank_count = NamedSharding(mesh, P('core', None))
    batch = Stream2Batch(
        jax.device_put(ring.batch.words, rank_words),
        jax.device_put(ring.batch.payload, rank_words),
        jax.device_put(ring.batch.count, rank_count),
        jax.device_put(ring.batch.error, rank_words),
        jax.device_put(ring.batch.found, rank_words),
        jax.device_put(ring.batch.solution_hashes, rank_words),
        jax.device_put(ring.batch.suffix_ids, rank_words),
    )
    return CandidateRingBatch(
        batch,
        jax.device_put(ring.valid_mask, rank_words),
        jax.device_put(ring.live_count, rank_words),
        jax.device_put(ring.error, rank_words),
    )


def _state_for_case(case, mesh, state_specs):
    from jax.sharding import NamedSharding

    state_sharding = jax.tree.map(
        lambda spec: NamedSharding(mesh, spec), state_specs)
    zeros = np.zeros((RANKS, 1, 128), dtype=np.uint32)
    return RecoveryState(
        jax.device_put(case.state, state_sharding.streams),
        jax.device_put(zeros, state_sharding.error),
        jax.device_put(zeros, state_sharding.stop),
    )


def _sha256(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _versions(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _save(report, output):
    path = output / 'beam_outer_ring_failure_recovery_physical_gate.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding='utf-8')
    temporary.replace(path)


def _make_calls(mesh, state_specs, ring, round_call):
    from jax.sharding import PartitionSpec as P

    def local_consumer(state, ring_value, depth, beam, force, neutral):
        del depth
        local_streams = jax.tree.map(lambda value: value[0], state.streams)
        local_ring = jax.tree.map(lambda value: value[0], ring_value)
        next_streams, error, jobs = round_call(
            local_streams,
            local_ring.batch.words,
            local_ring.batch.payload,
            local_ring.batch.count,
            beam,
            force,
            neutral[0],
            valid_mask=local_ring.valid_mask,
            terminal_stop=state.stop[0],
        )
        next_streams = jax.tree.map(lambda value: value[None, ...], next_streams)
        return state._replace(
            streams=next_streams, error=error[None, ...]), jobs[None, ...]

    consumer = jax.jit(jax.shard_map(
        local_consumer,
        mesh=mesh,
        in_specs=(state_specs, _ring_specs(P), P(), P(), P(),
                  P('core', None, None)),
        out_specs=(state_specs, P('core', None, None, None)),
        check_vma=False,
    ))
    calls = SimpleNamespace(
        world_size=RANKS,
        candidate_capacity=CAPACITY,
        parents_per_slot=128,
        slot_count=1,
        move_count=1,
        has_k1_table=False,
        has_suffix_words=False,
        producer=lambda *args: ring,
        consumer=consumer,
    )
    return calls


def _schedule_inputs(case, mesh):
    from jax.sharding import NamedSharding, PartitionSpec as P

    state_specs = _state_specs(P)
    state = _state_for_case(case, mesh, state_specs)
    replicated = NamedSharding(mesh, P())
    rank_words = NamedSharding(mesh, P('core', None, None))
    frontier = jax.device_put(
        np.zeros((RANKS, 256, 2), dtype=np.uint8),
        NamedSharding(mesh, P('core', None, None)))
    return (
        state,
        frontier,
        jnp.asarray([128] * RANKS, dtype=jnp.uint32),
        jax.device_put(np.zeros((1,), np.float32), replicated),
        jax.device_put(np.zeros((1, 2), np.int32), replicated),
        jax.device_put(np.zeros((2,), np.uint8), replicated),
        jax.device_put(np.zeros((2, 4), np.uint32), replicated),
        jax.device_put(np.zeros((1,), np.uint32), replicated),
        jax.device_put(case.beam, replicated),
        jax.device_put(case.force, replicated),
        jax.device_put(case.neutral, rank_words),
        state_specs,
    )


def _run_depth(calls, pool, inputs, *, frontier_counts):
    (state, frontier, _, weights, generators, central, zobrist,
     depth, beam, force, neutral, _) = inputs
    return run_sharded_frontier_depth(
        calls, pool, state, frontier, frontier_counts, weights, generators,
        central, zobrist, depth=depth, beam=beam, force=force,
        neutral=neutral)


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
            'four physical v5e devices; full StreamRoundCall under the outer-ring '
            'scheduler; physical insufficient-reserve request-2 fatal; no S4 '
            'publication; same pool reused with fresh clean state; no model/search'),
        'jax': jax.__version__,
        'jaxlib': _versions('jaxlib'),
        'libtpu': _versions('libtpu'),
    }
    _save(report, output)
    try:
        devices = jax.devices()
        if len(devices) != RANKS or any(d.platform != 'tpu' for d in devices):
            raise RuntimeError('requires exactly four physical TPU v5e devices')
        report['devices'] = [
            {'id': d.id, 'kind': d.device_kind, 'process_index': d.process_index}
            for d in devices
        ]
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        success, overflow = stream_gate.build_pressure_cases()
        report['fixture'] = {
            'bank_capacity': BANK_CAPACITY,
            'candidate_capacity': CAPACITY,
            'receive_capacity': RECEIVE_CAPACITY,
            'required_capacity': CAPACITY + RECEIVE_CAPACITY,
            'beam_overflow': overflow.metadata['beam_count'],
            'overflow_candidates_sha256': _sha256(overflow.words),
            'overflow_payload_sha256': _sha256(overflow.payload),
            'success_candidates_sha256': _sha256(success.words),
            'success_payload_sha256': _sha256(success.payload),
        }
        round_call = make_stream_round_call(
            mesh,
            bins=BINS,
            period=1,
            clean_ready_threshold=4096,
            dirty_trigger=1,
            candidate_capacity=CAPACITY,
            receive_capacity=RECEIVE_CAPACITY,
            interpret=False,
        )

        overflow_ring = _device_ring(overflow, mesh)
        overflow_inputs = _schedule_inputs(overflow, mesh)
        calls = _make_calls(mesh, overflow_inputs[-1], overflow_ring, round_call)
        pool = CandidateOuterRingPool(
            ring_count=1, candidate_capacity=CAPACITY, rank_count=RANKS)
        print('COMPILE integrated_round_consumer', flush=True)
        start = time.perf_counter()
        compiled_consumer = calls.consumer.lower(
            overflow_inputs[0], overflow_ring, overflow_inputs[7],
            overflow_inputs[8], overflow_inputs[9], overflow_inputs[10]).compile()
        report['compile_seconds'] = time.perf_counter() - start
        hlo = compiled_consumer.as_text()
        hlo_path = output / 'outer_ring_failure_recovery_consumer.hlo.txt'
        hlo_path.write_text(hlo, encoding='utf-8')
        report['consumer_hlo'] = {
            'file': hlo_path.name,
            'bytes': len(hlo.encode('utf-8')),
            'sha256': hashlib.sha256(hlo.encode('utf-8')).hexdigest(),
        }
        calls.consumer = compiled_consumer
        _save(report, output)

        print('RUN insufficient_reserve_under_outer_ring', flush=True)
        start = time.perf_counter()
        overflow_state, overflow_jobs = _run_depth(
            calls, pool, overflow_inputs, frontier_counts=(256,) * RANKS)
        jax.block_until_ready((overflow_state, overflow_jobs))
        report['overflow_run_seconds'] = time.perf_counter() - start
        overflow_error = np.asarray(overflow_state.error)[:, 0, 0]
        overflow_controls = np.asarray(overflow_state.streams.controls)
        overflow_jobs_nonzero = any(
            np.asarray(jobs).any() for jobs in overflow_jobs)
        unchanged_a = np.array_equal(
            np.asarray(overflow_state.streams.a), np.asarray(overflow.state.a))
        unchanged_b = np.array_equal(
            np.asarray(overflow_state.streams.b), np.asarray(overflow.state.b))
        overflow_summary = {
            'common_errors': overflow_error.tolist(),
            'sticky_fatal': overflow_controls[:, 0, 7, 0].tolist(),
            'clean_a': overflow_controls[:, 0, 0, 0].tolist(),
            'clean_b': overflow_controls[:, 0, 1, 0].tolist(),
            's4_jobs_nonzero': bool(overflow_jobs_nonzero),
            'a_bytes_unchanged': bool(unchanged_a),
            'b_bytes_unchanged': bool(unchanged_b),
            'scheduled_consumers': len(overflow_jobs),
            'pool_next_epoch': pool.next_epoch,
            'pool_after_error_drain': pool.snapshot(),
        }
        report['overflow_result'] = overflow_summary
        if (overflow_error.tolist() != [1] * RANKS
                or overflow_controls[:, 0, 7, 0].tolist() != [1] * RANKS
                or overflow_jobs_nonzero or not unchanged_a or not unchanged_b
                or len(overflow_jobs) != 1
                or pool.snapshot() != ((0, 'Free'),)
                or pool.next_epoch != 1):
            raise AssertionError(
                f'insufficient-reserve failure was not fail-closed/drained: '
                f'{overflow_summary}')
        _save(report, output)

        print('RUN reuse_same_pool_with_fresh_state', flush=True)
        success_ring = _device_ring(success, mesh)
        success_inputs = _schedule_inputs(success, mesh)
        calls.producer = lambda *args: success_ring
        start = time.perf_counter()
        recovered_state, recovered_jobs = _run_depth(
            calls, pool, success_inputs, frontier_counts=(128,) * RANKS)
        jax.block_until_ready((recovered_state, recovered_jobs))
        recovery_error = np.asarray(recovered_state.error)[:, 0, 0]
        recovery_controls = np.asarray(recovered_state.streams.controls)
        recovery_jobs_nonzero = any(
            np.asarray(jobs).any() for jobs in recovered_jobs)
        recovery_jobs_lane0 = np.asarray(recovered_jobs[0])[:, 0, 0, 0].tolist()
        recovery_clean_a = recovery_controls[:, 0, 0, 0].tolist()
        recovery_clean_b = recovery_controls[:, 0, 1, 0].tolist()
        recovery_terminal_threshold = stream_gate._selected_threshold(
            recovered_state.streams).tolist()
        recovery_epoch = np.asarray(recovered_state.streams.epoch)
        recovery_summary = {
            'fresh_stream_state': True,
            'same_pool_object': True,
            'common_errors': recovery_error.tolist(),
            'sticky_fatal': recovery_controls[:, 0, 7, 0].tolist(),
            'clean_a': recovery_clean_a,
            'clean_b': recovery_clean_b,
            'terminal_threshold_after_period1_service': recovery_terminal_threshold,
            's5_completed_jobs': recovery_epoch[:, 0, 0].tolist(),
            's5_threshold_updates': recovery_epoch[:, 1, 0].tolist(),
            's4_jobs_lane0': recovery_jobs_lane0,
            's4_jobs_nonzero': bool(recovery_jobs_nonzero),
            'scheduled_consumers': len(recovered_jobs),
            'pool_next_epoch': pool.next_epoch,
            'pool_after_recovery': pool.snapshot(),
            'execute_seconds': time.perf_counter() - start,
        }
        report['recovery_result'] = recovery_summary
        if (recovery_error.any()
                or recovery_controls[:, 0, 7, 0].any()
                or recovery_clean_a != [CAPACITY] * RANKS
                or recovery_clean_b != [BANK_CAPACITY, 0, 0, 0]
                or recovery_terminal_threshold != [0] * RANKS
                or recovery_jobs_lane0 != [1, 0, 0, 0]
                or not recovery_jobs_nonzero
                or len(recovered_jobs) != 1
                or pool.snapshot() != ((1, 'Free'),)
                or pool.next_epoch != 2):
            raise AssertionError(f'same-pool recovery failed: {recovery_summary}')

        report['status'] = 'complete'
        report['exact'] = True
        _save(report, output)
        print(json.dumps(report, sort_keys=True), flush=True)
        return report
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        report['traceback'] = traceback.format_exc()
        _save(report, output)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source-head', default='unknown')
    parser.add_argument('--donor-head', default='unknown')
    parser.add_argument('--source-bundle-sha256', default='unknown')
    args = parser.parse_args()
    run_gate(args.output, source_head=args.source_head,
             donor_head=args.donor_head,
             source_bundle_sha256=args.source_bundle_sha256)


if __name__ == '__main__':
    main()
