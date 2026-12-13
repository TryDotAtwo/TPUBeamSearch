"""Physical v5e-4 gate for late S3 overflow through the ordinary depth driver.

Three prebuilt candidate rings are consumed by the real CandidateRoundCall:
two balanced rings establish live A/B state, then a cap-plus-one aggregate
receive overflows after request-2 exact refresh. The ordinary
run_sharded_beam_depth must retain the exact previously published frontier and
history and must not enter final materialization/publication. Ring 0 commits an
earlier solved hit; ring 2 stages another hit before the common receive error.
Only the earlier hit may remain in the solved arena. S1/S2 production is a
fixed ring replay fixture; this isolates the consumer-to-publication boundary
already covered by separate producer and round-level gates.
"""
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

from benchmarks import beam_stream3_late_receive_overflow_physical_gate as overflow_gate
from benchmarks import beam_stream_round_physical_gate as stream_gate
from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
from tpu_beam_search.beam_candidate_round import (
    CandidateRoundState,
    make_candidate_round_call,
)
from tpu_beam_search.beam_depth_driver import (
    initialize_candidate_round_state,
    run_sharded_beam_depth,
)
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_publication import PublishedBeamDepth
from tpu_beam_search.beam_frontier_scheduler import (
    candidate_round_state_specs,
    make_sharded_frontier_calls,
)
from tpu_beam_search.beam_history import RankHistoryStore
from tpu_beam_search.beam_runner import StreamRoundState
from tpu_beam_search.beam_stream2_batch import Stream2Batch
from tpu_beam_search.beam_types import pack_candidates


RANKS = 4
STATE_WIDTH = 16
MOVE_COUNT = 8
PARENTS_PER_RING = 256
RING_COUNT = 3
FRONTIER_COUNT = (RING_COUNT - 1) * PARENTS_PER_RING + 1
PRIOR_SOLUTION_HASH = np.asarray([0x13579BDF, 0x2468ACE0, 0x0BADF00D,
                                 0x10293847], dtype=np.uint32)
LATE_SOLUTION_HASH = np.asarray([0xDEADBEEF, 0x01234567, 0x89ABCDEF,
                                0x76543210], dtype=np.uint32)
CANDIDATE_CAPACITY = overflow_gate.CANDIDATE_CAPACITY
BANK_CAPACITY = overflow_gate.BANK_CAPACITY
RECEIVE_LIMIT = overflow_gate.RECEIVE_LIMIT
BINS = overflow_gate.BINS
BEAM_COUNT = 1


def _sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _versions(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _save(report, output):
    path = output / 'beam_depth_driver_late_overflow_physical_gate.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding='utf-8')
    temporary.replace(path)


def _candidate_arrays():
    """Build two disjoint balanced live rings and reuse the proven overflow tail."""
    owner_buckets = stream_gate._route_hash_buckets()
    seed_words, seed_payload = [], []
    for ring_index in (0, 1):
        for source in range(RANKS):
            hashes = []
            for owner in range(RANKS):
                first = ring_index * (RANKS * 512) + source * 512
                hashes.extend(owner_buckets[owner][first:first + 512])
            parents = [((ring_index << 48) | (source << 32) | index)
                       for index in range(CANDIDATE_CAPACITY)]
            words = pack_candidates(
                hashes, parents, [0] * CANDIDATE_CAPACITY,
                [0] * CANDIDATE_CAPACITY, capacity=CANDIDATE_CAPACITY)
            seed_words.append(words)
            seed_payload.append(np.arange(
                ring_index * RANKS * CANDIDATE_CAPACITY
                + source * CANDIDATE_CAPACITY,
                ring_index * RANKS * CANDIDATE_CAPACITY
                + (source + 1) * CANDIDATE_CAPACITY,
                dtype=np.uint32)[None, :])

    _, _, overflow = overflow_gate.build_cases()
    words_by_epoch = np.stack((np.stack(seed_words[:RANKS]),
                               np.stack(seed_words[RANKS:]), overflow.words))
    payload_by_epoch = np.stack((np.stack(seed_payload[:RANKS]),
                                 np.stack(seed_payload[RANKS:]), overflow.payload))
    expected_by_owner = np.zeros((RING_COUNT, RANKS), dtype=np.uint32)
    expected_by_owner[:2, :] = CANDIDATE_CAPACITY // RANKS
    expected_by_owner[2, 0] = RANKS * CANDIDATE_CAPACITY
    return overflow, words_by_epoch, payload_by_epoch, expected_by_owner


def _round_state_template():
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


def _rank_local(values, mesh, spec):
    return jax.device_put(values, jax.sharding.NamedSharding(mesh, spec))


def _ring_tables(words, payload, expected_by_owner, mesh):
    from jax.sharding import PartitionSpec as P

    found = np.zeros((RING_COUNT, RANKS, 1, CANDIDATE_CAPACITY), np.uint32)
    solution_hashes = np.zeros(
        (RING_COUNT, RANKS, 4, CANDIDATE_CAPACITY), np.uint32)
    suffix_ids = np.zeros(
        (RING_COUNT, RANKS, 1, CANDIDATE_CAPACITY), np.uint32)
    # Rank 3's ring-0 hit is accepted before the failure. Rank 0's ring-2 hit
    # is staged before its aggregate receive overflows and must be rolled back.
    found[0, 3, 0, 0] = 1
    solution_hashes[0, 3, :, 0] = PRIOR_SOLUTION_HASH
    suffix_ids[0, 3, 0, 0] = np.uint32(0xA11CE001)
    found[2, 0, 0, 0] = 1
    solution_hashes[2, 0, :, 0] = LATE_SOLUTION_HASH
    suffix_ids[2, 0, 0, 0] = np.uint32(0xFA17A102)

    batch = Stream2Batch(
        _rank_local(words, mesh, P(None, 'core', None, None)),
        _rank_local(payload, mesh, P(None, 'core', None, None)),
        _rank_local(np.full((RING_COUNT, RANKS, 1), CANDIDATE_CAPACITY, np.uint32),
                    mesh, P(None, 'core', None)),
        _rank_local(np.zeros((RING_COUNT, RANKS, 2, 128), np.uint32),
                    mesh, P(None, 'core', None, None)),
        _rank_local(found,
                    mesh, P(None, 'core', None, None)),
        _rank_local(solution_hashes,
                    mesh, P(None, 'core', None, None)),
        _rank_local(suffix_ids,
                    mesh, P(None, 'core', None, None)),
    )
    valid = _rank_local(
        np.ones((RING_COUNT, RANKS, 1, CANDIDATE_CAPACITY), np.uint32),
        mesh, P(None, 'core', None, None))
    live = np.zeros((RING_COUNT, RANKS, 1, 128), np.uint32)
    live[..., 0] = CANDIDATE_CAPACITY
    live = _rank_local(live, mesh, P(None, 'core', None, None))
    errors = _rank_local(np.zeros((RING_COUNT, RANKS, 2, 128), np.uint32),
                         mesh, P(None, 'core', None, None))

    def at_epoch(value, epoch):
        return jax.lax.dynamic_index_in_dim(value, epoch[0], axis=0,
                                            keepdims=False)

    def producer(frontier, counts, epoch, weights, generators, central,
                 zobrist, k1_table, suffix_words):
        del frontier, counts, weights, generators, central, zobrist
        del k1_table, suffix_words
        return CandidateRingBatch(
            jax.tree.map(lambda value: at_epoch(value, epoch), batch),
            at_epoch(valid, epoch), at_epoch(live, epoch),
            at_epoch(errors, epoch))

    return producer, batch, valid, live, errors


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
            'four physical TPU v5e ranks; three fixed candidate rings through '
            'the real CandidateRoundCall consumer and run_sharded_beam_depth; '
            'ring 2 has receive limit plus one after request-2 refresh; '
            'ring 0 accepts a solved hit and ring 2 stages a hit before fatal; '
            'assert earlier hit retained, fatal-ring hit rolled back, prior '
            'frontier/history retained and final call skipped; '
            'S1/S2 producer is a fixed fixture, no trained model or speed claim'),
        'jax': jax.__version__,
        'jaxlib': _versions('jaxlib'),
        'libtpu': _versions('libtpu'),
        'geometry': {
            'candidate_capacity': CANDIDATE_CAPACITY,
            'bank_capacity': BANK_CAPACITY,
            'receive_limit': RECEIVE_LIMIT,
            'required_reserve': CANDIDATE_CAPACITY + RECEIVE_LIMIT,
            'frontier_counts': [FRONTIER_COUNT] * RANKS,
            'parents_per_ring': PARENTS_PER_RING,
            'ring_count': RING_COUNT,
            'beam_count': BEAM_COUNT,
        },
    }
    _save(report, output)
    try:
        devices = jax.devices()
        if len(devices) != RANKS or any(device.platform != 'tpu' for device in devices):
            raise RuntimeError('requires exactly four physical TPU devices on the v5e-4 VM')
        report['devices'] = [
            {'id': device.id, 'kind': device.device_kind,
             'process_index': device.process_index}
            for device in devices]
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        P = jax.sharding.PartitionSpec
        overflow, words, payload, expected_by_owner = _candidate_arrays()
        producer, table_batch, table_valid, table_live, table_errors = _ring_tables(
            words, payload, expected_by_owner, mesh)
        report['fixture'] = {
            'words_sha256_by_ring_source': [
                [_sha(words[epoch, rank]) for rank in range(RANKS)]
                for epoch in range(RING_COUNT)],
            'payload_sha256_by_ring_source': [
                [_sha(payload[epoch, rank]) for rank in range(RANKS)]
                for epoch in range(RING_COUNT)],
            'expected_owner_live_counts_by_ring': expected_by_owner.tolist(),
            'overflow_source_counts': overflow.count[:, 0].tolist(),
            'overflow_remote_to_owner0': overflow.metadata['expected_remote_to_rank0'],
            'overflow_by': overflow.metadata['expected_remote_to_rank0'] - RECEIVE_LIMIT,
            'solved_hits': {
                'accepted_ring_epoch': 0,
                'accepted_source_rank': 3,
                'accepted_hash': PRIOR_SOLUTION_HASH.tolist(),
                'fatal_ring_epoch': 2,
                'fatal_source_rank': 0,
                'fatal_hash': LATE_SOLUTION_HASH.tolist(),
            },
        }

        replicated = jax.sharding.NamedSharding(mesh, P())
        rank_words = jax.sharding.NamedSharding(mesh, P('core', None, None))
        state_specs = candidate_round_state_specs()
        state_sharding = jax.tree.map(
            lambda spec: jax.sharding.NamedSharding(mesh, spec), state_specs)
        round_state = jax.device_put(
            initialize_candidate_round_state(_round_state_template()), state_sharding)

        candidate_round = make_candidate_round_call(
            mesh, bins=BINS, period=10000, clean_ready_threshold=BANK_CAPACITY,
            dirty_trigger=BANK_CAPACITY, stop_on_found=False,
            candidate_capacity=CANDIDATE_CAPACITY,
            receive_capacity=RECEIVE_LIMIT,
            max_live_candidates=CANDIDATE_CAPACITY,
            bank_capacity=BANK_CAPACITY, interpret=False)
        original_consume_ring = candidate_round.consume_ring

        def record_local_consumer_abi(state, ring, depth, beam_value,
                                      force_value, neutral_value):
            report['local_consumer_abi'] = {
                'stream_shapes': {
                    name: list(getattr(state.streams, name).shape)
                    for name in state.streams._fields
                },
                'error_shape': list(state.error.shape),
                'stop_shape': list(state.stop.shape),
                'ring_shapes': {
                    name: list(getattr(ring.batch, name).shape)
                    for name in ring.batch._fields
                },
                'valid_mask_shape': list(ring.valid_mask.shape),
                'depth_shape': list(depth.shape),
                'beam_shape': list(beam_value.shape),
                'force_shape': list(force_value.shape),
                'neutral_shape': list(neutral_value.shape),
            }
            _save(report, output)
            return original_consume_ring(
                state, ring, depth, beam_value, force_value, neutral_value)

        candidate_round.consume_ring = record_local_consumer_abi

        weights = jax.device_put(np.zeros((1,), np.float32), replicated)
        frontier_calls = make_sharded_frontier_calls(
            candidate_round, mesh, state_specs=state_specs,
            score_one_slot=lambda parents, unused: jnp.zeros(
                (parents.shape[0], MOVE_COUNT), jnp.uint32),
            parents_per_slot=PARENTS_PER_RING,
            slot_count=1, move_count=MOVE_COUNT, weights_example=weights)
        frontier_calls = frontier_calls._replace(producer=producer)

        frontier_np = np.arange(
            RANKS * FRONTIER_COUNT * STATE_WIDTH, dtype=np.uint32).reshape(
                RANKS, FRONTIER_COUNT, STATE_WIDTH).astype(np.uint8)
        frontier = jax.device_put(frontier_np, rank_words)
        local_frontiers = tuple(
            shard.data[0] for shard in sorted(
                frontier.addressable_shards,
                key=lambda shard: (shard.device.process_index, shard.device.id)))
        current = PublishedBeamDepth(
            0, local_frontiers, (FRONTIER_COUNT,) * RANKS,
            RankHistoryStore(world_size=RANKS))
        frontier_before = [_sha(np.asarray(value)) for value in local_frontiers]
        history_before = [len(layers) for layers in current.history._layers]

        generators = jax.device_put(
            np.stack([np.roll(np.arange(STATE_WIDTH, dtype=np.int32), shift)
                      for shift in range(MOVE_COUNT)]), replicated)
        central = jax.device_put(np.zeros((STATE_WIDTH,), np.uint8), replicated)
        zobrist = jax.device_put(np.zeros((4, STATE_WIDTH * 2), np.uint32), replicated)
        beam_np = np.zeros((2, 128), np.uint32)
        beam_np[0, 0] = BEAM_COUNT
        beam = jax.device_put(beam_np, replicated)
        force = jax.device_put(np.zeros((1,), np.uint32), replicated)
        neutral_np = np.zeros((8, CANDIDATE_CAPACITY), np.uint32)
        neutral_np[6, :] = np.uint32(0xffffffff)
        neutral = jax.device_put(neutral_np, replicated)

        final_template = FinalMaterializationState(
            jnp.zeros((RANKS, 128, STATE_WIDTH), jnp.uint8),
            jnp.zeros((RANKS, 1, 5, 128), jnp.uint32),
            jnp.zeros((RANKS, 1, 128), jnp.uint32),
            jnp.zeros((RANKS, 2, 128), jnp.uint32),
            jnp.zeros((RANKS, 1, 128), jnp.uint32),
            jnp.zeros((RANKS, 2, 128), jnp.uint32),
            jnp.zeros((RANKS, 1, 128), jnp.uint32),
        )
        final_template = jax.device_put(
            final_template, jax.tree.map(lambda _: jax.sharding.NamedSharding(
                mesh, P('core')), final_template))
        final_calls = {'entered': 0}

        def forbidden_final_call(*args, **kwargs):
            del args, kwargs
            final_calls['entered'] += 1
            raise AssertionError('late common error entered final selection/publication')

        pool = CandidateOuterRingPool(
            ring_count=1, candidate_capacity=CANDIDATE_CAPACITY, rank_count=RANKS)
        depth_index = jnp.asarray([1], jnp.uint32)
        print('COMPILE ordinary_depth_driver_consumer', flush=True)
        started = time.perf_counter()
        consumer_exe = frontier_calls.consumer.lower(
            round_state, CandidateRingBatch(
                jax.tree.map(lambda value: jax.lax.dynamic_index_in_dim(
                    value, jnp.asarray(0, jnp.int32), axis=0, keepdims=False), table_batch),
                jax.lax.dynamic_index_in_dim(table_valid, 0, axis=0, keepdims=False),
                jax.lax.dynamic_index_in_dim(table_live, 0, axis=0, keepdims=False),
                jax.lax.dynamic_index_in_dim(table_errors, 0, axis=0, keepdims=False)),
            depth_index, beam, force, neutral).compile()
        report['consumer_compile_seconds'] = time.perf_counter() - started
        hlo_text = consumer_exe.as_text()
        hlo_path = output / 'late_overflow_depth_consumer.hlo.txt'
        hlo_path.write_text(hlo_text, encoding='utf-8')
        report['consumer_hlo'] = {
            'file': hlo_path.name,
            'bytes': len(hlo_text.encode('utf-8')),
            'sha256': hashlib.sha256(hlo_text.encode('utf-8')).hexdigest(),
        }
        ring_completions = []

        def observe_consumer(*args):
            completion = consumer_exe(*args)
            ring_completions.append(completion)
            return completion

        frontier_calls = frontier_calls._replace(consumer=observe_consumer)
        pool_before = pool.snapshot()
        _save(report, output)

        print('RUN three_ring_late_aggregate_overflow_through_depth_driver', flush=True)
        started = time.perf_counter()
        result = run_sharded_beam_depth(
            current, frontier_calls, pool, round_state,
            forbidden_final_call, final_template, weights, generators,
            central, zobrist, beam=beam, force=force, neutral=neutral,
            parents_per_slot=PARENTS_PER_RING, slot_count=1)
        jax.block_until_ready((result.round_state, result.jobs, ring_completions))
        elapsed = time.perf_counter() - started

        errors = np.asarray(jax.device_get(result.round_state.error))[:, 0, 0]
        stops = np.asarray(jax.device_get(result.round_state.stop))[:, 0, 0]
        controls = np.asarray(jax.device_get(result.round_state.streams.controls))
        solved = np.asarray(jax.device_get(result.round_state.solved))
        solved_controls = np.asarray(jax.device_get(
            result.round_state.solved_control))[:, :, 0]
        bank_a_hash = _sha(np.asarray(result.round_state.streams.a))
        bank_b_hash = _sha(np.asarray(result.round_state.streams.b))
        jobs_nonzero = [bool(np.asarray(jax.device_get(batch)).any())
                        for batch in result.jobs]
        per_ring = []
        for ring_index, (ring_state, ring_jobs) in enumerate(ring_completions):
            ring_errors = np.asarray(jax.device_get(ring_state.error))[:, 0, 0]
            ring_controls = np.asarray(jax.device_get(
                ring_state.streams.controls))[:, 0, :, 0]
            ring_a_used = (ring_controls[:, 0] + ring_controls[:, 2]).tolist()
            ring_b_used = (ring_controls[:, 1] + ring_controls[:, 3]).tolist()
            per_ring.append({
                'ring_index': ring_index,
                'common_error_lane_zero_by_rank': ring_errors.tolist(),
                'a_used_by_rank': ring_a_used,
                'b_used_by_rank': ring_b_used,
                's4_s5_jobs_nonzero': bool(np.asarray(
                    jax.device_get(ring_jobs)).any()),
            })
        post = {
            'status': result.status,
            'published_is_original_object': result.published is current,
            'published_depth': result.published.depth,
            'history_same_object': result.published.history is current.history,
            'history_layers_before': history_before,
            'history_layers_after': [len(layers) for layers in current.history._layers],
            'frontier_sha256_before': frontier_before,
            'frontier_sha256_after': [_sha(np.asarray(value))
                                      for value in current.frontiers],
            'common_error_lane_zero_by_rank': errors.tolist(),
            'common_stop_lane_zero_by_rank': stops.tolist(),
            'sticky_fatal_lane_zero_by_rank': controls[:, 0, 7, 0].tolist(),
            'solved_attempted_by_rank': solved_controls[:, 0].tolist(),
            'solved_found_by_rank': solved_controls[:, 2].tolist(),
            'solved_stop_by_rank': solved_controls[:, 3].tolist(),
            'accepted_prior_solution_hash': solved[3, :4, 0].tolist(),
            'fatal_ring_solution_hash_present': bool(np.any(
                np.all(solved[:, :4, :] == LATE_SOLUTION_HASH[None, :, None],
                       axis=1))),
            'final_call_count': final_calls['entered'],
            'ring_epochs_consumed': len(result.jobs),
            's4_s5_jobs_nonzero_by_ring': jobs_nonzero,
            'per_ring': per_ring,
            'pool_next_epoch': pool.next_epoch,
            'pool_before': [list(entry) for entry in pool_before],
            'pool_after_drain': [list(entry) for entry in pool.snapshot()],
            'a_sha256': bank_a_hash,
            'b_sha256': bank_b_hash,
            'elapsed_seconds_including_driver_host_checks': elapsed,
        }
        report['result'] = post
        expected_ring_epochs = RING_COUNT
        if (result.status != 'error' or result.published is not current
                or result.published.depth != 0
                or result.published.history is not current.history
                or post['history_layers_after'] != history_before
                or post['frontier_sha256_after'] != frontier_before
                or errors.tolist() != [1] * RANKS
                or len(per_ring) != RING_COUNT
                or [item['common_error_lane_zero_by_rank'] for item in per_ring]
                   != [[0] * RANKS, [0] * RANKS, [1] * RANKS]
                or per_ring[0]['a_used_by_rank'] != [2048] * RANKS
                or per_ring[0]['b_used_by_rank'] != [0] * RANKS
                or [a + b for a, b in zip(
                    per_ring[1]['a_used_by_rank'], per_ring[1]['b_used_by_rank'],
                    strict=True)] != [4096] * RANKS
                or controls[:, 0, 7, 0].tolist() != [1] * RANKS
                or solved_controls[:, 0].tolist() != [0, 0, 0, 1]
                or solved_controls[:, 1].tolist() != [0, 0, 0, 0]
                or solved_controls[:, 2].tolist() != [0, 0, 0, 1]
                or solved_controls[:, 3].tolist() != [0, 0, 0, 0]
                or solved[3, :4, 0].tolist() != PRIOR_SOLUTION_HASH.tolist()
                or np.any(np.all(
                    solved[:, :4, :] == LATE_SOLUTION_HASH[None, :, None],
                    axis=1))
                or final_calls['entered'] != 0
                or len(result.jobs) != expected_ring_epochs
                or pool.next_epoch != expected_ring_epochs
                or pool.snapshot() != ((expected_ring_epochs - 1, 'Free'),)):
            raise AssertionError('ordinary driver did not fail closed at late overflow: '
                                 + json.dumps(post, sort_keys=True))

        report['exact'] = True
        report['status'] = 'passed'
        _save(report, output)
        print('PASS ordinary_depth_driver_late_overflow '
              f'rings={len(result.jobs)} final_calls={final_calls["entered"]} '
              f'seconds={elapsed:.3f}', flush=True)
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
