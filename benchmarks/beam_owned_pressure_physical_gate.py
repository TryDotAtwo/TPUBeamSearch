"""Eight-rank request 2 with a cross-bank duplicate and failed/retried peer append.

The fixed S2 tape holds four active sources plus four empty ranks. It drives
the normal 16-ring consumer, S3-S5, birth placement and history publication.
Run with PYTHONPATH=src:. on a single host with eight TPU devices.
"""

import argparse
from array import array
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from benchmarks.beam_stream_round_physical_gate import _owner
from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
from tpu_beam_search.beam_depth_driver import (
    make_sharded_search_calls, make_sharded_search_state_templates, run_sharded_beam_depth,
)
from tpu_beam_search.beam_final_publication import PublishedBeamDepth
from tpu_beam_search.beam_frontier_scheduler import _split_owned_stream_buffers
from tpu_beam_search.beam_history import RankHistoryStore
from tpu_beam_search.beam_stream2_batch import Stream2Batch


RANKS, WINDOW, PITCH, BANK = 8, 16, 128, 1024
ACTIVE = range(4)
BYTES, LOGICAL = 128, 16
OWNER, K, CAP = 2, 2, 383
FAIL_RING, TAIL_RING = WINDOW, WINDOW + 1
FRONTIER = (TAIL_RING + 1) * PITCH
PRIME = range(WINDOW - 4, WINDOW)
PARENT_COUNTS = tuple(FRONTIER if r in ACTIVE else 0 for r in range(RANKS))


def birth_oracle(winners):
    bounds = [(rank * K + RANKS - 1) // RANKS for rank in range(RANKS + 1)]
    quotas = tuple(end - start for start, end in zip(bounds[:-1], bounds[1:], strict=True))
    assert max(quotas) == 1 and len(winners) == K
    places = {}
    surplus = []
    for source, lane in sorted(winners):
        if quotas[source] and source not in places:
            places[source] = (source, lane)
        else:
            surplus.append((source, lane))
    available = [dest for dest, count in enumerate(quotas) if count and dest not in places]
    places.update(zip(available, surplus, strict=True))
    return quotas, sorted(places.items())


def fixture():
    """Rehash for all eight ranks, keeping the four-source 384/383 pressure boundary."""
    rng = np.random.default_rng(701551)
    zobrist = rng.integers(0, 2**32, (4, BYTES * LOGICAL), dtype=np.uint32)
    base = np.arange(BYTES, dtype=np.int32)
    base[:LOGICAL] = np.roll(base[:LOGICAL], 3)
    moves = base[None, :]
    inverse = np.argsort(base)
    table = zobrist.reshape(4, BYTES, LOGICAL)

    def digest(child):
        return np.bitwise_xor.reduce(table[:, np.arange(LOGICAL), child[:LOGICAL]], axis=1)

    def owned_children(count):
        seen = set()
        while len(seen) < count:
            child = np.zeros(BYTES, np.uint8)
            child[:LOGICAL] = rng.permutation(LOGICAL)
            words = digest(child)
            h = sum(int(word) << (32 * i) for i, word in enumerate(words))
            if h in seen or _owner(h, RANKS) != OWNER:
                continue
            seen.add(h)
            yield child

    children = iter(owned_children((len(PRIME) + 1) * len(ACTIVE) * PITCH))
    frontier = np.broadcast_to(np.zeros(BYTES, np.uint8), (RANKS, FRONTIER, BYTES)).copy()
    words = np.zeros((2 * WINDOW, RANKS, 8, PITCH), np.uint32)
    words[:, :, 6] = np.iinfo(np.uint32).max
    mask = np.zeros((2 * WINDOW, RANKS, 1, PITCH), np.uint32)
    found = np.zeros_like(mask)

    def emit(ring, source, lane, child, score):
        parent = ring * PITCH + lane
        frontier[source, parent] = child[inverse]
        words[ring, source, :4, lane] = digest(child)
        words[ring, source, 4, lane] = parent
        words[ring, source, 6, lane] = score
        mask[ring, source, 0, lane] = 1

    for ring in (*PRIME, FAIL_RING):
        for source in ACTIVE:
            lanes = PITCH - int(ring < FAIL_RING and source == 1)
            for lane in range(lanes):
                emit(ring, source, lane, next(children), 8 if ring < FAIL_RING else 2)

    first = PRIME.start
    duplicate = frontier[OWNER, first * PITCH, base].copy()
    distinct = frontier[OWNER, first * PITCH + 1, base].copy()
    emit(first, OWNER, 0, duplicate, 1)
    emit(first, OWNER, 1, distinct, 2)
    emit(PRIME.stop - 1, OWNER, 0, duplicate, 1)
    goal = frontier[OWNER, first * PITCH + 2, base].copy()
    emit(FAIL_RING, 0, 2, goal, 2)
    emit(TAIL_RING, 3, 0, goal, 8)
    for ring, source, lane in ((first, OWNER, 2), (FAIL_RING, 0, 2), (TAIL_RING, 3, 0)):
        found[ring, source, 0, lane] = 1
    parent_lane = 5
    for source in (1, 3):
        words[FAIL_RING, source, 6, parent_lane] = 0

    initial = words[list(PRIME)].transpose(0, 1, 3, 2)
    live = mask[list(PRIME), :, 0].astype(bool)
    scores = sorted((int(row[6]), tuple(map(int, row[:4]))) for row in initial[live])
    distinct_by_score = {}
    for score, key in scores:
        distinct_by_score.setdefault(key, score)
    assert scores[K - 1][0] == 1 and list(distinct_by_score.values())[K - 1] == 2
    assert live.sum(axis=(1, 2)).tolist() == [PITCH + CAP] * 4
    assert int(mask[FAIL_RING, [0, 1, 3]].sum()) == CAP + 1
    def clean_pair(rings):
        return sorted(((tuple(map(int, row[:7])), source)
                       for ring in rings for source in range(RANKS)
                       for row in words[ring, source].T if row[6] <= 2),
                      key=lambda record: record[0][3::-1])

    resident = (clean_pair(tuple(PRIME)[:2]), clean_pair(tuple(PRIME)[2:]))
    counts = np.full((2 * WINDOW, RANKS, 1), PITCH, np.uint32)
    counts[:, len(ACTIVE):] = 0
    assert not mask[:, len(ACTIVE):].any()
    errors = np.zeros((2 * WINDOW, RANKS, 2, PITCH), np.uint32)

    def make_tape(valid):
        live_counts = np.zeros_like(valid)
        live_counts[..., 0] = valid.sum(axis=-1, dtype=np.uint32)
        return CandidateRingBatch(Stream2Batch(words, None, counts, errors, found, None, None),
                                  valid, live_counts, errors)

    retry_mask = mask.copy()
    retry_mask[FAIL_RING, 1, 0, PITCH - 1] = 0
    assert retry_mask[FAIL_RING, [0, 1, 3]].sum() == CAP
    winners = (words[FAIL_RING, :, 6] == 0) & (retry_mask[FAIL_RING, :, 0] != 0)
    births = [tuple(map(int, item)) for item in np.argwhere(winners)]
    assert births == [(1, parent_lane), (3, parent_lane)]
    placement = birth_oracle(births)
    assert placement == ((1, 0, 0, 0, 1, 0, 0, 0), [(0, (1, parent_lane)), (4, (3, parent_lane))])
    return frontier, moves, goal, zobrist, make_tape(mask), make_tape(retry_mask), resident, placement


def state_templates(mesh, *, shape_only=False):
    return make_sharded_search_state_templates(mesh, shard_count=1, bank_capacity=BANK,
        histogram_width=BANK + 128, frontier_capacity=FRONTIER, state_width=BYTES, move_count=1,
        shape_only=shape_only)


def build(mesh):
    calls = make_sharded_search_calls(mesh, bins=16, period=10000, clean_ready_threshold=BANK,
        dirty_trigger=BANK, stop_on_found=False, candidate_capacity=PITCH, parents_per_slot=PITCH,
        slot_count=1, move_count=1, state_len=LOGICAL, weights_example=(),
        score_ring=lambda parents, _: jnp.zeros((*parents.shape[:-1], 1), jnp.uint32),
        receive_capacity=CAP, bank_capacity=BANK, resident_reserve=K, max_beam_count=K,
        rings_per_consume=WINDOW, canonical_bank_tail=True, compact_histograms=True,
        shard_count=1, s3_peer_batch_size=4)

    @jax.jit
    def replay_window(frontier, counts, first, count, tape, generators, central, zobrist, k1, suffix):
        del frontier, counts, count, generators, central, zobrist, k1, suffix
        return jax.tree.map(lambda array: jax.lax.dynamic_slice_in_dim(array, first[0], WINDOW), tape)

    # Leave both public scheduler identity checks intact. Only replace its S2 tape input.
    fc = calls.frontier_calls
    fc = fc._replace(consumer_block=fc.consumer_block._replace(produce_window=replay_window))
    return calls._replace(frontier_calls=fc)


def common_args():
    beam = np.zeros((2, 128), np.uint32)
    beam[0, 0] = K
    neutral = np.zeros((8, PITCH), np.uint32)
    neutral[6] = np.iinfo(np.uint32).max
    return beam, np.zeros((1,), np.uint32), neutral


def check_resident(streams, resident, *, owner=OWNER):
    threshold = np.where(np.asarray(streams.threshold_active)[:, 0, 0] == 0,
        np.asarray(streams.threshold_a)[:, :, 0].T, np.asarray(streams.threshold_b)[:, :, 0].T)
    ranks = streams.a.shape[0]
    np.testing.assert_array_equal(threshold, [[2] * ranks, [1] * ranks])
    controls = np.asarray(streams.controls)[:, 0, :, 0]
    for sibling, bank in enumerate((streams.a, streams.b)):
        actual = []
        all_rows = np.asarray(bank)[:, 0].transpose(0, 2, 1)
        counts = controls[:, sibling] + controls[:, 2 + sibling]
        for rank, (rows, count) in enumerate(zip(all_rows, counts, strict=True)):
            assert rank == owner or count == 0
            for row in rows[:count]:
                assert row[7] & 0xffff == OWNER << 8
                actual.append((tuple(map(int, row[:7])), int(row[7]) >> 16))
            assert np.all(rows[count:, 6] == np.iinfo(np.uint32).max)
            assert np.all(rows[count:, :6] == 0) and np.all(rows[count:, 7] == 0)
        assert actual == resident[sibling]


def validate_terminal(failed, current, pool, resident):
    assert failed.status == 'error' and failed.published is current and failed.final_outputs is None
    assert failed.published.history is current.history and failed.published.depth == 1
    assert len(failed.jobs) == FAIL_RING + 1 == pool.next_epoch
    assert not np.asarray(failed.jobs[-1]).any()
    assert pool.snapshot() == tuple((i if i <= FAIL_RING else None, 'Free') for i in range(2 * WINDOW))
    state = failed.round_state
    np.testing.assert_array_equal(np.asarray(state.error)[:, 0, 0], np.ones(RANKS, np.uint32))
    np.testing.assert_array_equal(np.asarray(state.stop)[:, 0, 0], np.ones(RANKS, np.uint32))
    np.testing.assert_array_equal(np.asarray(state.solved_control)[:, 2, 0], [0, 0, 1, 0, 0, 0, 0, 0])
    assert int(state.solved[OWNER, 4, 0]) == PRIME.start * PITCH + 2
    np.testing.assert_array_equal(np.asarray(state.streams.controls)[:, 0, 7, 0], [1] * RANKS)
    check_resident(state.streams, resident)


def preflight_cpu(mesh, tape, resident):
    """Run real distributed request 2 and re-reservation through eight CPU ranks."""
    from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call

    neutral = np.zeros((RANKS, 1, 8, BANK), np.uint32)
    neutral[:, :, 6] = np.iinfo(np.uint32).max
    banks = [neutral.copy(), neutral.copy()]
    controls = np.zeros((RANKS, 1, 8, 128), np.uint32)
    for step, ring in enumerate(PRIME):
        sibling = step // 2
        start = (step % 2) * (PITCH + CAP)
        rows = []
        for source in (OWNER, 0, 1, 3):
            records = tape.batch.words[ring, source][:, tape.valid_mask[ring, source, 0] != 0].copy()
            records[7] = (source << 16) | (OWNER << 8)
            rows.append(records)
        banks[sibling][OWNER, 0, :, start:start + PITCH + CAP] = np.concatenate(rows, axis=1)
        controls[OWNER, 0, sibling + 2, 0] += PITCH + CAP
    controls[OWNER, 0, 6, 0] = 1
    req = make_stream3_preflight_call(mesh, bins=16, period=10000, clean_ready_threshold=BANK,
        dirty_trigger=BANK, candidate_capacity=PITCH, max_live_candidates=PITCH, receive_capacity=CAP,
        bank_capacity=BANK, resident_reserve=K, canonical_bank_tail=True, compact_histograms=True,
        pin_write_buffer=False, interpret=True, shard_count=1)

    def local(state, beam):
        state, admitted, error = req(jax.tree.map(lambda value: value[0], state), beam)
        return jax.tree.map(lambda value: value[None], (state, admitted, error))

    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(P('core'), P()),
        out_specs=(P('core'), P('core'), P('core')), check_vma=False))
    setup = state_templates(mesh).round_state.streams
    rank_sharding = NamedSharding(mesh, P('core'))
    setup = setup._replace(a=jax.device_put(banks[0], rank_sharding),
        b=jax.device_put(banks[1], rank_sharding), controls=jax.device_put(controls, rank_sharding))
    state, admitted, error = call(setup, jax.device_put(common_args()[0], NamedSharding(mesh, P())))
    np.testing.assert_array_equal(admitted, [1] * RANKS)
    assert not np.asarray(error).any()
    check_resident(state, resident)
    return {'request_2_cpu_cutoff': 2, 'residency_matches_exact_oracle': True, 'ranks': RANKS}


def run(mesh, scenario):
    frontier, moves, goal, zobrist, bad, retry, resident, placement = scenario
    target_counts, destinations = placement
    replicated = NamedSharding(mesh, P())
    tape_sharding = NamedSharding(mesh, P(None, 'core'))
    indices = [array('Q', range(count)) for count in PARENT_COUNTS]
    def routes(rank):
        return array('I', [rank << 16]) * PARENT_COUNTS[rank]
    history = RankHistoryStore(world_size=RANKS)
    history._layers = [[(indices[rank], routes(rank))] for rank in range(RANKS)]
    local_frontiers = tuple(jax.device_put(frontier[rank], device)
                            for rank, device in enumerate(mesh.devices.flat))
    current = PublishedBeamDepth(1, local_frontiers, PARENT_COUNTS, history)
    calls, templates = build(mesh), state_templates(mesh)
    pool = CandidateOuterRingPool(ring_count=2 * WINDOW, candidate_capacity=PITCH, rank_count=RANKS)
    beam, force, neutral = [jax.device_put(value, replicated) for value in common_args()]
    generators, central, table = [jax.device_put(value, replicated) for value in (moves, goal, zobrist)]

    def depth(tape):
        return run_sharded_beam_depth(current, calls.frontier_calls, pool, templates.round_state,
            calls.final_depth_call, templates.final_state, jax.tree.map(
                lambda x: jax.device_put(x, tape_sharding), tape), generators, central, table,
            beam=beam, force=force, neutral=neutral, parents_per_slot=PITCH, slot_count=1)

    print('Run width-16 owned A/B pressure with 384 incoming records', flush=True)
    failed = depth(bad)
    validate_terminal(failed, current, pool, resident)
    for rank, local in enumerate(current.frontiers):
        np.testing.assert_array_equal(np.asarray(local), frontier[rank])
        assert len(history._layers[rank]) == 1 and history._layers[rank][0][0] is indices[rank]
        assert history._layers[rank][0][1] == routes(rank)
        assert indices[rank] == array('Q', range(PARENT_COUNTS[rank]))
    print('request 2 cutoff 2; late 384 > 383 abort; 17 of 18 rings completed', flush=True)

    result = depth(retry)
    published = result.published
    diagnostics = {'status': result.status, 'depth': published.depth,
                   'published_counts': published.counts, 'expected_counts': target_counts,
                   'completed_rings': len(result.jobs), 'pool_next_epoch': pool.next_epoch}
    if result.final_outputs is not None:
        diagnostics['exact_threshold'] = np.asarray(result.final_outputs.exact_threshold).tolist()
        diagnostics['keep_words'] = np.asarray(result.final_outputs.keep)[..., 0].tolist()
    if published.depth == 2 and sum(published.counts) <= PITCH:
        published.history.wait_for_transfers()
        diagnostics['history'] = []
        for dest, count in enumerate(published.counts):
            for index in range(count):
                entry = published.history.read_entry(dest, 1, index)
                diagnostics['history'].append((dest, index, int(entry.parent_idx), int(entry.route_packed)))
    print(f'Retry diagnostic: {json.dumps(diagnostics)}', flush=True)
    assert result.status == 'published' and published.depth == 2 and result.final_outputs is not None
    assert published.counts == target_counts
    assert not np.asarray(result.final_outputs.exact_threshold).any()
    assert len(result.jobs) == TAIL_RING + 1 and pool.next_epoch == FAIL_RING + TAIL_RING + 2
    assert pool.snapshot() == tuple((i + 2 * WINDOW if i < 3 else i, 'Free') for i in range(2 * WINDOW))
    assert len(history._layers[0]) == 1
    np.testing.assert_array_equal(np.asarray(result.round_state.solved_control)[:, 2, 0], [1, 0, 1, 1, 0, 0, 0, 0])
    published.history.wait_for_transfers()
    result_routes = []
    for dest, (source, lane) in destinations:
        entry = published.history.read_entry(dest, 1, 0)
        parent_idx = FAIL_RING * PITCH + lane
        assert entry.parent_idx == parent_idx
        assert entry.route_packed == (source << 16) | (OWNER << 8)
        child = frontier[source, entry.parent_idx, moves[0]]
        np.testing.assert_array_equal(np.asarray(published.frontiers[dest][0]), child)
        result_routes.append([source, OWNER, dest, parent_idx])
    return {'status': 'pass', 'devices': [d.device_kind for d in mesh.devices.flat],
            'input_counts': PARENT_COUNTS, 'published_counts': published.counts,
            'window': WINDOW, 'request_2_cutoff': 2, 'failed_remote': CAP + 1, 'retry_remote': CAP,
            'completed_rings': [len(failed.jobs), len(result.jobs)],
            'retained_after_fatal_by_sibling': list(map(len, resident)),
            'source_owner_destination_parent': result_routes}


def lower(tape):
    from jax.sharding import AbstractDevice, AbstractMesh

    mesh = AbstractMesh((RANKS,), ('core',), abstract_device=AbstractDevice(
        device_kind='TPU v5 lite', num_cores=1, platform='tpu'))

    def shape(value, spec=P()):
        return jax.ShapeDtypeStruct(value.shape, value.dtype, sharding=NamedSharding(mesh, spec))

    with jax.sharding.use_abstract_mesh(mesh):
        templates = state_templates(mesh, shape_only=True)
        calls = build(mesh)
        owned = calls.frontier_calls.consumer_block.owned_call
        buffers, controls = _split_owned_stream_buffers(templates.round_state)
        window = jax.tree.map(lambda array: shape(array[:WINDOW], P(None, 'core')), tape)
        count, ordinal = shape(np.int32(WINDOW)), shape(np.array([2], np.uint32))
        args = tuple(map(shape, common_args()))
        program = owned.trace(buffers, controls, window, count, ordinal, *args)
        ir = str(program.lower(lowering_platforms=('tpu',)).compiler_ir('stablehlo'))
        frontier = jax.ShapeDtypeStruct((RANKS, FRONTIER, BYTES), np.uint8,
                                       sharding=NamedSharding(mesh, P('core')))
        generators = shape(np.zeros((1, BYTES), np.int32))
        program = calls.final_depth_call.trace(templates.round_state.streams,
            templates.round_state.error, args[0], frontier, generators, templates.final_state)
        final_ir = str(program.lower(lowering_platforms=('tpu',)).compiler_ir('stablehlo'))
    signature = next(line for line in ir.splitlines() if 'func.func public @main' in line)
    aliases = signature.count('tf.aliasing_output')
    donors = signature.count('jax.buffer_donor')
    return {'owned_stablehlo_bytes': len(ir), 'top_level_aliases': aliases,
            'top_level_donation_arguments': donors, 'final_stablehlo_bytes': len(final_ir)}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable the pressure and rollback assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cpu-preflight', action='store_true')
    mode.add_argument('--lower', action='store_true')
    mode.add_argument('--oracle-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    scenario = fixture()
    if args.oracle_only:
        result = dict(mode='oracle_only', placement=scenario[-1], ranks=RANKS,
                      request_2_cutoff=2, failed_remote=CAP + 1, retry_remote=CAP)
    elif args.lower:
        result = lower(scenario[4])
    else:
        devices = jax.local_devices(backend='cpu' if args.cpu_preflight else 'tpu')
        assert len(devices) == RANKS
        mesh = Mesh(np.asarray(devices), ('core',))
        result = preflight_cpu(mesh, scenario[4], scenario[6]) if args.cpu_preflight else run(mesh, scenario)
    report = json.dumps(result, indent=2)
    print(report)
    if args.output is not None:
        args.output.write_text(report + '\n', encoding='utf-8')
