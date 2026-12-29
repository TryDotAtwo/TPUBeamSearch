from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _ring(count, *, capacity=128):
    from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
    from tpu_beam_search.beam_stream2_batch import Stream2Batch

    words = jnp.zeros((8, capacity), jnp.uint32).at[6].set(0xffffffff)
    batch = Stream2Batch(
        words,
        jnp.zeros((1, capacity), jnp.uint32),
        jnp.asarray(count, jnp.uint32).reshape((1,)),
        jnp.zeros((2, 128), jnp.uint32),
        jnp.zeros((1, capacity), jnp.uint32),
        jnp.zeros((4, capacity), jnp.uint32),
        jnp.zeros((1, capacity), jnp.uint32),
    )
    return CandidateRingBatch(
        batch,
        jnp.zeros((1, capacity), jnp.uint32),
        jnp.zeros((1, 128), jnp.uint32),
        jnp.zeros((2, 128), jnp.uint32),
    )


def test_paged_word_gather_reassembles_every_alignment_and_masks_invalid():
    from tpu_beam_search.beam_paged_word_gather import gather_paged_words

    words = np.arange(1, 256 * 24 + 1, dtype=np.uint32).reshape(256, 24)
    arena = jnp.asarray(words.reshape(2, 24, 128))
    slots = np.r_[np.arange(255, -1, -1), -1, 256, 127, 128, 5, 10, 255, -2].astype(np.int32)
    expected = np.zeros((slots.size, 24), np.uint32)
    live = (slots >= 0) & (slots < len(words))
    expected[live] = words[slots[live]]
    for interpret in (False, True):
        np.testing.assert_array_equal(
            gather_paged_words(arena, jnp.asarray(slots), interpret=interpret), expected)


def test_cube555_word_features_match_paged_window_and_s2_tail(monkeypatch):
    from tpu_beam_search.beam_cube555_frontier_codec import prepare_cube555_frontier_codec
    from tpu_beam_search.beam_final_paged_arena import create_paged_frontier
    from tpu_beam_search.beam_frontier_scheduler import make_sharded_frontier_calls

    # Six 24-label orbits plus six centres, with ordinal boundaries crossing
    # words. Random bytes also exercise invalid ordinals and unused tail bits.
    identity = np.arange(150, dtype=np.int32)
    generator = identity.copy()
    for offsets in [*(range(i, i + 4) for i in range(0, 24, 4)), (24,)]:
        orbit = (25 * np.arange(6)[:, None] + offsets).reshape(-1)
        generator[orbit] = np.roll(orbit, 1)
    codec = prepare_cube555_frontier_codec(generator[None], identity)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    rng = np.random.default_rng(555)
    rows = rng.integers(0, 256, size=(1024, 96), dtype=np.uint8)
    frontier = create_paged_frontier(1024, packed=rows)
    frontier = frontier._replace(locator=jnp.asarray(rng.permutation(1024), jnp.int32))
    frontier = jax.tree.map(lambda value: value[None], frontier)

    class Capture:
        candidate_capacity = 16384

        def produce_ring(self, parents, generators, central, zobrist, counts, scores,
                         bases, payload, **kwargs):
            ring = _ring(counts[0], capacity=self.candidate_capacity)
            # Return every S2 input, including the ten-byte padding tail.
            words = jnp.concatenate([x.ravel().astype(jnp.uint32)
                                     for x in (parents, scores, counts, bases, payload)])
            return ring._replace(batch=ring.batch._replace(words=words[None]))

    monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_GATHER', raising=False)

    def produce(enabled, *, disable=False, parents=448, tune=False, allowed=True):
        monkeypatch.delenv('TPUBS_EXPERIMENTAL_WORD_FEATURES', raising=False)
        if disable:
            monkeypatch.setenv('TPUBS_EXPERIMENTAL_WORD_FEATURES', '0')

        def score(states, weights):
            assert states.shape == (2 * parents, 150 if enabled and not disable else 160)
            return states[:, :150].reshape((2 * parents, 30, 5)).sum(axis=-1, dtype=jnp.uint32)

        calls = make_sharded_frontier_calls(
            Capture(), mesh, state_specs=None, score_ring=score, parents_per_slot=parents,
            slot_count=1, move_count=30, weights_example=(), rings_per_consume=2,
            frontier_codec=codec, ring_relative_payload=True, direct_word_features=enabled,
            prefer_aligned_gather=not allowed, allow_aligned_gather=allowed)
        if not allowed:
            assert calls.consumer_block.tune_gather is None
            assert calls.consumer_block.activate_alternative is None
            return
        if tune:
            from tpu_beam_search.beam_permutation_search import PermutationSearchSession

            # Use the actual prepared window with a scorer that exposes its S2 inputs.
            session = PermutationSearchSession(
                SimpleNamespace(calls=SimpleNamespace(frontier_calls=calls)), None, None, 1,
                SimpleNamespace(rank_count=1, beam_width=1024, frontier_capacity=1024))
            initial = SimpleNamespace(storage=frontier, counts=(1,))
            assert session.tune_paged_gather(initial)['reason'] == 'frontier_not_full'
            choice = session.tune_paged_gather(
                SimpleNamespace(storage=frontier, counts=(1024,)), apply=False)
            assert choice['checked_rows'] == 2 * parents
            assert choice['timing']['execution_order'] == [['words', 'aligned'], ['aligned', 'words']]
            from tpu_beam_search.beam_timing import paired_seconds
            assert choice['gain_per_window']['samples'] == 2
            gain = choice['gain_per_window']['expected_gain_seconds']
            assert choice['selected'] == ('aligned' if gain > 0 else 'words')
            assert choice['tuning_seconds'] >= sum(choice['build_seconds'].values())
            # Absolute timing ranges overlap even when each paired round
            # improves by exactly one millisecond.
            cases = {'words': {'samples_ms': [10, 100]}, 'aligned': {'samples_ms': [9, 99]}}
            paired = paired_seconds({'cases': cases}, 'words', 'aligned')
            assert paired.expected_gain_seconds == .001
        # Force activation independently of CPU timer noise and consume
        # the actual compiled comparison with a different live count.
        restore = calls.consumer_block.activate_alternative() if tune else None
        replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        controls = [jax.device_put(np.asarray(x, np.uint32), replicated) for x in ([553], [0], 2)]
        try:
            return calls.consumer_block.produce_window(
                frontier, *controls, (), jnp.int32(0), jnp.uint8(0), jnp.uint32(0), None, None)
        finally:
            if restore is not None:
                restore()

    produce(True, allowed=False)  # ineligible under the session budget
    reference = produce(False)
    for result in (produce(True, tune=True), produce(True, disable=True)):
        for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(reference), strict=True):
            np.testing.assert_array_equal(actual, expected)

    # Compare the two-line gather with the original single-word producer
    # on the same scrambled arena, including broken locators and a partial tail.
    frontier = frontier._replace(locator=frontier.locator.at[0, :2].set(jnp.int32([-1, 1024])))
    monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_GATHER', '0')
    reference = produce(True, parents=512)
    monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_GATHER', '1')
    result = produce(True, parents=512)
    for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(reference), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_sharded_frontier_scheduler_routes_global_counts_into_each_local_producer():
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
    from tpu_beam_search.beam_frontier_scheduler import (
        make_sharded_frontier_calls,
        run_sharded_frontier_depth,
    )

    devices = jax.devices()
    mesh = Mesh(np.asarray(devices), ('core',))
    counts = tuple([257, 129, 0, 255][:len(devices)])
    counts = counts + (257,) * (len(devices) - len(counts))

    class LocalRound:
        candidate_capacity = 128

        def produce_frontier_ring(self, frontier, frontier_count, ring_index,
                                  score_one_slot, weights, generators,
                                  central, zobrist, **kwargs):
            del kwargs
            del frontier, ring_index, score_one_slot, weights
            del generators, central, zobrist
            return _ring(frontier_count), None

        def consume_ring(self, state, ring, depth, beam, force, neutral):
            del depth, beam, force, neutral
            state = state + ring.batch.count[0]
            jobs = jnp.full((1, 1, 128), ring.batch.count[0], jnp.uint32)
            return state, jobs

    state_specs = P('core', None)
    calls = make_sharded_frontier_calls(
        LocalRound(), mesh,
        state_specs=state_specs,
        score_one_slot=lambda parents, weights: jnp.zeros(
            (parents.shape[0], 1), jnp.uint32),
        parents_per_slot=128,
        slot_count=1,
        move_count=1,
        weights_example=jnp.zeros((1,), jnp.float32),
    )
    pool = CandidateOuterRingPool(
        ring_count=1, candidate_capacity=128, rank_count=mesh.size)

    final, jobs = run_sharded_frontier_depth(
        calls,
        pool,
        jnp.zeros((mesh.size, 1), jnp.uint32),
        jnp.zeros((mesh.size, 257, 2), jnp.uint8),
        counts,
        jnp.zeros((1,), jnp.float32),
        jnp.zeros((1, 2), jnp.int32),
        jnp.zeros((2,), jnp.uint8),
        jnp.zeros((2, 4), jnp.uint32),
        depth=jnp.zeros((1,), jnp.uint32),
        beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32).at[6].set(0xffffffff),
    )

    assert len(jobs) == 3
    np.testing.assert_array_equal(np.asarray(final)[:, 0],
                                  np.asarray(counts, np.uint32) * 3)
    for ring_jobs in jobs:
        np.testing.assert_array_equal(
            np.asarray(ring_jobs)[:, 0, 0, :],
            np.broadcast_to(np.asarray(counts, np.uint32)[:, None],
                            (mesh.size, 128)))
    assert pool.snapshot() == ((2, 'Free'),)


def test_public_producer_admits_ring_after_absolute_candidate_id_would_wrap():
    from itertools import islice, permutations

    from tpu_beam_search import prepare_permutation_search

    goal = np.arange(16, dtype=np.uint8)
    swap = goal.copy()
    swap[:2] = goal[1::-1]
    generators = np.array([np.roll(goal, -1), swap,
                           *islice(permutations(range(goal.size)), 254)], dtype=np.int32)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    beam = (1 << 24) + 1
    session = prepare_permutation_search(
        generators, goal, lambda parents, _: jnp.full((parents.shape[0], 256), 2, jnp.uint32),
        (), mesh=mesh, beam_width=beam, max_steps=12, parents_per_slot=64,
        hbm_budget_bytes=16 << 30, score_scale=1, score_max_q=2, interpret=True,
        rings_per_consume=2)
    prepared = session._session
    calls = prepared.calls.frontier_calls

    @jax.jit
    def produce(row):
        # Broadcast within the compiled call so only the gathered rings need
        # storage, rather than allocating sixteen million input rows.
        frontier = jnp.broadcast_to(row, (1, session.geometry.frontier_capacity, row.size))
        args = prepared.weights, prepared.generators, prepared.central, prepared.zobrist, None, None
        count = jnp.array([beam], jnp.uint32)
        late = jnp.array([1 << 18], jnp.uint32)
        ring = calls.producer(frontier, count, late, *args)
        window = calls.consumer_block.produce_window(frontier, count, late - 1, jnp.uint32(2), *args)
        assert window.batch.payload is None
        lanes = jnp.array([0, 255])
        return (ring.live_count[0, 0, 0], ring.error[0, 0, 0], ring.batch.words[0, 4:, lanes],
                ring.batch.payload[0, 0, lanes], window.live_count[:, 0, 0, 0],
                window.error[:, 0, 0, 0], window.batch.words[-1, 0, 4:, lanes])

    with jax.default_device(mesh.devices.flat[0]):
        row = np.pad(goal[::-1], (0, 16))
        live, error, words, payload, window_live, window_error, window_words = produce(row)
    assert int(live) == 256
    assert int(error) == 0
    expected = [[beam - 1, 0, 2, 0], [beam - 1, 0, 2, 255]]
    np.testing.assert_array_equal(words, expected)
    np.testing.assert_array_equal(payload, [0, 255])
    np.testing.assert_array_equal(window_live, [64 * 256, 256])
    np.testing.assert_array_equal(window_error, [0, 0])
    np.testing.assert_array_equal(window_words, expected)


def test_real_candidate_round_sharded_producer_and_consumer_trace_their_abi():
    from jax.sharding import Mesh
    from tpu_beam_search.beam_candidate_round import (
        CandidateRoundState,
        make_candidate_round_call,
    )
    from tpu_beam_search.beam_frontier_scheduler import (
        candidate_round_state_specs,
        make_sharded_frontier_calls,
    )
    from tpu_beam_search.beam_runner import StreamRoundState

    ranks = len(jax.devices())
    mesh = Mesh(np.asarray(jax.devices()), ('core',))
    receive_capacity = max(128, (ranks - 1) * 128)
    bank_capacity = 1 << (128 + receive_capacity - 1).bit_length()
    round_call = make_candidate_round_call(
        mesh, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stop_on_found=True, candidate_capacity=128,
        receive_capacity=receive_capacity, bank_capacity=bank_capacity, score_scale=1,
        score_max_q=1.0, interpret=False)

    def ranked(shape):
        return jnp.zeros((ranks,) + shape, jnp.uint32)

    state = CandidateRoundState(
        StreamRoundState(
            ranked((1, 8, bank_capacity)), ranked((1, 8, bank_capacity)),
            ranked((1, 8, 128)), ranked((2, 128)), ranked((2, 128)),
            ranked((1, 128)), ranked((4, 128)), ranked((2, 128)),
            ranked((2, 128)), ranked((1, 128))),
        ranked((10, 128)), ranked((4, 128)),
        ranked((1, 128)), ranked((1, 128)))
    calls = make_sharded_frontier_calls(
        round_call, mesh,
        state_specs=candidate_round_state_specs(),
        score_one_slot=lambda parents, weights: jnp.zeros(
            (parents.shape[0], 2), jnp.float32),
        parents_per_slot=64, slot_count=1, move_count=2,
        weights_example=jnp.zeros((1,), jnp.float32), rings_per_consume=2)
    central = jnp.zeros((128,), jnp.uint8)
    generators = jnp.zeros((2, 128), jnp.int32)
    zobrist = jnp.zeros((4, 384), jnp.uint32)
    ring = jax.eval_shape(
        calls.producer,
        jax.ShapeDtypeStruct((ranks, 128, 128), jnp.uint8),
        jax.ShapeDtypeStruct((ranks,), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.float32),
        generators, central, zobrist, None, None)

    assert ring.batch.words.shape == (ranks, 8, 128)
    assert ring.batch.count.shape == (ranks, 1)
    result = jax.eval_shape(
        calls.consumer, state, ring,
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((2, 128), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((8, 128), jnp.uint32))
    assert result[0].streams.a.shape == (ranks, 1, 8, bank_capacity)
    assert result[1].shape == (ranks, 1, 2, 128)
    after_block, jobs, status = jax.eval_shape(
        calls.consumer_block.call, state, (ring, ring),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((2, 128), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((8, 128), jnp.uint32))
    assert after_block.streams.a.shape == result[0].streams.a.shape
    assert [job.shape for job in jobs] == [result[1].shape] * 2
    assert status.shape == (2,)

    external = make_sharded_frontier_calls(
        round_call, mesh, state_specs=candidate_round_state_specs(),
        score_ring=lambda parents, weights: jnp.zeros((parents.shape[0], 2), jnp.float32),
        parents_per_slot=64, slot_count=1, move_count=2,
        weights_example=jnp.zeros((1,), jnp.float32), rings_per_consume=2)
    rings = jax.eval_shape(
        external.consumer_block.produce_window,
        jax.ShapeDtypeStruct((ranks, 128, 128), jnp.uint8),
        jax.ShapeDtypeStruct((ranks,), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.float32),
        generators, central, zobrist, None, None)
    assert isinstance(rings, type(ring))
    expected = jax.tree.leaves(ring)
    assert [x.shape for x in jax.tree.leaves(rings)] == [(2, *x.shape) for x in expected]
    _, window_jobs, window_status = jax.eval_shape(
        external.consumer_block.call, state, rings,
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((2, 128), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((8, 128), jnp.uint32))
    assert [job.shape for job in window_jobs] == [result[1].shape] * 2
    assert window_status.shape == (2,)


@pytest.mark.parametrize('floating', (False, True), ids=('uint32', 'bf16'))
def test_sparse_s2_matches_dense_ring_words_in_external_scorer_window(floating):
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    from tpu_beam_search.beam_frontier_scheduler import (
        candidate_round_state_specs,
        make_sharded_frontier_calls,
    )
    from tpu_beam_search.beam_stream2_sparse import prepare_sparse_hash_inputs

    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('needs two CPU devices')
    mesh = Mesh(np.asarray(devices), ('core',))
    replicated = NamedSharding(mesh, P())
    # This check only executes the rank-local producer. The CPU interpreter
    # cannot construct a remote S3 transport.
    local_mesh = Mesh(np.asarray(devices[:1]), ('core',))
    round_call = make_candidate_round_call(
        local_mesh, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stop_on_found=True, candidate_capacity=128,
        receive_capacity=0, bank_capacity=256, score_scale=1,
        score_max_q=7.0, interpret=True)

    def score_ring(parents, _):
        values = (parents[:, :1].astype(jnp.uint32) + jnp.arange(4, dtype=jnp.uint32)) % 7
        if floating:
            return jnp.where(parents[:, :1] == 255, jnp.bfloat16(jnp.nan),
                             values.astype(jnp.bfloat16))
        return jnp.where(parents[:, :1] == 255, jnp.uint32(8), values)

    calls = make_sharded_frontier_calls(
        round_call, mesh, state_specs=candidate_round_state_specs(),
        score_ring=score_ring,
        parents_per_slot=32, slot_count=1, move_count=4,
        weights_example=(), rings_per_consume=2, compact_immediate_solutions=True,
        implicit_window_ordinals=True)
    goal = np.arange(16, dtype=np.uint8)
    swap = goal.copy()
    swap[:2] = goal[1::-1]
    generators = np.stack((np.roll(goal, 1), goal, np.roll(goal, 3), swap)).astype(np.int32)
    rng = np.random.default_rng(251)
    table = rng.integers(0, 1 << 32, (4, 16 * 150), dtype=np.uint32)
    rows = rng.integers(150, size=(2, 128, 16), dtype=np.uint8)
    rows[0, 32] = goal[np.argsort(generators[2])]
    rows[0, 64] = goal[np.argsort(generators[3])]
    rows[0, 65, 0] = 255  # Invalid key in an inactive tail.
    rows[0, 96, 0] = 255
    rows[0, 97] = goal  # A real goal on a ring that is rejected for its live key.
    frontier = jax.device_put(rows, NamedSharding(mesh, P('core', None, None)))
    generators_device, goal_device, table_device = (
        jax.device_put(value, replicated) for value in (
            generators, goal, table))
    plan = prepare_sparse_hash_inputs(generators, goal, table)
    assert [bucket.sources.shape for bucket in plan.buckets] == [(2, 8), (2, 16)]
    np.testing.assert_array_equal(plan.restore_order, [2, 0, 3, 1])
    plan = jax.device_put(plan, replicated)
    produce = calls.consumer_block.produce_window
    def compare(count, first, length):
        controls = jax.device_put((np.array([count, 0], dtype=np.uint32),
                                   np.array([first], dtype=np.uint32), np.uint32(length)),
                                  replicated)
        args = frontier, *controls, (), generators_device, goal_device
        dense = produce(*args, table_device, None, None)
        sparse = produce(*args, plan, None, None)
        for window in (dense, sparse):
            assert window.batch.payload is None
            assert window.batch.solution_hashes is None
            assert window.batch.suffix_ids is None
        for actual, expected in zip(jax.tree.leaves(sparse), jax.tree.leaves(dense), strict=True):
            np.testing.assert_array_equal(actual, expected)
        return sparse

    sparse = compare(35, 0, 2)
    np.testing.assert_array_equal(sparse.live_count[:, :, 0, 0], ((128, 0), (12, 0)))
    np.testing.assert_array_equal(sparse.valid_mask[1, 0, 0], np.arange(128) < 12)
    assert not np.asarray(sparse.valid_mask[:, 1]).any()
    np.testing.assert_array_equal(sparse.batch.found[1, 0, 0, :4], [0, 0, 1, 0])
    assert not np.asarray(sparse.batch.found[:, 1]).any()

    tail = compare(65, 2, 1)
    np.testing.assert_array_equal(tail.live_count[:, :, 0, 0], ((4, 0), (4, 0)))
    np.testing.assert_array_equal(tail.batch.found[:, 0, 0, :4], [[0, 0, 0, 1]] * 2)
    assert not np.asarray(tail.error[:, :, 0, 0]).any()

    for rejected in (compare(98, 3, 1), compare(129, 3, 1)):
        assert np.asarray(rejected.error[:, 0, 0, 0]).all()
        assert not np.asarray(rejected.batch.found).any()


def test_owned_consumer_window_aliases_only_banks_and_histograms(tmp_path):
    import os
    import pickle
    import subprocess
    import sys
    from importlib.metadata import version
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search.beam_owned_aot import owned_consumer_aot_cache
    from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    from tpu_beam_search.beam_frontier_scheduler import (
        _make_consumer_block, _split_owned_stream_buffers,
    )
    from tpu_beam_search.beam_runner import StreamRoundState

    mesh = Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    sharding = NamedSharding(mesh, P('core', None, None))

    def tile(value):
        return jax.device_put(np.full((1, 1, 128), value, np.uint32), sharding)

    def consumer(state, ring, *unused):
        if isinstance(ring, CandidateRingBatch):
            ring = ring.batch.count[..., None]
        buffers, _ = _split_owned_stream_buffers(state)
        updates = {name: value + jnp.uint32(index + 1) * ring
                   for index, (name, value) in enumerate(buffers.items())}
        return state._replace(streams=state.streams._replace(**updates)), state.solved + ring

    state = CandidateRoundState(
        StreamRoundState(*(tile(i) for i in range(1, 11))),
        tile(21), tile(22), tile(0), tile(0))
    rings = jax.tree.map(lambda *values: jnp.stack(values)[:, None], _ring(3), _ring(4))
    controls_args = (jnp.int32(2), None, None, None, None)
    arguments = (rings, *controls_args)
    reference_arguments = ((tile(3), tile(4)), *controls_args)
    profile = {
        'source_sha256': 'a' * 64,
        'runtime': {'jax': jax.__version__, 'jaxlib': version('jaxlib')},
        'topology': [('cpu', 0)],
        'xla_flags': {name: os.environ.get(name, '') for name in ('XLA_FLAGS', 'JAX_PLATFORMS')},
        'geometry_overrides': {'rings_per_consume': 2},
        'consumer_static_config': {'stop_on_found': True, 'period': 1, 'scoring_mode': 'fixed'},
    }
    with owned_consumer_aot_cache(tmp_path / 'aot', profile, write=True):
        reference_call, owned_call = _make_consumer_block(consumer, mesh, 2)
    reference = jax.block_until_ready(reference_call(state, *reference_arguments))
    assert not any(value.is_deleted() for value in jax.tree.leaves(state))

    # Exactly the same state and terminal decision, no job planes in the
    # production loop carry or output. Only the private buffers are donated.
    _, lean = _make_consumer_block(consumer, mesh, 2, capture_jobs=False)
    scratch, lean_controls = _split_owned_stream_buffers(state)
    scratch = jax.tree.map(lambda x: x.copy(), scratch)
    lean_result = jax.block_until_ready(lean(scratch, lean_controls, *arguments))
    assert lean_result[1] == ()
    for expected, observed in zip(jax.tree.leaves((reference[0], (), reference[2])),
                                  jax.tree.leaves(lean_result), strict=True):
        np.testing.assert_array_equal(observed, expected)
    assert all(value.is_deleted() for value in scratch.values())

    buffers, controls = _split_owned_stream_buffers(state)
    all_arguments = (buffers, controls, *arguments)
    payload = {
        'profile': profile, 'arguments': jax.tree.map(
            lambda value: np.array(value, copy=True), jax.device_get(all_arguments)),
        'named': [isinstance(value.sharding, NamedSharding) for value in jax.tree.leaves(all_arguments)],
        'expected': jax.device_get(reference),
        'expected_shardings': [str(value.sharding) for value in jax.tree.leaves(reference)],
    }
    (tmp_path / 'inputs.pkl').write_bytes(pickle.dumps(payload))
    executable = owned_call.lower(buffers, controls, *arguments).compile()
    assert executable.memory_analysis().alias_size_in_bytes == sum(
        value.nbytes for value in buffers.values())
    actual = jax.block_until_ready(owned_call(buffers, controls, *arguments))
    assert owned_call.aot_status == 'written'
    for expected, observed in zip(jax.tree.leaves(reference), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(observed, expected)
    assert all(value.is_deleted() for value in buffers.values())
    assert not any(value.is_deleted() for value in jax.tree.leaves((controls, rings)))
    second_reference = jax.block_until_ready(reference_call(reference[0], *reference_arguments))
    next_buffers, next_controls = _split_owned_stream_buffers(actual[0])
    second = jax.block_until_ready(owned_call(next_buffers, next_controls, *arguments))
    for expected, observed in zip(
            jax.tree.leaves(second_reference), jax.tree.leaves(second), strict=True):
        np.testing.assert_array_equal(observed, expected)
    assert all(value.is_deleted() for value in next_buffers.values())
    np.testing.assert_array_equal(actual[1][0], reference[1][0])

    # A new interpreter has no original consumer implementation to trace or
    # lower. It must load the external executable, retaining the real ABI.
    child = r'''
import copy, pickle, sys
from pathlib import Path
import jax, numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from tpu_beam_search.beam_frontier_scheduler import _make_consumer_block
from tpu_beam_search.beam_owned_aot import owned_consumer_aot_cache
root = Path(sys.argv[1])
payload = pickle.loads((root / 'inputs.pkl').read_bytes())
mesh = Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
named = NamedSharding(mesh, P('core', None, None))
leaves, tree = jax.tree.flatten(payload['arguments'])
def fresh():
    return tree.unflatten([jax.device_put(np.array(value, copy=True), named if use_named else mesh.devices.flat[0])
                           for value, use_named in zip(leaves, payload['named'], strict=True)])
def forbidden(*args):
    raise AssertionError('original consumer was traced/lowered in fresh process')
def prepare(profile):
    with owned_consumer_aot_cache(root / 'aot', profile):
        return _make_consumer_block(forbidden, mesh, 2)[1]
profile = payload['profile']
owned = prepare(profile)
args = fresh()
for change in ('tree', 'dtype', 'sharding'):
    bad_buffers = dict(args[0])
    if change == 'tree':
        bad_buffers['unexpected'] = bad_buffers['a']
    elif change == 'dtype':
        bad_buffers['a'] = jax.device_put(np.zeros((1,1,128), np.float32), named)
    else:
        bad_buffers['a'] = jax.device_put(np.zeros((1,1,128), np.uint32), mesh.devices.flat[0])
    try:
        owned(bad_buffers, *args[1:])
    except ValueError as exc:
        assert 'argument signature mismatch before dispatch' in str(exc)
    else:
        raise AssertionError('mismatched ABI was accepted')
    assert not any(value.is_deleted() for value in jax.tree.leaves(args))
for field in ('source_sha256', 'consumer_static_config'):
    wrong = copy.deepcopy(profile)
    if field == 'source_sha256':
        wrong[field] = 'b' * 64
    else:
        wrong[field]['stop_on_found'] = False
    try:
        prepare(wrong)(*args)
    except ValueError as exc:
        assert 'execution identity mismatch before dispatch' in str(exc)
    else:
        raise AssertionError('mismatched source/static config was accepted')
    assert not any(value.is_deleted() for value in jax.tree.leaves(args))
actual = jax.block_until_ready(owned(*args))
assert owned.aot_status == 'loaded'
assert jax.tree.structure(actual) == jax.tree.structure(payload['expected'])
for value, expected, placement in zip(jax.tree.leaves(actual), jax.tree.leaves(payload['expected']),
                                      payload['expected_shardings'], strict=True):
    np.testing.assert_array_equal(value, expected)
    assert str(value.sharding) == placement
assert all(value.is_deleted() for value in args[0].values())
assert not any(value.is_deleted() for value in jax.tree.leaves(args[1:]))
def failed_dispatch(*unused):
    raise RuntimeError('device execution failed')
owned._compiled = failed_dispatch
owned._jitted = lambda *unused: (_ for _ in ()).throw(AssertionError('retried dispatch through JIT'))
try:
    owned(*fresh())
except RuntimeError as exc:
    assert str(exc) == 'device execution failed'
else:
    raise AssertionError('execution failure was swallowed')
print('fresh AOT load: exact PyTree/output/sharding/donation; mismatch before dispatch; no execution retry')
'''
    process = subprocess.run([sys.executable, '-c', child, str(tmp_path)],
                             text=True, capture_output=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr
    assert 'fresh AOT load: exact PyTree/output/sharding/donation' in process.stdout


@pytest.mark.parametrize('rings_per_consume', [1, 2])
@pytest.mark.parametrize('terminal_name', ['stop', 'error'])
def test_sharded_scheduler_stops_issuing_rings_after_ready_stop_control(
        rings_per_consume, terminal_name):
    from typing import NamedTuple
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
    from tpu_beam_search.beam_frontier_scheduler import (
        make_sharded_frontier_calls,
        run_sharded_frontier_depth,
    )

    ranks = len(jax.devices())
    mesh = Mesh(np.asarray(jax.devices()), ('core',))

    class State(NamedTuple):
        value: jax.Array
        error: jax.Array
        stop: jax.Array

    class LocalRound:
        candidate_capacity = 128

        def produce_frontier_ring(self, frontier, frontier_count, ring_index,
                                  score_one_slot, weights, generators,
                                  central, zobrist, **kwargs):
            del frontier, frontier_count, score_one_slot, weights
            del generators, central, zobrist, kwargs
            ring = _ring(0)
            return ring._replace(batch=ring.batch._replace(count=ring_index)), None

        def consume_ring(self, state, ring, depth, beam, force, neutral):
            del depth, beam, force, neutral
            terminal = ((ring.batch.count == 0)
                        & (jax.lax.axis_index('core') == ranks - 1))
            state = state._replace(**{
                terminal_name: getattr(state, terminal_name) | terminal,
                'value': state.value + jax.lax.psum(jnp.uint32(1), 'core'),
            })
            return state, jnp.zeros((1, 1, 128), jnp.uint32)

    specs = State(P('core', None), P('core', None), P('core', None))
    calls = make_sharded_frontier_calls(
        LocalRound(), mesh, state_specs=specs,
        score_one_slot=lambda parents, weights: jnp.zeros(
            (parents.shape[0], 1), jnp.float32),
        parents_per_slot=128, slot_count=1, move_count=1,
        weights_example=jnp.zeros((1,), jnp.float32),
        rings_per_consume=rings_per_consume)
    pool = CandidateOuterRingPool(
        ring_count=rings_per_consume, candidate_capacity=128, rank_count=ranks)
    initial = State(jnp.zeros((ranks, 1), jnp.uint32),
                    jnp.zeros((ranks, 1), jnp.uint32),
                    jnp.zeros((ranks, 1), jnp.uint32))
    state, jobs = run_sharded_frontier_depth(
        calls, pool, initial,
        jnp.zeros((ranks, 257, 2), jnp.uint8), (257,) * ranks,
        jnp.zeros((1,), jnp.float32), jnp.zeros((1, 2), jnp.int32),
        jnp.zeros((2,), jnp.uint8), jnp.zeros((2, 4), jnp.uint32),
        depth=jnp.zeros((1,), jnp.uint32),
        beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32).at[6].set(0xffffffff))

    assert len(jobs) == 1
    np.testing.assert_array_equal(np.asarray(state.value)[:, 0], ranks)
    np.testing.assert_array_equal(np.asarray(getattr(state, terminal_name))[:, 0],
                                  np.arange(ranks) == ranks - 1)
    assert pool.next_epoch == 1
    assert pool.snapshot() == ((0, 'Free'),) + ((None, 'Free'),) * (rings_per_consume - 1)


def test_sharded_frontier_calls_score_gathered_ring_outside_producer_jit():
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_frontier_scheduler import make_sharded_frontier_calls

    devices = jax.devices()
    ranks = len(devices)
    mesh = Mesh(np.asarray(devices), ('core',))
    scorer_calls = []

    class LocalRound:
        candidate_capacity = 256

        def produce_ring(self, parent_slots, generators, central, zobrist,
                         parent_counts, score_slots, parent_bases,
                         payload_ring_base, **kwargs):
            del generators, central, zobrist, parent_bases
            del payload_ring_base, kwargs
            live = jnp.arange(128, dtype=jnp.uint32)[None, :] < parent_counts[:, :1]
            weighted = score_slots[:, :, 0].astype(jnp.uint32) * live.astype(
                jnp.uint32) * jnp.asarray([1, 2], jnp.uint32)[:, None]
            count = weighted.sum(dtype=jnp.uint32).reshape((1,))
            return _ring(count, capacity=256)

        def consume_ring(self, state, ring, depth, beam, force, neutral):
            del ring, depth, beam, force, neutral
            return state, jnp.zeros((1, 1, 128), jnp.uint32)

    def score_ring(states, weights):
        scorer_calls.append((tuple(states.shape), tuple(weights.shape)))
        return (states[:, 0].astype(jnp.uint32) + states[:, 1].astype(
            jnp.uint32) * jnp.uint32(256))[:, None]

    calls = make_sharded_frontier_calls(
        LocalRound(), mesh, state_specs=P('core', None),
        score_ring=score_ring, parents_per_slot=128, slot_count=2,
        move_count=1, weights_example=jnp.zeros((1,), jnp.float32))

    parent_ids = jnp.arange(256, dtype=jnp.uint8)
    rank_ids = jnp.arange(ranks, dtype=jnp.uint8)
    frontier = jnp.stack((
        jnp.broadcast_to(parent_ids[None, :], (ranks, 256)),
        jnp.broadcast_to(rank_ids[:, None], (ranks, 256))), axis=-1)
    frontier_counts = jnp.asarray(
        [256 if rank == 0 else 129 if rank == 1 else 0
         for rank in range(ranks)], jnp.uint32)
    weights = jnp.zeros((1,), jnp.float32)
    ring = calls.producer(
        frontier, frontier_counts, jnp.asarray([0], jnp.uint32), weights,
        jnp.zeros((1, 2), jnp.int32), jnp.zeros((2,), jnp.uint8),
        jnp.zeros((4, 2), jnp.uint32), None, None)

    expected = np.zeros((ranks, 1), np.uint32)
    expected[0, 0] = 8128 + 2 * 24512
    if ranks > 1:
        expected[1, 0] = 40896 + 2 * 384
    np.testing.assert_array_equal(np.asarray(ring.batch.count), expected)
    assert scorer_calls == [((ranks * 256, 2), (1,))]


@pytest.mark.parametrize('capture_jobs', [True, False])
def test_sharded_frontier_scores_one_rank_local_batch_per_window(capture_jobs):
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
    from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
    from tpu_beam_search.beam_frontier_scheduler import (
        make_sharded_frontier_calls,
        run_sharded_frontier_depth,
    )

    devices = jax.devices()
    ranks = len(devices)
    mesh = Mesh(np.asarray(devices), ('core',))
    parent_pitch = 256
    frontier_width = 1025
    counts = tuple(1025 if rank == 0 else 0 if rank == ranks - 1 else 773
                   for rank in range(ranks))
    ids = np.arange(frontier_width, dtype=np.uint32)[None, :] + (
        np.arange(ranks, dtype=np.uint32)[:, None] * 2048)
    frontier = jax.device_put(
        np.stack((ids & 255, ids >> 8), axis=-1).astype(np.uint8),
        NamedSharding(mesh, P('core', None, None)))
    weights = jnp.asarray([7], jnp.uint32)

    class LocalRound:
        candidate_capacity = parent_pitch

        def produce_ring(self, parent_slots, generators, central, zobrist,
                         parent_counts, score_slots, parent_bases,
                         payload_ring_base, **kwargs):
            del generators, central, zobrist, kwargs
            slot_offsets = jnp.arange(128, dtype=jnp.uint32)[None, :]
            live = slot_offsets < parent_counts
            ids = (parent_slots[:, :, 0].astype(jnp.uint32)
                   | parent_slots[:, :, 1].astype(jnp.uint32) << 8)
            absolute_parents = parent_bases[:, :1] + slot_offsets
            payload_ids = payload_ring_base[0] + jnp.arange(parent_pitch, dtype=jnp.uint32)
            ring = _ring(live.sum(dtype=jnp.uint32), capacity=parent_pitch)
            words = ring.batch.words.at[0].set(jnp.where(live, ids, 0).reshape(-1))
            words = words.at[1].set(jnp.where(live, absolute_parents, 0).reshape(-1))
            words = words.at[2].set(jnp.where(live.reshape(-1), payload_ids, 0))
            keys = jnp.where(live, score_slots[:, :, 0], jnp.uint32(0xffffffff))
            words = words.at[6].set(keys.reshape(-1))
            return ring._replace(batch=ring.batch._replace(words=words))

        def consume_ring(self, state, ring, depth, beam, force, neutral):
            del depth, beam, force, neutral
            return state + ring.batch.count, ring.batch.words[None, ...]

    @jax.jit
    def score_local(states, offset):
        parent_ids = (states[:, 0].astype(jnp.uint32)
                      | states[:, 1].astype(jnp.uint32) << 8)
        return (3 * parent_ids + offset[0])[:, None]

    score_device = jax.jit(jax.shard_map(
        score_local, mesh=mesh, in_specs=(P('core', None), P()),
        out_specs=P('core', None)))
    observed_parent_shapes = []

    def score_ring(states, weights):
        assert states.sharding.is_equivalent_to(NamedSharding(mesh, P('core', None)), 2)
        observed_parent_shapes.append(states.shape)
        return score_device(states, weights)

    expected = np.zeros((5, ranks, 1, 8, parent_pitch), np.uint32)
    expected[:, :, :, 6, :] = 0xffffffff
    for epoch in range(5):
        for rank, count in enumerate(counts):
            start = epoch * parent_pitch
            live = min(parent_pitch, max(0, count - start))
            parents = ids[rank, start:start + live]
            expected[epoch, rank, 0, 0, :live] = parents
            expected[epoch, rank, 0, 1, :live] = np.arange(start, start + live)
            expected[epoch, rank, 0, 2, :live] = np.arange(start, start + live)
            expected[epoch, rank, 0, 6, :live] = 3 * parents + 7

    for width, slots, last_epochs in (
            (1, 2, (4, 3)), (2, 2, (4, 3)), (2, 4, (4, 1, 2, 3))):
        calls = make_sharded_frontier_calls(
            LocalRound(), mesh, state_specs=P('core', None),
            score_ring=score_ring, parents_per_slot=128, slot_count=2,
            move_count=1, weights_example=weights, rings_per_consume=width)
        pool = CandidateOuterRingPool(
            ring_count=slots, candidate_capacity=parent_pitch, rank_count=ranks)
        consumed_counts = []
        block = calls.consumer_block
        if block is not None:
            window_sharding = NamedSharding(mesh, P(None, 'core', None, None))

            def observe_window(state, window, count, *args):
                assert isinstance(window, CandidateRingBatch)
                assert window.batch.words.shape == (width, ranks, 8, parent_pitch)
                assert window.batch.words.sharding.is_equivalent_to(window_sharding, 4)
                assert count.sharding.is_equivalent_to(NamedSharding(mesh, P()), 0)
                consumed_counts.append(int(count))
                return block.call(state, window, count, *args)

            calls = calls._replace(consumer_block=block._replace(call=observe_window))
        observed_parent_shapes.clear()
        state, jobs = run_sharded_frontier_depth(
            calls, pool, jnp.zeros((ranks, 1), jnp.uint32), frontier, counts,
            weights, jnp.zeros((1, 2), jnp.int32), jnp.zeros((2,), jnp.uint8),
            jnp.zeros((2, 4), jnp.uint32), depth=jnp.zeros((1,), jnp.uint32),
            beam=jnp.zeros((2, 128), jnp.uint32),
            force=jnp.zeros((1,), jnp.uint32),
            neutral=jnp.zeros((8, parent_pitch), jnp.uint32), capture_jobs=capture_jobs)

        assert observed_parent_shapes == [
            (ranks * width * parent_pitch, 2)] * (5 if width == 1 else 3)
        assert consumed_counts == ([] if width == 1 else [2, 2, 1])
        np.testing.assert_array_equal(np.asarray(state)[:, 0], counts)
        if capture_jobs:
            np.testing.assert_array_equal(np.asarray(jobs), expected)
        else:
            assert jobs == ()
        assert pool.next_epoch == 5
        assert pool.snapshot() == tuple((epoch, 'Free') for epoch in last_epochs)


@pytest.mark.parametrize('case', ['stop', 'producer_error', 'producer_geometry', 'consumer_error'])
def test_external_window_lookahead_drains_work_without_consuming_later_epochs(monkeypatch, case):
    from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
    from tpu_beam_search.beam_frontier_scheduler import (
        ShardedFrontierCalls, _ConsumerBlock, run_sharded_frontier_depth,
    )

    events = []
    ring = jax.tree.map(lambda value: value[None], _ring(0))
    window = jax.tree.map(lambda value: jnp.stack((value, value)), ring)
    malformed = jax.tree.map(lambda value: value[None], ring)
    pool = CandidateOuterRingPool(ring_count=4, candidate_capacity=128, rank_count=1)

    def per_ring(*args):
        pytest.fail('the window entry point must not fall back to per-ring calls')

    def produce(frontier, counts, first, count, *args):
        events.append(('produce', int(first[0]), int(count)))
        if int(first[0]) == 2:
            if case == 'producer_error':
                raise RuntimeError('next producer failed')
            if case == 'producer_geometry':
                return malformed
        return window

    status = jnp.asarray((1, 1) if case == 'stop' else (2, 0), jnp.int32)
    result = (jnp.uint32(9), (11, 12), status)

    def consume(state, rings, count, *args):
        assert rings is window
        events.append(('consume', int(count)))
        return result

    def wait(value):
        assert value is result
        events.append(('wait',))
        if case == 'consumer_error':
            raise RuntimeError('current consumer failed')
        return value

    drain = pool._block_value

    def track_drain(value):
        events.append(('drain',))
        if case == 'stop':
            assert len(value) == 1 and value[0] is window
        else:
            assert value[0] is result
            assert len(value[1]) == 1 and value[1][0] is window
            if case == 'producer_error':
                assert not value[2]
            else:
                assert len(value[2]) == 1
                assert value[2][0] is (malformed if case == 'producer_geometry' else window)
        return drain(value)

    monkeypatch.setattr(jax, 'block_until_ready', wait)
    monkeypatch.setattr(pool, '_block_value', track_drain)
    calls = ShardedFrontierCalls(
        per_ring, per_ring, 1, 128, 128, 1, 1, 0, 0, False, False, None,
        _ConsumerBlock(2, per_ring, per_ring, consume, produce))

    def run():
        return run_sharded_frontier_depth(
            calls, pool, None, jnp.zeros((1, 513, 2), jnp.uint8), (513,),
            None, jnp.zeros((1, 2), jnp.int32), None, None,
            depth=None, beam=None, force=None, neutral=None)

    if case == 'stop':
        state, jobs = run()
        assert int(state) == 9 and jobs == (11,)
        completed = 1
    elif case == 'producer_error':
        with pytest.raises(RuntimeError, match='next producer failed'):
            run()
        completed = 2
    elif case == 'producer_geometry':
        with pytest.raises(ValueError, match='candidate ring'):
            run()
        completed = 2
    else:
        with pytest.raises(RuntimeError, match='current consumer failed'):
            run()
        completed = 0

    assert events == [('produce', 0, 2), ('consume', 2), ('produce', 2, 2),
                      ('wait',), ('drain',)]
    assert pool.next_epoch == completed
    assert pool.snapshot() == tuple(
        (index if index < completed else None, 'Free') for index in range(4))


@pytest.mark.parametrize('rings_per_consume, wrap_consumer', [(1, False), (2, False), (2, True)])
def test_sharded_frontier_indexed_scorer_selects_runtime_table_for_each_ring(
        rings_per_consume, wrap_consumer):
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
    from tpu_beam_search.beam_frontier_scheduler import (
        make_sharded_frontier_calls,
        run_sharded_frontier_depth,
    )

    devices = jax.devices()
    ranks = len(devices)
    mesh = Mesh(np.asarray(devices), ('core',))

    class LocalRound:
        candidate_capacity = 256

        def produce_ring(self, parent_slots, generators, central, zobrist,
                         parent_counts, score_slots, parent_bases,
                         payload_ring_base, **kwargs):
            del parent_slots, generators, central, zobrist, parent_bases
            del payload_ring_base, kwargs
            live = jnp.arange(256, dtype=jnp.uint32)[None, :] < parent_counts[:, :1]
            count = (score_slots[:, :, 0].astype(jnp.uint32) * live).sum(
                dtype=jnp.uint32)
            return _ring(count, capacity=256)

        def consume_ring(self, state, ring, depth, beam, force, neutral):
            del depth, beam, force, neutral
            return state + ring.batch.count, jnp.full(
                (1, 1, 128), ring.batch.count[0], jnp.uint32)

    scorer_ordinals = []
    def score_ring_by_ring(states, score_table, ring_index):
        scorer_ordinals.append(int(np.asarray(ring_index)[0]))
        epoch_keys = jnp.take(
            score_table, ring_index[0].astype(jnp.int32), axis=0)
        parent_ids = (states[:, 0].astype(jnp.uint32)
                      | (states[:, 1].astype(jnp.uint32) << jnp.uint32(8)))
        return epoch_keys + parent_ids[:, None]

    table = jnp.broadcast_to(
        jnp.arange(1, 6, dtype=jnp.uint32)[:, None, None],
        (5, ranks * 256, 1))
    calls = make_sharded_frontier_calls(
        LocalRound(), mesh, state_specs=P('core', None),
        score_ring_by_ring=score_ring_by_ring,
        parents_per_slot=256, slot_count=1, move_count=1,
        weights_example=table, rings_per_consume=rings_per_consume)
    block_counts = []
    block = calls.consumer_block
    if block is not None:
        def observe_block(state, rings, count, *args):
            block_counts.append(int(count))
            return block.call(state, rings, count, *args)

        calls = calls._replace(consumer_block=block._replace(call=observe_block))
    consumer_calls = []
    if wrap_consumer:
        original_consumer = calls.consumer

        def observe_consumer(*args):
            consumer_calls.append(1)
            return original_consumer(*args)

        calls = calls._replace(consumer=observe_consumer)
    counts = tuple(1025 if rank == 0 else 0 if rank == ranks - 1 else 1024
                   for rank in range(ranks))
    frontier_values = np.zeros((ranks, 1025, 2), np.uint8)
    for rank in range(ranks):
        parent_ids = rank * 2048 + np.arange(1025, dtype=np.uint32)
        frontier_values[rank, :, 0] = (parent_ids & 0xFF).astype(np.uint8)
        frontier_values[rank, :, 1] = (parent_ids >> 8).astype(np.uint8)
    frontier = jnp.asarray(frontier_values)
    pool = CandidateOuterRingPool(
        ring_count=2, candidate_capacity=256, rank_count=ranks)

    state, jobs = run_sharded_frontier_depth(
        calls, pool, jnp.zeros((ranks, 1), jnp.uint32), frontier, counts,
        table, jnp.zeros((1, 2), jnp.int32), jnp.zeros((2,), jnp.uint8),
        jnp.zeros((2, 4), jnp.uint32), depth=jnp.zeros((1,), jnp.uint32),
        beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 256), jnp.uint32).at[6].set(0xFFFFFFFF))

    expected_by_rank = []
    for rank, count in enumerate(counts):
        rank_jobs = []
        for epoch in range(5):
            live = max(0, min(256, count - epoch * 256))
            first_parent = rank * 2048 + epoch * 256
            rank_jobs.append(live * (epoch + 1 + first_parent) + live * (live - 1) // 2)
        expected_by_rank.append(rank_jobs)
    expected = np.asarray(expected_by_rank, np.uint32).T
    np.testing.assert_array_equal(np.asarray(state)[:, 0], expected.sum(axis=0))
    assert len(jobs) == 5
    np.testing.assert_array_equal(np.asarray(jobs)[:, :, 0, 0, 0], expected)
    assert scorer_ordinals == [0, 1, 2, 3, 4]
    assert block_counts == ([2, 2, 1] if rings_per_consume == 2 and not wrap_consumer else [])
    assert len(consumer_calls) == (5 if wrap_consumer else 0)
    assert pool.next_epoch == 5
    assert pool.snapshot() == ((4, 'Free'), (3, 'Free'))


def test_scheduler_rewinds_ring_after_synchronous_consumer_failure():
    import pytest
    from tpu_beam_search.beam_candidate_outer_ring import CandidateOuterRingPool
    from tpu_beam_search.beam_frontier_scheduler import run_sharded_frontier_depth

    def produce(*args):
        del args
        return jax.tree.map(lambda value: value[None, ...], _ring(1))

    def consume(*args):
        del args
        raise RuntimeError('synchronous consumer dispatch failed')

    calls = SimpleNamespace(
        producer=produce,
        consumer=consume,
        world_size=1,
        candidate_capacity=128,
        parents_per_slot=128,
        slot_count=1,
        move_count=1,
        has_k1_table=False,
        has_suffix_words=False,
    )
    pool = CandidateOuterRingPool(
        ring_count=1, candidate_capacity=128, rank_count=1)

    with pytest.raises(RuntimeError, match='synchronous consumer dispatch failed'):
        run_sharded_frontier_depth(
            calls,
            pool,
            jnp.zeros((1,), jnp.uint32),
            jnp.zeros((1, 128, 2), jnp.uint8),
            (1,),
            jnp.zeros((1,), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            jnp.zeros((2,), jnp.uint8),
            jnp.zeros((2, 4), jnp.uint32),
            depth=jnp.zeros((1,), jnp.uint32),
            beam=jnp.zeros((2, 128), jnp.uint32),
            force=jnp.zeros((1,), jnp.uint32),
            neutral=jnp.zeros((8, 128), jnp.uint32).at[6].set(0xFFFFFFFF),
        )

    assert pool.next_epoch == 0
    assert pool.snapshot() == ((None, 'Free'),)
    assert pool.begin_production(epoch=0) == 0
