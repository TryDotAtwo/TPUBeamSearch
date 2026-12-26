from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _fixtures():
    from jax.sharding import Mesh
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_beam_search.beam_runner import StreamRoundState

    mesh = Mesh(np.asarray(jax.devices()[:1]), ('core',))
    frontier = jnp.zeros((128, 16), jnp.uint8)
    current = PublishedBeamDepth(
        0, (frontier,), (1,), RankHistoryStore(world_size=1))
    streams = StreamRoundState(
        jnp.full((1, 1, 8, 128), 7, jnp.uint32),
        jnp.full((1, 1, 8, 128), 8, jnp.uint32),
        jnp.full((1, 1, 8, 128), 9, jnp.uint32),
        jnp.full((1, 2, 128), 10, jnp.uint32),
        jnp.full((1, 2, 128), 11, jnp.uint32),
        jnp.full((1, 1, 128), 12, jnp.uint32),
        jnp.full((1, 4, 128), 13, jnp.uint32),
        jnp.full((1, 2, 128), 14, jnp.uint32),
        jnp.full((1, 2, 128), 15, jnp.uint32),
        jnp.full((1, 1, 128), 16, jnp.uint32))
    round_state = CandidateRoundState(
        streams, jnp.full((1, 10, 128), 21, jnp.uint32),
        jnp.zeros((1, 4, 128), jnp.uint32)
        .at[0, 0, 0].set(1).at[0, 2, 0].set(1),
        jnp.zeros((1, 1, 128), jnp.uint32),
        jnp.zeros((1, 1, 128), jnp.uint32))
    zero = jnp.zeros
    final_template = FinalMaterializationState(
        zero((1, 128, 16), jnp.uint8), zero((1, 1, 5, 128), jnp.uint32),
        zero((1, 1, 128), jnp.uint32), zero((1, 2, 128), jnp.uint32),
        zero((1, 1, 128), jnp.uint32), zero((1, 2, 128), jnp.uint32),
        zero((1, 1, 128), jnp.uint32))
    return mesh, current, round_state, final_template


def test_depth_driver_resets_only_ephemeral_state_and_publishes_atomically(monkeypatch):
    from tpu_beam_search.beam_depth_driver import run_sharded_beam_depth
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore

    mesh, current, round_state, final_template = _fixtures()
    calls = SimpleNamespace(world_size=1, mesh=mesh)
    pool = SimpleNamespace(rank_count=1)
    jobs = (jnp.zeros((1, 1, 2, 128), jnp.uint32),)
    observed = {}

    def scheduler(actual_calls, actual_pool, state, frontier, counts,
                  weights, generators, central, zobrist, **kwargs):
        del actual_calls, actual_pool, counts, weights, generators
        del central, zobrist
        np.testing.assert_array_equal(np.asarray(kwargs['depth']), [1])
        observed['frontier'] = frontier
        np.testing.assert_array_equal(np.asarray(state.streams.a[..., 6, :]), 0xffffffff)
        np.testing.assert_array_equal(np.asarray(state.streams.a[..., :6, :]), 0)
        np.testing.assert_array_equal(np.asarray(state.streams.b[..., :6, :]), 0)
        np.testing.assert_array_equal(np.asarray(state.solved), 21)
        np.testing.assert_array_equal(
            np.asarray(state.solved_control[0, :, 0]), [1, 0, 1, 0])
        assert not np.asarray(state.error).any()
        assert not np.asarray(state.stop).any()
        return state, jobs

    monkeypatch.setattr(
        'tpu_beam_search.beam_depth_driver.run_sharded_frontier_depth', scheduler)

    def final_call(streams, prior_error, beam, parents, generators, state):
        np.testing.assert_array_equal(np.asarray(streams.a[..., 6, :]), 0xffffffff)
        assert not np.asarray(prior_error).any()
        assert parents.shape == (1, 128, 16)
        assert not np.asarray(state.frontier).any()
        assert not np.asarray(state.history).any()
        return (state, jnp.array([1], jnp.uint32),
                jnp.zeros((2, 128), jnp.uint32),
                jnp.zeros((2, 128), jnp.uint32),
                jnp.zeros((1, 1, 128), jnp.uint32),
                jnp.zeros((1, 1, 128), jnp.uint32),
                jnp.zeros((1, 128), jnp.uint32),
                jnp.zeros((1, 128), jnp.uint32),
                jnp.array([34], jnp.uint32),
                jnp.zeros((1, 1, 128), jnp.uint32),
                jnp.zeros((1, 1, 128), jnp.uint32),
                jnp.zeros((1, 2, 128), jnp.uint32),
                jnp.zeros((1, 2, 128), jnp.uint32))

    def publish(old, outputs):
        assert old is current
        assert outputs[0].error.shape == (1, 1, 128)
        history = RankHistoryStore(world_size=1)
        history.append_all_rank_layer(
            (((0, HistoryEntry(0, 0)),),), target_counts=(1,), depth=0)
        return PublishedBeamDepth(1, old.frontiers, (1,), history)

    final_call.publish = publish
    result = run_sharded_beam_depth(
        current, calls, pool, round_state, final_call, final_template,
        jnp.zeros((1,), jnp.float32), jnp.zeros((1, 16), jnp.int32),
        jnp.zeros((16,), jnp.uint8), jnp.zeros((4, 16), jnp.uint32),
        beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32).at[6].set(0xffffffff),
        parents_per_slot=128, slot_count=1)

    assert result.status == 'published'
    assert int(result.final_outputs.exact_threshold[0]) == 34
    assert result.published.depth == 1
    assert result.round_state.solved is round_state.solved
    assert len(result.jobs) == 1 and result.jobs[0] is jobs[0]
    assert observed['frontier'].shape == (1, 128, 16)
    assert current.depth == 0


def test_depth_driver_does_not_finalize_after_stop(monkeypatch):
    from tpu_beam_search.beam_depth_driver import run_sharded_beam_depth

    mesh, current, round_state, final_template = _fixtures()
    calls = SimpleNamespace(world_size=1, mesh=mesh)
    pool = SimpleNamespace(rank_count=1)
    stopped = round_state._replace(
        stop=jnp.zeros((1, 1, 128), jnp.uint32).at[0, 0, 0].set(1))

    def scheduler(*args, **kwargs):
        del args, kwargs
        return stopped, ()

    monkeypatch.setattr(
        'tpu_beam_search.beam_depth_driver.run_sharded_frontier_depth', scheduler)

    def should_not_finalize(*args, **kwargs):
        del args, kwargs
        raise AssertionError('solved/fatal stop must bypass final selection')

    should_not_finalize.publish = should_not_finalize
    result = run_sharded_beam_depth(
        current, calls, pool, round_state, should_not_finalize, final_template,
        jnp.zeros((1,), jnp.float32), jnp.zeros((1, 16), jnp.int32),
        jnp.zeros((16,), jnp.uint8), jnp.zeros((4, 16), jnp.uint32),
        beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32).at[6].set(0xffffffff),
        parents_per_slot=128, slot_count=1)

    assert result.status == 'stop'
    assert result.published is current
    assert result.round_state is stopped


def test_depth_driver_does_not_publish_after_common_round_error(monkeypatch):
    from tpu_beam_search.beam_depth_driver import run_sharded_beam_depth

    mesh, current, round_state, final_template = _fixtures()
    calls = SimpleNamespace(world_size=1, mesh=mesh)
    pool = SimpleNamespace(rank_count=1)
    failed = round_state._replace(
        error=jnp.zeros((1, 1, 128), jnp.uint32).at[0, 0, 0].set(1))

    def scheduler(*args, **kwargs):
        del args, kwargs
        return failed, ()

    monkeypatch.setattr(
        'tpu_beam_search.beam_depth_driver.run_sharded_frontier_depth', scheduler)

    def should_not_finalize(*args, **kwargs):
        del args, kwargs
        raise AssertionError('common round error must bypass final publication')

    should_not_finalize.publish = should_not_finalize
    result = run_sharded_beam_depth(
        current, calls, pool, round_state, should_not_finalize, final_template,
        jnp.zeros((1,), jnp.float32), jnp.zeros((1, 16), jnp.int32),
        jnp.zeros((16,), jnp.uint8), jnp.zeros((4, 16), jnp.uint32),
        beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32).at[6].set(0xffffffff),
        parents_per_slot=128, slot_count=1)

    assert result.status == 'error'
    assert result.published is current
    assert result.round_state is failed
    assert result.final_outputs is None
    assert [len(layers) for layers in current.history._layers] == [0]


def test_depth_driver_retains_compact_final_failure_diagnostics(monkeypatch):
    from tpu_beam_search.beam_depth_driver import (
        FinalDepthDiagnostics,
        run_sharded_beam_depth,
    )

    mesh, current, round_state, final_template = _fixtures()
    calls = SimpleNamespace(world_size=1, mesh=mesh)
    pool = SimpleNamespace(rank_count=1)

    def scheduler(actual_calls, actual_pool, state, *args, **kwargs):
        del actual_calls, actual_pool, args, kwargs
        return state, ()

    monkeypatch.setattr(
        'tpu_beam_search.beam_depth_driver.run_sharded_frontier_depth', scheduler)

    def final_call(streams, prior_error, beam, parents, generators, state):
        del streams, prior_error, beam, parents, generators
        error = jnp.zeros((1, 1, 128), jnp.uint32).at[0, 0, 0].set(1)
        response = jnp.zeros_like(error)
        history = jnp.zeros_like(error).at[0, 0, 0].set(1)
        response_control = jnp.zeros((1, 2, 128), jnp.uint32)
        history_control = jnp.zeros((1, 2, 128), jnp.uint32).at[0, 1, 0].set(1)
        zero = jnp.zeros_like(error)
        return (
            state._replace(error=error),
            jnp.zeros((1,), jnp.uint32),
            jnp.zeros((2, 128), jnp.uint32),
            jnp.zeros((2, 128), jnp.uint32),
            response,
            history,
            zero,
            zero,
            jnp.array([0], jnp.uint32),
            zero,
            zero,
            response_control,
            history_control,
        )

    final_call.publish = lambda old, outputs: old
    result = run_sharded_beam_depth(
        current, calls, pool, round_state, final_call, final_template,
        jnp.zeros((1,), jnp.float32), jnp.zeros((1, 16), jnp.int32),
        jnp.zeros((16,), jnp.uint8), jnp.zeros((4, 16), jnp.uint32),
        beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32).at[6].set(0xffffffff),
        parents_per_slot=128, slot_count=1)

    assert result.status == 'error'
    assert isinstance(result.final_outputs, FinalDepthDiagnostics)
    assert int(result.final_outputs.materialization_error[0, 0, 0]) == 1
    assert int(result.final_outputs.response_error[0, 0, 0]) == 0
    assert int(result.final_outputs.history_error[0, 0, 0]) == 1
    assert int(result.final_outputs.selection_error[0, 0, 0]) == 0
    assert int(result.final_outputs.delivery_error[0, 0, 0]) == 0
    assert int(result.final_outputs.prior_error[0, 0, 0]) == 0
    assert int(result.final_outputs.flush_error[0, 0, 0]) == 0
    assert int(result.final_outputs.response_control[0, 1, 0]) == 0
    assert int(result.final_outputs.history_control[0, 1, 0]) == 1


def test_stream_depth_reset_restores_empty_score_sentinels():
    from tpu_beam_search.beam_depth_driver import reset_stream_round_state

    _, _, state, _ = _fixtures()
    reset = reset_stream_round_state(state.streams)
    assert reset.a.committed == state.streams.a.committed
    np.testing.assert_array_equal(np.asarray(reset.a[..., 6, :]), 0xffffffff)
    np.testing.assert_array_equal(np.asarray(reset.b[..., 6, :]), 0xffffffff)
    for value in (reset.controls, reset.hist_a, reset.hist_b, reset.hist_active,
                  reset.epoch, reset.threshold_a, reset.threshold_b,
                  reset.threshold_active):
        assert not np.asarray(value).any()


def test_sharded_stream_depth_reset_builds_neutral_banks_directly():
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_depth_driver import (
        make_sharded_search_state_templates,
        reset_stream_round_state,
    )

    devices = jax.local_devices(backend='cpu')[:4]
    if len(devices) != 4:
        pytest.skip('requires four CPU devices (--xla_force_host_platform_device_count=4)')
    mesh = Mesh(np.asarray(devices), ('core',))
    parked = make_sharded_search_state_templates(
        mesh, shard_count=2, bank_capacity=256, histogram_width=128,
        frontier_capacity=256, state_width=16, shape_only=True).round_state.streams
    dirty = jax.tree.map(lambda value: jax.device_put(
        np.full(value.shape, 57, dtype=value.dtype), value.sharding), parked)
    neutral = np.zeros(parked.a.shape, dtype=np.uint32)
    neutral[..., 6, :] = np.iinfo(np.uint32).max

    for before in (parked, dirty):
        after = reset_stream_round_state(before)
        for bank in (after.a, after.b):
            assert bank.sharding.mesh == mesh and bank.sharding.spec == P('core')
            assert len(bank.addressable_shards) == 4
            np.testing.assert_array_equal(bank, neutral)

    lowered = jax.jit(reset_stream_round_state).lower(dirty)
    assert 'stablehlo.scatter' not in str(lowered.compiler_ir('stablehlo'))


def test_search_call_factory_connects_rank_sharded_finalization():
    from tpu_beam_search.beam_depth_driver import make_sharded_search_calls

    mesh, _, _, _ = _fixtures()
    calls = make_sharded_search_calls(
        mesh, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stop_on_found=True, candidate_capacity=128,
        parents_per_slot=64, slot_count=1, move_count=2, state_len=16,
        weights_example=jnp.zeros((1,), jnp.float32),
        score_one_slot=lambda parents, weights: jnp.zeros(
            (parents.shape[0], 2), jnp.float32),
        max_beam_count=3,final_chunk_width=4096)

    assert calls.frontier_calls.world_size == mesh.size
    assert calls.frontier_calls.candidate_capacity == 128
    assert calls.frontier_calls.mesh is mesh
    assert calls.candidate_round.stream_round_call is not None
    assert callable(calls.final_depth_call.publish)
    assert calls.final_depth_call.max_beam_count == 3
    assert calls.final_depth_call.selection_capacity == 128
    assert calls.final_depth_call.final_chunk_width == 4096


def test_search_call_factory_rejects_invalid_final_chunk_width():
    from tpu_beam_search.beam_depth_driver import make_sharded_search_calls

    mesh, _, _, _ = _fixtures()
    with pytest.raises(ValueError, match='final_chunk_width'):
        make_sharded_search_calls(
            mesh, bins=8, period=1, clean_ready_threshold=120,
            dirty_trigger=1, stop_on_found=True, candidate_capacity=128,
            parents_per_slot=64, slot_count=1, move_count=2, state_len=16,
            weights_example=jnp.zeros((1,), jnp.float32),
            score_one_slot=lambda parents, weights: jnp.zeros(
                (parents.shape[0], 2), jnp.float32),
            max_beam_count=3,final_chunk_width=192)


def test_search_call_factory_requires_static_final_selection_kmax():
    from tpu_beam_search.beam_depth_driver import make_sharded_search_calls

    mesh, _, _, _ = _fixtures()
    with pytest.raises(ValueError, match='max_beam_count is required'):
        make_sharded_search_calls(
            mesh, bins=8, period=1, clean_ready_threshold=120,
            dirty_trigger=1, stop_on_found=True, candidate_capacity=128,
            parents_per_slot=64, slot_count=1, move_count=2, state_len=16,
            weights_example=jnp.zeros((1,), jnp.float32),
            score_one_slot=lambda parents, weights: jnp.zeros(
                (parents.shape[0], 2), jnp.float32))


def test_search_loop_reuses_depth_state_until_limit(monkeypatch):
    from tpu_beam_search.beam_depth_driver import (
        BeamDepthResult,
        ShardedSearchCalls,
        initialize_candidate_round_state,
        run_sharded_search,
    )
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth

    _, current, round_state, _ = _fixtures()
    round_state = initialize_candidate_round_state(round_state)
    calls = ShardedSearchCalls('round', 'frontier', 'final')
    observed = []

    def one_depth(old, frontier_calls, pool, state, final_call, *args, **kwargs):
        assert kwargs['capture_jobs'] is False
        del pool, args, kwargs
        assert frontier_calls == 'frontier'
        assert final_call == 'final'
        observed.append(old.depth)
        advanced = PublishedBeamDepth(
            old.depth + 1, old.frontiers, old.counts, old.history)
        return BeamDepthResult(advanced, state, (), 'published', None)

    monkeypatch.setattr(
        'tpu_beam_search.beam_depth_driver.run_sharded_beam_depth', one_depth)
    result = run_sharded_search(
        current, calls, object(), round_state, object(),
        jnp.zeros((1,), jnp.float32), jnp.zeros((1, 16), jnp.int32),
        jnp.zeros((16,), jnp.uint8), jnp.zeros((4, 16), jnp.uint32),
        max_depth=3, beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32),
        parents_per_slot=128, slot_count=1)

    assert observed == [0, 1, 2]
    assert result.status == 'depth_limit'
    assert result.depths_completed == 3
    assert result.published.depth == 3
    assert not result.solved.hits


def test_public_search_session_reuses_calls_and_resets_per_search_state(monkeypatch):
    from tpu_beam_search import (
        BeamSearchResult,
        make_sharded_search_calls,
        prepare_sharded_search_session,
    )

    mesh, current, round_state, final_template = _fixtures()
    calls = make_sharded_search_calls(
        mesh, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stop_on_found=True, candidate_capacity=128,
        parents_per_slot=64, slot_count=1, move_count=2, state_len=16,
        weights_example=jnp.zeros((1,), jnp.float32),
        score_one_slot=lambda parents, weights: jnp.zeros(
            (parents.shape[0], 2), jnp.float32),
        max_beam_count=3)
    session = prepare_sharded_search_session(
        calls, ring_count=2, round_state_template=round_state,
        final_state_template=final_template, weights=jnp.zeros((1,), jnp.float32),
        generators=jnp.zeros((2, 16), jnp.int32),
        central=jnp.zeros((16,), jnp.uint8),
        zobrist=jnp.zeros((4, 32), jnp.uint32),
        beam=jnp.zeros((2, 128), jnp.uint32),
        force=jnp.zeros((1,), jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32),
        parents_per_slot=64, slot_count=1)

    observed = []

    def search(current, actual_calls, pool, state, *args, **kwargs):
        del args, kwargs
        assert actual_calls is calls
        assert pool is session.pool
        assert not np.asarray(state.error).any()
        assert not np.asarray(state.stop).any()
        assert not np.asarray(state.solved).any()
        observed.append((current.frontiers[0], current.history, state))
        dirty = state._replace(
            solved=jnp.full_like(state.solved, 19),
            error=jnp.ones_like(state.error),
            stop=jnp.ones_like(state.stop))
        return BeamSearchResult(current, dirty, 'depth_limit', 0, object())

    monkeypatch.setattr('tpu_beam_search.beam_depth_driver.run_sharded_search', search)
    first = session.search((jnp.full((128, 16), 1, jnp.uint8),), (1,), max_depth=2)
    second = session.search((jnp.full((128, 16), 2, jnp.uint8),), (1,), max_depth=2)

    assert first.status == second.status == 'depth_limit'
    np.testing.assert_array_equal(np.asarray(observed[0][0][0]), 1)
    np.testing.assert_array_equal(np.asarray(observed[1][0][0]), 2)
    assert observed[0][1] is not observed[1][1]
    assert observed[0][2] is not observed[1][2]
    assert session.pool.next_epoch == 0

    def one_depth(actual_current, frontier_calls, pool, state, final_call,
                  final_template, weights, generators, central, zobrist, **kwargs):
        assert actual_current is current
        assert frontier_calls is calls.frontier_calls
        assert pool is session.pool
        assert state is round_state
        assert final_call is calls.final_depth_call
        assert final_template is session.final_state_template
        assert weights is session.weights
        assert generators is session.generators
        assert central is session.central
        assert zobrist is session.zobrist
        assert kwargs['parents_per_slot'] == 64
        assert kwargs['slot_count'] == 1
        return 'one-depth-result'

    monkeypatch.setattr(
        'tpu_beam_search.beam_depth_driver.run_sharded_beam_depth', one_depth)
    assert session.run_depth(current, round_state) == 'one-depth-result'

    with pytest.raises(ValueError, match='frontier shape'):
        session.search((jnp.zeros((128, 15), jnp.uint8),), (1,), max_depth=1)
    assert len(observed) == 2
    with pytest.raises(ValueError, match='frontier count'):
        session.search((jnp.zeros((128, 16), jnp.uint8),), (129,), max_depth=1)
    assert len(observed) == 2


def test_public_state_template_factory_returns_rank_sharded_search_scratch():
    from tpu_beam_search import make_sharded_search_state_templates

    mesh, _, _, _ = _fixtures()
    templates = make_sharded_search_state_templates(
        mesh, shard_count=2, bank_capacity=256, histogram_width=128,
        frontier_capacity=256, state_width=16)

    assert templates.round_state.streams.a.shape == (1, 2, 8, 256)
    assert templates.round_state.streams.controls.shape == (1, 2, 8, 128)
    assert templates.round_state.streams.hist_a.shape == (1, 4, 128)
    assert templates.round_state.solved.shape == (1, 10, 128)
    assert templates.final_state.frontier.shape == (1, 256, 16)
    assert templates.final_state.history.shape == (1, 2, 5, 128)
    for value in jax.tree_util.tree_leaves(templates):
        assert value.dtype in (jnp.uint32, jnp.uint8)
        assert len(value.addressable_shards) == 1
        assert value.addressable_shards[0].device == np.asarray(mesh.devices).reshape(-1)[0]

    for moves, history_fields in ((30, 1), (256, 5)):
        templates = make_sharded_search_state_templates(
            mesh, shard_count=2, bank_capacity=256, histogram_width=128,
            frontier_capacity=256, state_width=16, move_count=moves)
        assert templates.final_state.history.shape == (1, 2, history_fields, 128)

    from tpu_beam_search.beam_depth_driver import reset_final_materialization_state

    shapes = make_sharded_search_state_templates(
        mesh, shard_count=2, bank_capacity=256, histogram_width=128,
        frontier_capacity=256, state_width=16, shape_only=True)
    assert all(isinstance(value, jax.ShapeDtypeStruct) for value in jax.tree.leaves(shapes))
    final = reset_final_materialization_state(shapes.final_state)
    assert final.frontier.sharding == shapes.final_state.frontier.sharding
    assert not np.asarray(final.frontier).any()

    with pytest.raises(ValueError, match='128-aligned'):
        make_sharded_search_state_templates(
            mesh, shard_count=2, bank_capacity=192, histogram_width=128,
            frontier_capacity=256, state_width=16)


def test_public_result_replay_reconstructs_history_and_checks_goal_bytes():
    from tpu_beam_search import (
        BeamSearchResult,
        SolvedExtraction,
        SolvedHit,
        replay_sharded_search_result,
    )
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore

    _, _, round_state, _ = _fixtures()
    history = RankHistoryStore(world_size=1)
    history.append_rank_layer(
        0, ((0, HistoryEntry(0, 1)),), target_count=1)
    published = PublishedBeamDepth(
        1, (jnp.zeros((128, 3), jnp.uint8),), (1,), history)
    solved = SolvedExtraction(
        (SolvedHit(0, (17, 18, 19, 20), HistoryEntry(0, 1), 1, 0),),
        (1,), (False,))
    result = BeamSearchResult(published, round_state, 'stop', 1, solved)
    initial = np.asarray([10, 20, 30], np.uint8)
    generators = np.asarray([[0, 1, 2], [1, 0, 2]], np.int32)
    goal = initial[generators[1]]

    replayed = replay_sharded_search_result(
        result, initial, generators, goal)
    assert len(replayed) == 1
    assert replayed[0].path.moves == (1,)
    assert replayed[0].replay.reached_goal
    assert replayed[0].replay.final_state == tuple(int(x) for x in goal)

    wrong_goal = initial.copy()
    failed = replay_sharded_search_result(
        result, initial, generators, wrong_goal)
    assert not failed[0].replay.reached_goal


def test_public_replay_appends_k2_before_k1_and_checks_the_goal_bytes():
    from tpu_beam_search import (
        BeamSearchResult, SolvedExtraction, SolvedHit, replay_sharded_search_result,
    )
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore
    from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
    from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table

    _, _, round_state, _ = _fixtures()
    goal = np.arange(4, dtype=np.uint8)
    generators = np.asarray([[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], np.int32)
    zobrist = np.random.default_rng(17).integers(
        0, 1 << 32, size=(4, 16), dtype=np.uint32)
    neighborhood = prepare_k1_neighborhood(
        goal, generators, zobrist, state_len=4, radius=1,
        max_entries=4, bucket_count=8)
    suffix_table = prepare_k2_suffix_table(move_count=3, radius=1)
    touch = goal[generators[1]]
    initial = touch[generators[0]][generators[2]]
    touch_hash = tuple(map(int, np.bitwise_xor.reduce(
        zobrist[:, np.arange(4) * 4 + touch], axis=1)))
    history = RankHistoryStore(world_size=1)
    published = PublishedBeamDepth(
        0, (jnp.zeros((128, 4), jnp.uint8),), (1,), history)
    solved = SolvedExtraction(
        (SolvedHit(0, touch_hash, HistoryEntry(0, 2), 1, 1),), (1,), (False,))
    result = BeamSearchResult(published, round_state, 'stop', 0, solved)

    (replayed,) = replay_sharded_search_result(
        result, initial, generators, goal, suffix_table, k1_neighborhood=neighborhood)
    assert replayed.path.prefix.moves == (2,)
    assert replayed.path.suffix_moves == (0, 1)
    assert replayed.path.moves == (2, 0, 1)
    assert replayed.replay.reached_goal

    (incorrect_start,) = replay_sharded_search_result(
        result, touch, generators, goal, suffix_table, k1_neighborhood=neighborhood)
    assert not incorrect_start.replay.reached_goal

    corrupt_hit = solved.hits[0]._replace(solution_hash=(0, 0, 0, 0))
    corrupt = result._replace(solved=solved._replace(hits=(corrupt_hit,)))
    with pytest.raises(ValueError, match='touch hash is absent'):
        replay_sharded_search_result(
            corrupt, initial, generators, goal, suffix_table, k1_neighborhood=neighborhood)


def test_public_bounded_search_plan_reserves_only_requested_suffix_depth():
    from tpu_beam_search import plan_sharded_search_budget

    assert plan_sharded_search_budget(6, 2) == (4, 2)
    with pytest.raises(ValueError, match='max_steps'):
        plan_sharded_search_budget(-1, 2)
    with pytest.raises(ValueError, match='touch_bfs_radius'):
        plan_sharded_search_budget(6, 13)


@pytest.mark.parametrize(
    'max_steps,radius,distance',
    [(3, 2, 3), (2, 1, 3), (2, 0, 2), (1, 0, 1), (0, 0, 0), (0, 0, 3)])
def test_public_search_session_budgets_k1_touch(max_steps, radius, distance, monkeypatch):
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from tpu_beam_search import (
        beam_depth_driver,
        make_sharded_search_calls,
        make_sharded_search_state_templates,
        plan_sharded_search_budget,
        prepare_sharded_search_session,
        replay_sharded_search_result,
    )
    from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood

    mesh = Mesh(np.asarray(jax.devices()[:1]), ('core',))
    state_len = 7
    width = 16
    identity = np.arange(width, dtype=np.int32)
    rotation = identity.copy()
    rotation[:state_len] = np.roll(identity[:state_len], -1)
    generators = np.stack((rotation, np.argsort(rotation).astype(np.int32)))
    goal = np.zeros((width,), dtype=np.uint8)
    goal[:state_len] = np.arange(state_len, dtype=np.uint8)
    start = goal.copy()
    for _ in range(distance):
        start = start[rotation]
    zobrist = np.random.default_rng(123).integers(
        0, 1 << 32, size=(4, width * width), dtype=np.uint32)
    touch_radius = 0 if (max_steps, radius) == (2, 0) else 2
    forward_depth = max_steps - radius
    assert plan_sharded_search_budget(max_steps, touch_radius) == (forward_depth, radius)

    def build_neighborhood(effective_radius):
        return prepare_k1_neighborhood(
            goal, generators, zobrist, state_len=state_len, radius=effective_radius,
            max_entries=7, bucket_count=8)

    neighborhood = build_neighborhood(radius) if radius else None
    k1_table = jnp.asarray(neighborhood.table.words) if neighborhood else None
    weights = jnp.zeros((1,), jnp.float32)
    templates = make_sharded_search_state_templates(
        mesh, shard_count=1, bank_capacity=256, histogram_width=384,
        frontier_capacity=128, state_width=width, move_count=2)
    calls = make_sharded_search_calls(
        mesh, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stop_on_found=True, candidate_capacity=128,
        parents_per_slot=64, slot_count=1, move_count=2,
        state_len=state_len, weights_example=weights,
        score_ring=lambda parents, runtime_weights: jnp.broadcast_to(
            runtime_weights[0], (parents.shape[0], 2)),
        max_beam_count=2, bank_capacity=256, receive_capacity=0, score_max_q=0.0,
        bucket_count=8 if neighborhood else 0, k1_table_example=k1_table,
        canonical_bank_tail=True, compact_histograms=True,
        interpret=pltpu.InterpretParams())
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(2)
    neutral = jnp.zeros((8, 128), jnp.uint32).at[6].set(jnp.uint32(0xffffffff))
    options = dict(ring_count=2, round_state_template=templates.round_state,
        final_state_template=templates.final_state, weights=weights,
        generators=jnp.asarray(generators), central=jnp.asarray(goal),
        zobrist=jnp.asarray(zobrist), beam=beam, force=jnp.zeros((1,), jnp.uint32),
        neutral=neutral, parents_per_slot=64, slot_count=1, max_steps=max_steps,
        touch_bfs_radius=touch_radius)
    if radius == 1:
        with pytest.raises(ValueError, match='effective touch-BFS radius'):
            prepare_sharded_search_session(calls, **options, k1_neighborhood=build_neighborhood(2))
    if max_steps == 1:
        with pytest.raises(ValueError, match='requires immediate-child calls'):
            prepare_sharded_search_session(calls, **options, k1_neighborhood=build_neighborhood(0))
    session = prepare_sharded_search_session(calls, **options, k1_neighborhood=neighborhood)
    frontier = jnp.zeros((128, width), jnp.uint8).at[0].set(start)
    replayed_initials = []

    def verify_terminal_replay(result, initial, generators, goal, *, k1_neighborhood):
        assert k1_neighborhood is neighborhood
        replayed_initials.append(tuple(initial))
        return replay_sharded_search_result(
            result, initial, generators, goal, k1_neighborhood=k1_neighborhood)

    monkeypatch.setattr(beam_depth_driver, 'replay_sharded_search_result', verify_terminal_replay)

    with pytest.raises(ValueError, match='exactly one initial state'):
        session.search((frontier,), (2,))
    assert session.pool.next_epoch == 0
    result = session.search((frontier,), (1,))
    if max_steps == 0:
        assert session.pool.next_epoch == 0
        assert result.status == ('already_at_goal' if distance == 0 else 'depth_limit')
        assert not result.solved.hits
        assert not replayed_initials
        return
    if max_steps < distance:
        assert result.status == 'depth_limit' and result.depths_completed == 1
        assert not result.solved.hits
        assert not replayed_initials
        return

    assert result.status == 'stop' and session.pool.next_epoch == forward_depth
    assert result.published.depth == forward_depth - 1
    assert replayed_initials == [tuple(start)]
    (hit,) = result.solved.hits
    assert hit.depth == forward_depth and hit.suffix_id == 0
    (replayed,) = replay_sharded_search_result(
        result, start, generators, goal, k1_neighborhood=session.k1_neighborhood)
    assert replayed.path.prefix.moves == (1,) * forward_depth
    assert replayed.path.suffix_moves == (1,) * radius
    assert replayed.path.moves == (1,) * distance
    assert replayed.replay.reached_goal
    assert replayed.replay.final_state == tuple(map(int, goal))


@pytest.mark.parametrize('sparse_s2', [False, True])
def test_public_search_session_runs_two_cpu_pallas_searches_and_replays_both(sparse_s2):
    from jax.sharding import Mesh
    from tpu_beam_search import (
        initialize_candidate_round_state,
        make_sharded_search_calls,
        make_sharded_search_state_templates,
        prepare_sharded_search_session,
        replay_sharded_search_result,
    )
    from tpu_beam_search.beam_frontier_scheduler import _split_owned_stream_buffers

    mesh = Mesh(np.asarray(jax.devices()[:1]), ('core',))
    state_width = 16
    identity = np.arange(state_width, dtype=np.int32)
    generators = np.stack((identity.copy(), identity.copy()))
    generators[0, :2] = (1, 0)
    generators[1, 2:4] = (3, 2)
    goal = np.arange(state_width, dtype=np.uint8)
    zobrist = np.random.default_rng(123).integers(
        0, 1 << 32, size=(4, state_width, 256), dtype=np.uint32)
    zobrist = zobrist.reshape((4, state_width * 256))
    weights = jnp.zeros((1,), jnp.float32)
    templates = make_sharded_search_state_templates(
        mesh, shard_count=1, bank_capacity=256, histogram_width=384,
        frontier_capacity=128, state_width=state_width)
    round_template = initialize_candidate_round_state(templates.round_state)
    calls = make_sharded_search_calls(
        mesh, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stop_on_found=True, candidate_capacity=128,
        parents_per_slot=64, slot_count=1, move_count=2,
        state_len=state_width, weights_example=weights,
        score_ring=lambda parents, runtime_weights: jnp.broadcast_to(
            runtime_weights[0], (parents.shape[0], 2)),
        max_beam_count=2, bank_capacity=256, receive_capacity=0,
        score_max_q=0.0, canonical_bank_tail=True, compact_histograms=True,
        rings_per_consume=2, interpret=True)
    assert calls.frontier_calls.consumer_block.produce_window is not None
    beam = np.zeros((2, 128), np.uint32)
    beam[0, 0] = 2
    neutral = np.zeros((8, 128), np.uint32)
    neutral[6] = np.uint32(0xffffffff)
    session = prepare_sharded_search_session(
        calls, ring_count=2, round_state_template=round_template,
        final_state_template=templates.final_state, weights=weights,
        generators=jnp.asarray(generators), central=jnp.asarray(goal),
        zobrist=jnp.asarray(zobrist), beam=jnp.asarray(beam),
        force=jnp.zeros((1,), jnp.uint32), neutral=jnp.asarray(neutral),
        parents_per_slot=64, slot_count=1, sparse_s2=sparse_s2)

    starts = (
        goal[generators[0]],
        goal[generators[1]],
    )
    invalid_frontier = np.zeros((128, state_width), np.uint8)
    invalid_frontier[0] = starts[0]
    session.weights = jnp.asarray([jnp.nan], jnp.float32)
    solved_frontier = invalid_frontier.copy()
    solved_frontier[0] = goal
    solved_frontier[1:] = 255
    solved_frontier = (jnp.asarray(solved_frontier),)
    for budget in (0, 1):
        already_solved = session.search(solved_frontier, (1,), max_depth=budget)
        assert already_solved.status == 'already_at_goal'
        assert already_solved.depths_completed == already_solved.published.depth == 0
        assert not already_solved.solved.hits
        (replayed,) = replay_sharded_search_result(already_solved, goal, generators, goal)
        assert replayed.path.hit is None and replayed.path.moves == ()
        assert replayed.replay.reached_goal
        (wrong_goal,) = replay_sharded_search_result(
            already_solved, goal, generators, starts[0])
        assert not wrong_goal.replay.reached_goal

    no_moves = session.search((jnp.asarray(invalid_frontier),), (1,), max_depth=0)
    assert no_moves.status == 'depth_limit' and no_moves.depths_completed == 0
    assert no_moves.published.counts == (1,)
    assert not replay_sharded_search_result(no_moves, starts[0], generators, goal)
    assert session.pool.next_epoch == 0

    failed = session.search((jnp.asarray(invalid_frontier),), (1,), max_depth=1)
    assert failed.status == 'error'
    assert failed.published.depth == 0 and not failed.solved.hits
    assert session.pool.next_epoch == 1
    assert all(state == 'Free' for _, state in session.pool.snapshot())
    session.weights = weights

    results = []
    for start in starts:
        frontier = np.zeros((128, state_width), np.uint8)
        frontier[0] = start
        result = session.search((jnp.asarray(frontier),), (1,), max_depth=1)
        results.append(result)
        assert result.status == 'stop'
        assert len(result.solved.hits) == 1
        replayed = replay_sharded_search_result(
            result, start, generators, goal)
        assert len(replayed) == 1
        assert replayed[0].replay.reached_goal
        assert replayed[0].replay.final_state == tuple(int(x) for x in goal)

    assert session.pool.next_epoch == 3
    assert all(state == 'Free' for _, state in session.pool.snapshot())
    assert results[0].published.history is not results[1].published.history

    for state in (round_template, failed.round_state, results[0].round_state):
        streams, _ = _split_owned_stream_buffers(state)
        assert not any(value.is_deleted() for value in streams.values())


def test_solved_metadata_extracts_after_stop_with_one_based_path_depth():
    from tpu_beam_search.beam_depth_driver import (
        extract_solved_records,
        reconstruct_solved_prefixes,
    )
    from tpu_beam_search.beam_history import RankHistoryStore

    _, _, round_state, _ = _fixtures()
    arena = jnp.zeros((1, 10, 128), jnp.uint32)
    arena = arena.at[0, :4, 0].set(jnp.array([11, 12, 13, 14], jnp.uint32))
    arena = arena.at[0, 4:7, 0].set(jnp.array([0, 0, 0], jnp.uint32))
    arena = arena.at[0, 7, 0].set(7)
    arena = arena.at[0, 8, 0].set(1)
    arena = arena.at[0, 9, 0].set(0)
    control = jnp.zeros((1, 4, 128), jnp.uint32)
    control = control.at[0, 0, 0].set(1).at[0, 2, 0].set(1)
    round_state = round_state._replace(solved=arena, solved_control=control)

    solved = extract_solved_records(
        round_state, max_solution_depth=1, move_count=16)
    assert solved.attempted_by_rank == (1,)
    assert solved.overflow_by_rank == (False,)
    assert solved.hits[0].depth == 1
    assert solved.hits[0].solution_hash == (11, 12, 13, 14)
    prefixes = reconstruct_solved_prefixes(
        solved, RankHistoryStore(world_size=1), world_size=1, move_count=16)
    assert prefixes[0][1].moves == (7,)
    assert prefixes[0][1].parent_indices == (0,)


def test_solved_collector_overflow_is_explicit_and_retained_prefix_is_bounded():
    from tpu_beam_search.beam_depth_driver import extract_solved_records

    _, _, round_state, _ = _fixtures()
    arena = jnp.zeros((1, 10, 128), jnp.uint32)
    arena = arena.at[0, 8, :].set(1)
    control = jnp.zeros((1, 4, 128), jnp.uint32)
    control = control.at[0, 0, 0].set(129)
    control = control.at[0, 1, 0].set(1)
    control = control.at[0, 2, 0].set(1)
    round_state = round_state._replace(solved=arena, solved_control=control)

    solved = extract_solved_records(
        round_state, max_solution_depth=1, move_count=16)
    assert len(solved.hits) == 128
    assert solved.attempted_by_rank == (129,)
    assert solved.overflow_by_rank == (True,)


@pytest.mark.parametrize('raw_overflow', [False, True])
def test_bounded_collection_keeps_only_prior_accepted_paths_after_failure(monkeypatch, raw_overflow):
    from tpu_beam_search import beam_depth_driver as driver
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore
    from tpu_beam_search.beam_permutation_search import _BoundedSolutionCollection

    mesh, root, template, final_template = _fixtures()
    frontiers = root.frontiers * 2
    current = PublishedBeamDepth(0, frontiers, (1, 0), RankHistoryStore(world_size=2))
    state = driver.initialize_candidate_round_state(template)
    state, final_template = jax.tree.map(lambda value: value.repeat(2, axis=0), (state, final_template))
    start = np.array([0, 1], np.uint8)
    goal = start[::-1]
    moves = np.array([[1, 0], [1, 0], [0, 1]], np.int32)
    collection = _BoundedSolutionCollection(
        extra_depths=3, max_solutions=4, rank_count=2, move_count=3,
        replay=lambda result: driver.replay_sharded_search_result(result, start, moves, goal))
    finalized = []

    def scheduler(_calls, _pool, state, *_args, depth, **_kwargs):
        assert not np.asarray(state.solved_control).any()
        depth = int(depth[0])
        controls = np.zeros(state.solved_control.shape, np.uint32)
        arena = np.zeros(state.solved.shape, np.uint32)
        # Rank 1 repeats rank 0's move 0. Both first-depth paths share a goal hash.
        records = ((0, 1), (0, 0), (1, 0)) if depth == 1 else ((0, 2),)
        for rank, move in records:
            slot = int(controls[rank, 0, 0])
            arena[rank, 7:9, slot] = ((rank << 16) | (rank << 8) | move, depth)
            controls[rank, 0, 0] += 1
            controls[rank, 2, 0] = 1
        if depth == 2 and raw_overflow:
            controls[1, :3, 0] = (129, 1, 1)
        return state._replace(solved=jnp.asarray(arena), solved_control=jnp.asarray(controls)), ()

    def finalize(_streams, _error, _beam, _parents, _moves, scratch):
        finalized.append(True)
        if len(finalized) == 2:
            scratch = scratch._replace(error=scratch.error.at[:, 0, 0].set(1))
        return (scratch, *(None,) * 12)

    def publish(previous, outputs):
        if np.asarray(outputs[0].error).any():
            return previous
        history = RankHistoryStore(world_size=2)
        history.append_all_rank_layer((((0, HistoryEntry(0, 0)),), ()), target_counts=(1, 0), depth=0)
        return PublishedBeamDepth(1, previous.frontiers, (1, 0), history)

    monkeypatch.setattr(driver, 'run_sharded_frontier_depth', scheduler)
    monkeypatch.setattr(driver, '_rank_leading_frontiers', lambda frontiers, _: jnp.stack(frontiers))
    finalize.publish = publish
    calls = driver.ShardedSearchCalls(None, SimpleNamespace(world_size=2, mesh=mesh), finalize)
    result = driver.run_sharded_search(
        current, calls, SimpleNamespace(rank_count=2), state, final_template, jnp.zeros(1),
        moves, goal, jnp.zeros((4, 16), jnp.uint32), max_depth=3,
        beam=jnp.zeros((2, 128), jnp.uint32), force=jnp.zeros(1, jnp.uint32),
        neutral=jnp.zeros((8, 128), jnp.uint32), parents_per_slot=128, slot_count=1,
        solution_collection=collection)

    assert result.status == ('solved_overflow' if raw_overflow else 'error')
    assert result.published.depth == result.depths_completed == 1
    assert len(finalized) == (1 if raw_overflow else 2)
    assert result.solved.attempted_by_rank == (3, 130 if raw_overflow else 1)
    assert result.solved.overflow_by_rank == (False, raw_overflow)
    assert [item.path.moves for item in collection.solutions] == [(0,), (1,)]
    assert [hit.rank for hit in result.solved.hits] == [0, 0]
