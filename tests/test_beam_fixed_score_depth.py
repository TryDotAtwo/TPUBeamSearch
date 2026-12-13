"""The serialized depth must connect real batches to private final results."""

from types import SimpleNamespace
from functools import lru_cache
from importlib.util import find_spec

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_beam_candidate_round import fixture
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states
from tpu_beam_search.beam_history import RankHistoryStore


def fixed_score_inputs():
    state, args = fixture()
    neutral = args[-1]
    zero = jnp.zeros((1, 128), jnp.uint32)
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(3)
    generators = np.tile(np.arange(128, dtype=np.int32), (2, 1))
    generators[0, :5] = [0, 1, 2, 4, 3]
    generators[1, :5] = [1, 2, 0, 3, 4]
    central = np.zeros(128, np.uint8)
    central[:120] = np.arange(120) % 5
    parents = np.stack((central, central[generators[1]][generators[0]]))
    zobrist = np.random.default_rng(4388).integers(0, 1 << 32, (4, 128 * 5), np.uint32)
    zobrist[:, 120 * 5:] = 0
    scores = np.zeros((2, 1, 128), np.uint32)
    scores[0, 0, :2] = [7, 1]
    scores[1, 0, :2] = [0, 6]
    destination = FinalMaterializationState(
        jnp.zeros((128, 128), jnp.uint8), jnp.zeros((1, 5, 128), jnp.uint32),
        zero, jnp.zeros((2, 128), jnp.uint32), zero, jnp.zeros((2, 128), jnp.uint32), zero,
    )
    return (state, jnp.asarray(parents), jnp.asarray(generators), jnp.asarray(central),
            jnp.asarray(zobrist), jnp.asarray(scores), jnp.array([2], jnp.uint32),
            jnp.array([1], jnp.uint32), beam, jnp.array([1], jnp.uint32), neutral, destination)


@lru_cache(maxsize=1)
def depth_call():
    assert find_spec('tpu_beam_search.beam_fixed_score_depth') is not None
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call

    return jax.jit(make_fixed_score_depth_call(
        SimpleNamespace(size=1), state_len=120, move_count=2, parent_batch=1,
        bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
        stream3_batch_candidates=2, recv_slot_capacity=4, interpret=True,
    ))


def test_depth_composes_two_batches_duplicate_winner_and_history():
    inputs = fixed_score_inputs()
    attempt = depth_call()(*inputs)
    assert not np.asarray(attempt.candidates.error).any()
    assert not np.asarray(attempt.final.error).any()
    assert not np.asarray(attempt.response_error).any()
    assert not np.asarray(attempt.history_error).any()
    parents, generators = inputs[1:3]
    current = PublishedBeamDepth(0, (parents,), (2,), RankHistoryStore(world_size=1))
    published = commit_final_epoch_states(current, states_by_rank=(attempt.final,),
                                           target_counts=attempt.target_counts,
                                           move_count=2, interpret=True)
    assert published.depth == 1 and published.counts == (3,)
    entries = [published.history.read_entry(0, 0, i) for i in range(3)]
    assert {(e.parent_idx, e.route_packed) for e in entries} == {(0, 0), (1, 0), (1, 1)}
    for row, entry in zip(np.asarray(published.frontiers[0])[:3], entries, strict=True):
        np.testing.assert_array_equal(row, np.asarray(parents)[entry.parent_idx]
                                      [np.asarray(generators)[entry.route_packed]])


def test_invalid_parent_count_fails_before_admission_and_keeps_old_publication():
    inputs = list(fixed_score_inputs())
    before = inputs[0]
    inputs[6] = jnp.array([3], jnp.uint32)
    attempt = depth_call()(*inputs)
    assert int(attempt.candidates.error[0, 0]) == 1
    assert int(attempt.final.error[0, 0]) == 1
    np.testing.assert_array_equal(attempt.candidates.streams.a, before.streams.a)
    np.testing.assert_array_equal(attempt.candidates.streams.b, before.streams.b)
    current = PublishedBeamDepth(0, (inputs[1],), (2,), RankHistoryStore(world_size=1))
    published = commit_final_epoch_states(current, states_by_rank=(attempt.final,),
                                           target_counts=attempt.target_counts,
                                           move_count=2, interpret=True)
    assert published is current and published.depth == 0


@pytest.mark.parametrize(('counts_values', 'live_epochs'), [
    ([0, 0, 0, 0], 0),
    ([0, 1, 2, 5], 5),
    ([8, 0, 3, 1], 8),
    ([0, 1, 2, 9], 8),  # invalid count retains the old fatal schedule
    ([0, 1, 2, 0xffffffff], 8),  # malformed count must not overflow rounding
])
def test_experimental_live_schedule_keeps_empty_ranks_in_each_real_epoch(
        monkeypatch, counts_values, live_epochs):
    """All ranks admit up to the global live end, not their local or padded end."""
    import tpu_beam_search.beam_fixed_score_depth as module

    def agreement(mesh, **options):
        return lambda packet: jax.lax.pmax(packet, 'test_rank')

    def candidate(mesh, **options):
        def run(state, parents, generators, central, zobrist, count, scores,
                base, payload, depth, beam, force, neutral, **tables):
            index = base[0].astype(jnp.int32)
            # Record both the collective epoch and the local admitted count.
            solved = state.solved.at[0, index].set(count[0] + 1)
            streams = state.streams._replace(epoch=state.streams.epoch.at[0, 0].add(1))
            return state._replace(streams=streams, solved=solved), jnp.zeros((1,), jnp.uint32)
        return run

    def drain_factory(mesh, **options):
        return lambda pairs, epoch, slots: (pairs, epoch, jnp.zeros((1, 128), jnp.uint32), None)

    def final_factory(mesh, **options):
        return lambda a, b, controls, threshold, beam, error, parents, generators, destination: (
            destination, jnp.zeros((4,), jnp.uint32), *(jnp.zeros((1, 128), jnp.uint32),) * 4,
            jnp.zeros((1,), jnp.uint32))

    monkeypatch.setattr(module, 'make_s5_request_call', agreement)
    monkeypatch.setattr(module, 'make_candidate_round_call', candidate)
    monkeypatch.setattr(module, 'make_s4_service_call', drain_factory)
    monkeypatch.setattr(module, 'make_final_depth_call', final_factory)
    monkeypatch.setattr(module, '_resident_pairs', lambda streams, **kw: streams)
    monkeypatch.setattr(module, '_bank_arrays', lambda pairs, **kw: (pairs.a, pairs.b, pairs.controls))
    monkeypatch.setattr(module, '_pack_histograms', lambda pairs, **kw:
                        (pairs.hist_a, pairs.hist_b, pairs.hist_active))
    monkeypatch.setattr(module, 'capture_service_threshold', lambda slots, **kw: slots[0])

    inputs = list(fixed_score_inputs())
    inputs[1] = jnp.tile(inputs[1], (4, 1))
    inputs[5] = jnp.tile(inputs[5], (4, 1, 1))
    counts = jnp.asarray(counts_values, jnp.uint32)[:, None]

    def evaluate(live_schedule):
        call = module.make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120,
            move_count=2, parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
            dirty_trigger=1, stream3_batch_candidates=2, recv_slot_capacity=4,
            interpret=True, experimental_live_schedule=live_schedule)
        def rank(count):
            args = list(inputs)
            args[6] = count
            attempt = call(*args)
            return attempt.candidates.streams.epoch[0, 0], attempt.candidates.solved[0, :8]
        return jax.jit(jax.vmap(rank, axis_name='test_rank'))(counts)

    bounded_epochs, bounded = map(np.asarray, evaluate(True))
    padded_epochs, padded = map(np.asarray, evaluate(False))
    np.testing.assert_array_equal(bounded_epochs, [live_epochs] * 4)
    np.testing.assert_array_equal(padded_epochs, [8] * 4)
    np.testing.assert_array_equal(bounded[:, :live_epochs], padded[:, :live_epochs])
    np.testing.assert_array_equal(bounded[:, live_epochs:], 0)
    for rank, count in enumerate(counts_values):
        if count == 0:
            np.testing.assert_array_equal(bounded[rank, :live_epochs], 1)


def test_experimental_live_schedule_retains_published_frontier_for_partial_input():
    """Real interpreted stages keep the final frontier and history on a short depth."""
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call

    args = list(fixed_score_inputs())
    args[1] = jnp.tile(args[1], (2, 1))
    args[5] = jnp.tile(args[5], (2, 1, 1))
    args[6] = jnp.array([1], jnp.uint32)
    results = []
    for live_schedule in (False, True):
        call = make_fixed_score_depth_call(SimpleNamespace(size=1), state_len=120,
            move_count=2, parent_batch=1, bins=8, period=1,
            clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=2,
            recv_slot_capacity=4, interpret=True, experimental_live_schedule=live_schedule)
        results.append(jax.device_get(jax.jit(call)(*args)))
    baseline, bounded = results
    assert not np.asarray(bounded.candidates.error).any()
    assert not np.asarray(bounded.final.error).any()
    for expected, actual in zip(baseline.final, bounded.final, strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(bounded.target_counts, baseline.target_counts)
    np.testing.assert_array_equal(bounded.candidates.solved, baseline.candidates.solved)
    np.testing.assert_array_equal(bounded.candidates.solved_control, baseline.candidates.solved_control)


def test_first_solution_stops_before_later_batches_and_skips_materialization():
    """A hit ends admission; the private next frontier need not be published."""
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call

    values = list(fixed_score_inputs())
    central, generators = values[3], values[2]
    # Move 0 is self-inverse. Both parents have an immediate hit, so the
    # collector would see two hits if it admitted the second batch.
    parent = central[generators[0]]
    values[1] = jnp.stack((parent, parent))
    values[5] = jnp.zeros((2, 1, 128), jnp.uint32)
    original_destination = values[-1]
    run = make_fixed_score_depth_call(SimpleNamespace(size=1), state_len=120,
        move_count=2, parent_batch=1, bins=8, period=1,
        clean_ready_threshold=120, dirty_trigger=1,
        stream3_batch_candidates=2, recv_slot_capacity=4, interpret=True,
        stop_on_found=True)
    attempt = jax.jit(run)(*values)
    assert int(attempt.candidates.stop[0, 0]) == 1
    assert int(attempt.candidates.error[0, 0]) == 0
    assert int(attempt.candidates.solved_control[0, 0]) == 1
    assert int(attempt.candidates.solved_control[1, 0]) == 0
    np.testing.assert_array_equal(attempt.target_counts, 0)
    for actual, original in zip(attempt.final, original_destination, strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize('live_schedule', [False, True])
def test_experimental_depth_boundary_keeps_later_solutions(live_schedule):
    """A found record does not suppress later live S2 batches on the same depth."""
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call

    values = list(fixed_score_inputs())
    central, generators = values[3], values[2]
    parent = central[generators[0]]
    values[1] = jnp.stack((parent, parent))
    values[5] = jnp.zeros((2, 1, 128), jnp.uint32)
    destination = values[-1]
    run = make_fixed_score_depth_call(SimpleNamespace(size=1), state_len=120,
        move_count=2, parent_batch=1, bins=8, period=1,
        clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=2,
        recv_slot_capacity=4, interpret=True, stop_on_found=True,
        experimental_live_schedule=live_schedule, experimental_depth_stop=True)
    attempt = jax.jit(run)(*values)
    assert int(attempt.candidates.stop[0, 0]) == 1
    assert int(attempt.candidates.error[0, 0]) == 0
    assert int(attempt.candidates.solved_control[0, 0]) == 2
    assert int(attempt.candidates.solved_control[1, 0]) == 0
    np.testing.assert_array_equal(attempt.target_counts, 0)
    for actual, original in zip(attempt.final, destination, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_depth_boundary_can_choose_a_shorter_k1_solution_from_a_later_batch():
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call
    from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
    from tpu_beam_search.beam_search_api import _select_replayed_solution

    values = list(fixed_score_inputs())
    generators, central, zobrist = map(np.asarray, (values[2], values[3], values[4]))
    # Move 1 cycles the first three positions. The first parent needs two moves;
    # the second reaches the goal in one and belongs to a later S2 batch.
    parents = np.stack((central[generators[1]], central[generators[1]][generators[1]]))
    values[1] = jnp.asarray(parents)
    values[5] = jnp.zeros((2, 1, 128), jnp.uint32)
    neighborhood = prepare_k1_neighborhood(central, generators, zobrist,
        state_len=120, radius=1, max_entries=16, bucket_count=8)
    initial = np.zeros((4, 2, 128), np.uint8)
    initial[0] = parents

    def run(defer):
        call = make_fixed_score_depth_call(SimpleNamespace(size=1), state_len=120,
            move_count=2, parent_batch=1, bins=8, period=1,
            clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=2,
            recv_slot_capacity=4, interpret=True, stop_on_found=True,
            experimental_depth_stop=defer)
        attempt = jax.device_get(jax.jit(lambda *args: call(*args,
            k1_table=jnp.asarray(neighborhood.table.words), bucket_count=8))(*values))
        assert not np.asarray(attempt.candidates.error).any()
        records = np.zeros((4, 10, 128), np.uint32)
        controls = np.zeros((4, 4, 128), np.uint32)
        records[0] = attempt.candidates.solved
        controls[0] = attempt.candidates.solved_control
        solution = _select_replayed_solution(records, controls, depth=1,
            history=RankHistoryStore(world_size=4), initial_parents=initial,
            initial_counts=(2, 0, 0, 0), generators=generators, central=central,
            zobrist=zobrist, neighborhood=neighborhood, suffixes=None)
        return solution, int(controls[0, 0, 0])

    early, early_count = run(False)
    boundary, boundary_count = run(True)
    assert len(early.moves) == 2 and early.origin_parent == 0
    assert len(boundary.moves) == 1 and boundary.origin_parent == 1
    assert early_count == 1 and boundary_count == 2


def test_depth_boundary_keeps_collective_schedule_with_empty_ranks_and_grouped_scores(monkeypatch):
    """The common hit must not remove any later live collective epochs."""
    import tpu_beam_search.beam_fixed_score_depth as module

    monkeypatch.setattr(module, 'make_s5_request_call',
                        lambda mesh, **kw: lambda packet: jax.lax.pmax(packet, 'test_rank'))

    def candidate_factory(mesh, **options):
        def candidate(state, parents, generators, central, zobrist, count, scores,
                      base, payload, depth, beam, force, neutral, **tables):
            index = base[0].astype(jnp.int32)
            observed = state.solved.at[0, index].set(count[0] + 1)
            local_hit = ((jax.lax.axis_index('test_rank') == 0) & (index == 0)
                         & (count[0] != 0)).astype(jnp.uint32)
            common_hit = jax.lax.pmax(local_hit, 'test_rank')
            stop = state.stop.at[0, 0].max(common_hit)
            epoch = state.streams.epoch.at[0, 0].add(1)
            return state._replace(solved=observed, stop=stop,
                                  streams=state.streams._replace(epoch=epoch)), jnp.zeros((1,), jnp.uint32)
        return candidate

    def drain_factory(mesh, **options):
        return lambda pairs, epoch, slots: (pairs, epoch.at[0, 1].add(1),
                                            jnp.zeros((1, 128), jnp.uint32), None)

    def final_factory(mesh, **options):
        return lambda a, b, controls, threshold, beam, error, parents, generators, destination: (
            destination, jnp.zeros((4,), jnp.uint32), jnp.zeros((2, 128), jnp.uint32),
            jnp.zeros((2, 128), jnp.uint32), jnp.zeros((1, 128), jnp.uint32),
            jnp.zeros((1, 128), jnp.uint32), jnp.zeros((1,), jnp.uint32))

    monkeypatch.setattr(module, 'make_candidate_round_call', candidate_factory)
    monkeypatch.setattr(module, 'make_s4_service_call', drain_factory)
    monkeypatch.setattr(module, 'make_final_depth_call', final_factory)
    monkeypatch.setattr(module, '_resident_pairs', lambda streams, **kw: streams)
    monkeypatch.setattr(module, '_bank_arrays', lambda pairs, **kw: (pairs.a, pairs.b, pairs.controls))
    monkeypatch.setattr(module, '_pack_histograms', lambda pairs, **kw:
                        (pairs.hist_a, pairs.hist_b, pairs.hist_active))
    monkeypatch.setattr(module, 'capture_service_threshold', lambda slots, **kw: slots[0])
    values = list(fixed_score_inputs())
    values[1] = jnp.tile(values[1], (2, 1))
    counts = jnp.array([[3], [1], [0], [2]], jnp.uint32)

    def score(chunk, generators, unused):
        return jnp.zeros((2, 1, 128), jnp.uint32)

    def evaluate(defer):
        call = module.make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120,
            move_count=2, parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
            dirty_trigger=1, stream3_batch_candidates=2, recv_slot_capacity=4,
            interpret=True, score_batch_fn=score, inference_batch=2, stop_on_found=True,
            experimental_live_schedule=True, experimental_depth_stop=defer)

        def rank(count):
            args = list(values)
            args[6] = count
            attempt = call(*args)
            return (attempt.candidates.streams.epoch[0, :2],
                    attempt.candidates.solved[0, :4], attempt.candidates.stop[0, 0])
        return jax.device_get(jax.jit(jax.vmap(rank, axis_name='test_rank'))(counts))

    epoch, admitted, stop = evaluate(True)
    np.testing.assert_array_equal(epoch, [[3, 2]] * 4)
    np.testing.assert_array_equal(admitted, [[2, 2, 2, 0], [2, 1, 1, 0],
                                             [1, 1, 1, 0], [2, 2, 1, 0]])
    np.testing.assert_array_equal(stop, [1] * 4)
    old_epoch, old_admitted, _ = evaluate(False)
    np.testing.assert_array_equal(old_epoch[:, 0], [1] * 4)
    np.testing.assert_array_equal(old_admitted[:, 1:], 0)


@pytest.mark.parametrize('live_schedule', [False, True])
@pytest.mark.parametrize('depth_stop', [False, True])
def test_four_v5e_first_solution_stop_abstract_lowering(live_schedule, depth_stop):
    """The common early-stop branches must at least lower for the real mesh."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call

    inputs = fixed_score_inputs()
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, inputs[0])
    final_specs = jax.tree.map(lambda _: part, inputs[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    with jax.sharding.use_abstract_mesh(mesh):
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=2, recv_slot_capacity=6, stop_on_found=True,
            experimental_live_schedule=live_schedule, experimental_depth_stop=depth_stop)
        def local(*args):
            args = jax.tree.map(lambda x: x[0], args)
            return jax.tree.map(lambda x: x[None], run(*args))
        mapped = jax.shard_map(local, mesh=mesh,
            in_specs=(state_specs, *(part,) * (len(inputs) - 2), final_specs),
            out_specs=result_specs, check_vma=False)
        structs = jax.tree.map(lambda x: jax.ShapeDtypeStruct((4, *x.shape), x.dtype,
            sharding=NamedSharding(mesh, part)), inputs)
        ir = jax.jit(mapped).trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir and 'stablehlo.case' in ir


@pytest.mark.parametrize('mode', ['k1', 'k1_k2', 'k2_only', 'k1_k2_loop', 'k2_only_loop'])
def test_depth_forwards_k1_and_k2_tables_to_solved_records(mode):
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call
    from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
    from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table
    from tpu_beam_search.beam_touch_reconstruction import replay_touch_record

    inputs = fixed_score_inputs()
    parents, generators, central, zobrist = map(np.asarray, inputs[1:5])
    neighborhood = prepare_k1_neighborhood(central, generators, zobrist, state_len=120,
                                           radius=1, max_entries=0, bucket_count=8)
    suffixes = prepare_k2_suffix_table(move_count=2, radius=1)
    call = make_fixed_score_depth_call(SimpleNamespace(size=1), state_len=120, move_count=2,
        parent_batch=1, bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
        stream3_batch_candidates=2, recv_slot_capacity=4, interpret=True)
    options = {}
    if not mode.startswith('k2_only'):
        options.update(k1_table=jnp.asarray(neighborhood.table.words),
                       bucket_count=neighborhood.table.bucket_count)
    if mode != 'k1':
        options.update(suffix_words=jnp.asarray(suffixes.words), suffix_count=suffixes.count)
    if mode.endswith('_loop'):
        options['k2_scan'] = 'loop_tiled'
    attempt = jax.jit(lambda *values: call(*values, **options))(*inputs)
    assert not np.asarray(attempt.candidates.error).any()
    assert int(attempt.candidates.solved_control[0, 0]) > 0
    record = np.asarray(attempt.candidates.solved[:, 0])
    result = replay_touch_record(record, depth=1, history=RankHistoryStore(world_size=1),
        initial_parents=parents[None], initial_counts=(len(parents),), generators=generators,
        central=central, zobrist=zobrist, neighborhood=neighborhood if not mode.startswith('k2_only') else None,
        suffixes=suffixes if mode != 'k1' else None)
    if mode.startswith('k2_only'):
        assert int(record[9]) != 0
    state = parents[result.origin_parent]
    for move in result.moves:
        state = state[generators[move]]
    np.testing.assert_array_equal(state, central)


@pytest.mark.parametrize('mode', ['k1', 'k1_k2', 'k2_only', 'k1_k2_loop', 'k2_only_loop'])
def test_four_v5e_touch_depth_abstract_lowering(mode):
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call
    from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
    from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table

    inputs = fixed_score_inputs()
    parents, generators, central, zobrist = map(np.asarray, inputs[1:5])
    neighborhood = prepare_k1_neighborhood(central, generators, zobrist, state_len=120,
                                           radius=1, max_entries=16, bucket_count=8)
    suffixes = prepare_k2_suffix_table(move_count=2, radius=1)
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, inputs[0])
    final_specs = jax.tree.map(lambda _: part, inputs[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    extras = () if mode.startswith('k2_only') else (jnp.asarray(neighborhood.table.words),)
    if mode != 'k1':
        extras += (jnp.asarray(suffixes.words),)
    with jax.sharding.use_abstract_mesh(mesh):
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=2, recv_slot_capacity=6)

        def local(*values):
            values = jax.tree.map(lambda x: x[0], values)
            options = {}
            if not mode.startswith('k2_only'):
                options.update(k1_table=values[-len(extras)], bucket_count=8)
            if mode != 'k1':
                options.update(suffix_words=values[-1], suffix_count=suffixes.count)
            if mode.endswith('_loop'):
                options['k2_scan'] = 'loop_tiled'
            return jax.tree.map(lambda x: x[None], run(*values[:-len(extras)], **options))

        mapped = jax.shard_map(local, mesh=mesh,
            in_specs=(state_specs, *(part,) * (len(inputs) - 2), final_specs,
                      *(part,) * len(extras)), out_specs=result_specs, check_vma=False)
        structs = jax.tree.map(lambda x: jax.ShapeDtypeStruct((4, *x.shape), x.dtype,
            sharding=NamedSharding(mesh, part)), (*inputs, *extras))
        ir = jax.jit(mapped).trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir
