"""Multi-shard frontier storage must preserve one global beam selection."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from test_beam_search_api import fixture
from test_native_artifacts import write_model


def test_two_shards_allocate_independent_banks_and_one_global_frontier():
    from tpu_beam_search.beam_search_api import _empty_depth_inputs, validate_search_inputs

    arch, parents, counts, generators, central, zobrist = fixture()
    parents = np.pad(parents, ((0, 0), (0, 496), (0, 0)))
    options = dict(parent_batch=16, bank_capacity=128, beam_width=2048, max_depth=1)
    with pytest.raises(ValueError, match='capacities'):
        validate_search_inputs(parents, counts, generators, central, zobrist, arch,
                               resident_shards=1, **options)
    validate_search_inputs(parents, counts, generators, central, zobrist, arch,
                           resident_shards=2, **options)
    state, *_, destination = _empty_depth_inputs(parents, counts, generators, central, zobrist,
        bank_capacity=128, beam_width=2048, depth=1, bins=8, resident_shards=2)
    assert state.streams.a.shape == state.streams.b.shape == (4, 2, 8, 128)
    assert state.streams.controls.shape == (4, 2, 8, 128)
    assert state.streams.hist_a.shape == state.streams.hist_b.shape == (4, 4, 128)
    assert np.all(state.streams.a[:, :, 6, :] == 0xffffffff)
    assert not state.streams.controls.any()
    assert destination.frontier.shape == (4, 512, 128)
    assert destination.history.shape == (4, 4, 5, 128)


@pytest.mark.parametrize('invalid', [0, -1, 65, True, 1.5])
def test_invalid_resident_shard_count_is_rejected(invalid):
    from tpu_beam_search.beam_search_api import validate_search_inputs

    arch, parents, counts, generators, central, zobrist = fixture()
    with pytest.raises(ValueError, match='shard'):
        validate_search_inputs(parents, counts, generators, central, zobrist, arch,
            parent_batch=16, bank_capacity=128, beam_width=4, max_depth=1,
            resident_shards=invalid)


def test_cli_records_and_enforces_resident_shard_capacity(tmp_path):
    from tpu_beam_search.cli import main

    folder = tmp_path/'weights'
    write_model(folder)
    graph = tmp_path/'puzzle.json'
    graph.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    args = ['--weights', str(folder), '--puzzle-info', str(graph), '--scramble', 'turn',
            '--max-depth', '0', '--beam', '1025', '--bank-capacity', '128',
            '--output', str(tmp_path/'out.json')]
    with pytest.raises(ValueError, match='geometry'):
        main(args)
    result = main([*args, '--resident-shards', '2'])
    assert result['resident_shards_per_rank'] == 2
    assert result['beam_width'] == 1025 and result['status'] == 'depth_limit'


def test_cli_automatically_sizes_banks_for_requested_beam(tmp_path):
    from tpu_beam_search.cli import main

    folder = tmp_path/'weights'
    write_model(folder)
    graph = tmp_path/'puzzle.json'
    graph.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {'turn': [2, 0, 1], 'inverse': [1, 2, 0]}}), encoding='utf-8')
    args = ['--weights', str(folder), '--puzzle-info', str(graph), '--scramble', 'turn',
            '--max-depth', '0', '--beam', '8192', '--output', str(tmp_path/'out.json')]
    result = main(args)
    assert result['status'] == 'depth_limit' and result['beam_width'] == 8192
    assert result['parent_capacity_per_rank'] % result['parent_batch'] == 0
    assert 8 * result['bank_capacity'] * result['resident_shards_per_rank'] >= 8192
    assert result['bank_capacity'] >= 4 * result['parent_batch'] * 2

    with pytest.raises(ValueError):
        main([*args, '--bank-capacity', '128'])


def test_four_rank_two_shard_depth_traces_with_independent_banks():
    import jax
    from test_beam_fixed_score_depth import fixed_score_inputs
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call
    from tpu_beam_search.beam_search_api import _empty_depth_inputs

    original = fixed_score_inputs()
    parents, generators, central, zobrist = map(np.asarray, original[1:5])
    all_parents = np.zeros((4, len(parents), 128), np.uint8)
    all_parents[0] = parents
    arrays = _empty_depth_inputs(all_parents, np.array([2, 0, 0, 0], np.uint32),
        generators, central, zobrist, bank_capacity=128, beam_width=3, depth=1,
        bins=8, resident_shards=2)
    state, local_parents, gen, goal, z, count, depth, beam, force, neutral, destination = (
        jax.tree.map(lambda value: jax.ShapeDtypeStruct(value[0].shape, value.dtype), arrays))
    run = make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120, move_count=2,
        parent_batch=1, bins=8, period=1, clean_ready_threshold=128, dirty_trigger=129,
        stream3_batch_candidates=2, recv_slot_capacity=6, interpret=False)
    trace = jax.make_jaxpr(run, axis_env=[('core', 4)])(
        state, local_parents, gen, goal, z,
        jax.ShapeDtypeStruct(original[5].shape, original[5].dtype),
        count, depth, beam, force, neutral, destination)
    assert sum(value.shape == (2, 8, 128) for value in trace.out_avals) >= 3


@pytest.mark.skipif(not os.environ.get('TPUBEAM_RUN_SLOW_INTERPRETER'),
                    reason='opt in to the resource-intensive full-depth CPU interpreter')
def test_two_shards_complete_one_interpreted_depth_with_a_global_top_k():
    import jax
    import jax.numpy as jnp
    from test_beam_fixed_score_depth import fixed_score_inputs
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_beam_search.beam_search_api import _empty_depth_inputs

    original = fixed_score_inputs()
    parents, generators, central, zobrist = map(np.asarray, original[1:5])
    all_parents = np.zeros((4, len(parents), 128), np.uint8)
    all_parents[0] = parents
    counts = np.array([2, 0, 0, 0], np.uint32)
    arrays = _empty_depth_inputs(all_parents, counts, generators, central, zobrist,
        bank_capacity=128, beam_width=3, depth=1, bins=8, resident_shards=2)
    state, local_parents, gen, goal, z, count, depth, beam, force, neutral, destination = (
        jax.tree.map(lambda x: jnp.asarray(x[0]), arrays))
    run = make_fixed_score_depth_call(SimpleNamespace(size=1), state_len=120, move_count=2,
        parent_batch=1, bins=8, period=1, clean_ready_threshold=128, dirty_trigger=129,
        stream3_batch_candidates=2, recv_slot_capacity=4, interpret=True)
    attempt = jax.jit(run)(state, local_parents, gen, goal, z, original[5], count,
                           depth, beam, force, neutral, destination)
    assert not np.asarray(attempt.candidates.error).any()
    assert not np.asarray(attempt.final.error).any()
    assert not np.asarray(attempt.response_error).any()
    assert not np.asarray(attempt.history_error).any()
    assert np.all(np.asarray(attempt.candidates.streams.controls)[:, :2, 0].sum(axis=1) > 0)
    current = PublishedBeamDepth(0, (local_parents,), (2,), RankHistoryStore(world_size=1))
    result = commit_final_epoch_states(current, states_by_rank=(attempt.final,),
        target_counts=attempt.target_counts, move_count=2, interpret=True)
    assert result.depth == 1 and result.counts == (3,)
    entries = [result.history.read_entry(0, 0, i) for i in range(3)]
    assert {(e.parent_idx, e.route_packed) for e in entries} == {(0, 0), (1, 0), (1, 1)}
    for row, entry in zip(np.asarray(result.frontiers[0])[:3], entries, strict=True):
        np.testing.assert_array_equal(row, parents[entry.parent_idx][generators[entry.route_packed]])
