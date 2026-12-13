"""High move IDs must survive admission, transport, touch and replay."""
import json
from types import SimpleNamespace

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights


def high_move_puzzle(moves):
    arch = Stream1Architecture(STATE_LEN=3, STATE_STORAGE_LEN=128, NUM_CLASSES=3,
        HIDDEN1=2, HIDDEN2=2, RESIDUAL_COUNT=0, MOVE_COUNT=moves)
    parents = np.zeros((4, 128, 128), np.uint8)
    parents[0, 0, :3] = [0, 1, 2]
    counts = np.array([1, 0, 0, 0], np.uint32)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (moves, 128)).copy()
    goal = parents[0, 0].copy()
    table = np.zeros((4, 128 * 3), np.uint32)
    return arch, parents, counts, generators, goal, table


@pytest.mark.parametrize('moves', [33, 128, 129, 255])
def test_search_geometry_accepts_reference_move_range(moves):
    from tpu_beam_search.beam_search_api import _resolve_search_geometry, validate_search_inputs

    arch, parents, counts, generators, goal, table = high_move_puzzle(moves)
    batch, bank = _resolve_search_geometry(128, moves, 80, 1, None, None, 128)
    assert 1 <= batch and batch * moves <= 256
    receive = validate_search_inputs(parents, counts, generators, goal, table, arch,
        parent_batch=batch, bank_capacity=bank, beam_width=80, max_depth=2)
    assert receive == 3 * min(128, batch * moves)
    assert bank >= 4 * min(128, batch * moves)


def test_search_rejects_more_than_cuda_move_limit():
    from tpu_beam_search.beam_search_api import _resolve_search_geometry
    with pytest.raises(ValueError):
        _resolve_search_geometry(128, 256, 80, 1, None, None, 128)


@pytest.mark.parametrize('moves', [129, 255])
def test_model_scores_keep_high_move_ids_and_mask_tile_padding(moves):
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches

    arch, parents, _, _, _, _ = high_move_puzzle(moves)
    dtype = ml_dtypes.bfloat16
    dense = lambda r, c, bias: DenseWeights(jnp.zeros((r, c), jnp.bfloat16),
                                           jnp.asarray(bias, jnp.bfloat16))
    weights = Stream1Weights(dense(9, 2, [0, 0]), dense(2, 2, [0, 0]), (),
        dense(2, moves, np.arange(moves, dtype=np.float32) / 4))
    score = np.asarray(prepare_model_score_batches(jnp.asarray(parents[0, :2]), weights, arch,
        parent_batch=1, backend='reference', score_scale=4, score_max_q=300))
    assert score.shape == (2, 1, 256)
    for row in score[:, 0]:
        np.testing.assert_array_equal(row[:moves], np.arange(moves, dtype=np.uint32))
        assert not row[moves:].any()


def test_graph_and_per_move_export_accept_255_moves(tmp_path):
    from test_native_artifacts import write_model
    from tpu_beam_search.native_artifacts import load_native_export, load_puzzle_graph

    graph = tmp_path / 'graph.json'
    graph.write_text(json.dumps({'central_state': [0, 1, 2],
        'generators': {f'm{i}': [0, 1, 2] for i in range(255)}}), encoding='utf-8')
    puzzle = load_puzzle_graph(graph, classes=3)
    assert puzzle.generators.shape == (255, 128) and puzzle.names[-1] == 'm254'
    folder = tmp_path / 'weights'
    manifest = write_model(folder)
    manifest['output_dim'] = 255
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    np.zeros((2, 255), dtype='<f2').tofile(folder / 'output_weight_hxk.fp16')
    np.zeros(255, dtype='<f2').tofile(folder / 'output_bias.fp16')
    architecture, weights, _ = load_native_export(folder)
    assert architecture.MOVE_COUNT == 255 and weights.output.weight.shape == (2, 255)


def test_high_move_ids_are_validated_and_preserved_in_solved_records():
    from tpu_beam_search.beam_final_validation import pallas_validate_final_requests
    from tpu_beam_search.beam_solved_records import pallas_solved_records

    requests = np.zeros((4, 128), np.uint32)
    requests[3, :4] = np.array([0, 128, 254, 255], np.uint32) << 16
    reasons = np.asarray(pallas_validate_final_requests(jnp.asarray(requests),
        jnp.array([4], jnp.uint32), jnp.array([1, 0], jnp.uint32),
        jnp.array([1], jnp.uint32), move_count=255, interpret=True))
    np.testing.assert_array_equal(reasons[0, :4], [0, 0, 0, 4])
    records = np.asarray(pallas_solved_records(jnp.zeros((4, 256), jnp.uint32),
        jnp.zeros((1, 256), jnp.uint32), jnp.array([0, 0], jnp.uint32),
        jnp.array([1], jnp.uint32), move_count=255, local_rank=2, interpret=True))
    np.testing.assert_array_equal(records[7, [31, 32, 127, 128, 254]] & 255,
                                  [31, 32, 127, 128, 254])


@pytest.mark.parametrize(('count', 'fail_first', 'expected'), [
    (255, False, [128, 127]), (0, False, [0, 0]), (255, True, [128, 0])])
def test_candidate_round_splits_transport_without_losing_ids(monkeypatch, count, fail_first, expected):
    import tpu_beam_search.beam_candidate_round as module
    from test_beam_candidate_round import fixture
    from tpu_beam_search.beam_stream2_batch import Stream2Batch

    state, original = fixture()
    _, _, _, generators, _, _ = high_move_puzzle(255)
    words = jnp.zeros((8, 256), jnp.uint32).at[7, :255].set(jnp.arange(255, dtype=jnp.uint32))
    payload = jnp.arange(256, dtype=jnp.uint32)[None]
    zeros = jnp.zeros((1, 256), jnp.uint32)
    batch = Stream2Batch(words, payload, jnp.array([count], jnp.uint32),
        jnp.zeros((2, 128), jnp.uint32), zeros, jnp.zeros((4, 256), jnp.uint32), zeros)
    monkeypatch.setattr(module, 'pallas_stream2_batch', lambda *args, **kwargs: batch)
    solved_calls = []
    def make_solved(*args, **kwargs):
        def call(arena, control, got, depth, error):
            solved_calls.append(got.words.shape[1])
            return arena, control, jnp.zeros((1, 128), jnp.uint32), jnp.zeros((1, 128), jnp.uint32)
        return call
    monkeypatch.setattr(module, 'make_solved_batch_service', make_solved)
    observations = []
    def make_stream(*args, **kwargs):
        def call(stream, rows, ids, admitted, beam, force, neutral):
            observations.append((int(admitted[0]), np.asarray(rows[7]).copy(), np.asarray(ids[0]).copy()))
            error = jnp.zeros((1, 128), jnp.uint32)
            if fail_first:
                error = error.at[0, 0].set(1)
            return stream, error, jnp.zeros((1, 2, 128), jnp.uint32)
        return call
    monkeypatch.setattr(module, 'make_stream_round_call', make_stream)
    call = module.make_candidate_round_call(SimpleNamespace(size=1), bins=8, period=1,
        clean_ready_threshold=120, dirty_trigger=1, stop_on_found=False,
        stream3_batch_candidates=128, interpret=True)
    args = list(original)
    args[0] = args[0][:1]
    args[1] = jnp.asarray(generators)
    args[4] = jnp.array([int(count > 0)], jnp.uint32)
    args[5] = jnp.ones((1, 256), jnp.uint32)
    result, _ = call(state, *args)
    assert solved_calls == [256]
    assert [x[0] for x in observations] == expected
    np.testing.assert_array_equal(observations[0][1][:128], np.arange(128))
    np.testing.assert_array_equal(observations[1][1][:127], np.arange(128, 255))
    np.testing.assert_array_equal(observations[1][2][:127], np.arange(128, 255))
    assert int(result.error[0, 0]) == int(fail_first)


def test_real_stream2_255_moves_hashes_second_tile_and_finds_last_move():
    from tpu_beam_search.beam_stream2_batch import pallas_stream2_batch
    from tpu_beam_search.native_artifacts import make_zobrist_words

    rng = np.random.default_rng(10482)
    parent = np.zeros((1, 128), np.uint8)
    parent[0, :16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (255, 128)).copy()
    generators[:, :16] = np.array([rng.permutation(16) for _ in range(255)])
    children = parent[0, generators]
    assert len({row.tobytes() for row in children}) == 255
    goal = children[254].copy()
    table = make_zobrist_words(16, 16, seed=10483)
    scores = np.zeros((1, 256), np.uint32)
    scores[0, :255] = np.arange(255, dtype=np.uint32)
    result = pallas_stream2_batch(
        *map(jnp.asarray, (parent, generators, goal, table)),
        jnp.array([1], jnp.uint32), jnp.asarray(scores),
        jnp.array([0xffffffff, 2], jnp.uint32),
        jnp.array([0xffffff00], jnp.uint32), interpret=True)
    assert int(result.error[0, 0]) == 0 and int(result.count[0]) == 255
    expected_hashes = np.stack([
        np.bitwise_xor.reduce(table[:, np.arange(128) * 16 + row], axis=1)
        for row in children], axis=1)
    np.testing.assert_array_equal(result.words[:4, :255], expected_hashes)
    np.testing.assert_array_equal(result.words[4, :255], np.uint32(0xffffffff))
    np.testing.assert_array_equal(result.words[5, :255], np.uint32(2))
    np.testing.assert_array_equal(result.words[6, :255], scores[0, :255])
    np.testing.assert_array_equal(result.words[7, :255], np.arange(255, dtype=np.uint32))
    np.testing.assert_array_equal(result.payload[0, :255],
                                  np.uint32(0xffffff00) + np.arange(255, dtype=np.uint32))
    assert np.flatnonzero(np.asarray(result.found[0])).tolist() == [254]
    assert int(result.words[6, 255]) == 0xffffffff
    assert int(result.found[0, 255]) == 0


def test_real_fixed_score_depth_publishes_winner_from_second_transport_tile():
    import jax
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_beam_search.beam_search_api import _empty_depth_inputs
    from tpu_beam_search.native_artifacts import make_zobrist_words

    rng = np.random.default_rng(10484)
    parents = np.zeros((4, 1, 128), np.uint8)
    parents[0, 0, :16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (129, 128)).copy()
    generators[:, :16] = np.array([rng.permutation(16) for _ in range(129)])
    children = parents[0, 0, generators]
    assert len({row.tobytes() for row in children}) == 129
    goal = parents[0, 0].copy()
    goal[:16] = goal[:16][::-1]
    assert not any(np.array_equal(row, goal) for row in children)
    zobrist = make_zobrist_words(16, 16, seed=10485)
    inputs = _empty_depth_inputs(parents, [1, 0, 0, 0], generators, goal, zobrist,
        bank_capacity=512, beam_width=64, depth=1, bins=256)
    local = list(jax.tree.map(lambda value: jnp.asarray(value[0]), inputs))
    scores = np.zeros((1, 1, 256), np.uint32)
    scores[0, 0, :129] = np.arange(129, 0, -1, dtype=np.uint32)
    local.insert(5, jnp.asarray(scores))
    call = make_fixed_score_depth_call(SimpleNamespace(size=1), state_len=16,
        move_count=129, parent_batch=1, bins=256, period=1,
        clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=128,
        recv_slot_capacity=128, interpret=True, stop_on_found=False)
    attempt = jax.jit(call)(*local)
    assert not np.asarray(attempt.candidates.error).any()
    assert not np.asarray(attempt.final.error).any()
    assert not np.asarray(attempt.response_error).any()
    assert not np.asarray(attempt.history_error).any()
    current = PublishedBeamDepth(0, (local[1],), (1,), RankHistoryStore(world_size=1))
    result = commit_final_epoch_states(current, states_by_rank=(attempt.final,),
        target_counts=attempt.target_counts, move_count=129, interpret=True)
    assert result.depth == 1 and result.counts == (64,)
    entries = [result.history.read_entry(0, 0, i) for i in range(64)]
    assert {entry.route_packed for entry in entries} == set(range(65, 129))
    for row, entry in zip(np.asarray(result.frontiers[0])[:64], entries, strict=True):
        assert entry.parent_idx == 0
        np.testing.assert_array_equal(row, children[entry.route_packed])


def test_high_move_k1_suffix_replays_without_five_bit_truncation():
    from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
    from tpu_beam_search.native_artifacts import make_zobrist_words

    _, _, _, generators, goal, _ = high_move_puzzle(255)
    generators[254, :3] = [1, 0, 2]
    table = make_zobrist_words(3, 3, seed=782)
    neighborhood = prepare_k1_neighborhood(goal, generators, table, state_len=3,
        radius=1, max_entries=16, bucket_count=8)
    source = goal[generators[254]]
    key = tuple(map(int, np.bitwise_xor.reduce(table[:, np.arange(128) * 3 + source], axis=1)))
    assert neighborhood.suffix_by_hash[key] == (254,)
    np.testing.assert_array_equal(source[generators[254]], goal)


def test_high_move_k2_suffix_encoding_projection_and_replay():
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_beam_search.beam_suffix_projection_tiled import pallas_tiled_suffix_projection
    from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table
    from tpu_beam_search.beam_touch_reconstruction import replay_touch_record
    from tpu_beam_search.native_artifacts import make_zobrist_words

    arch, parents, counts, generators, _, _ = high_move_puzzle(34)
    generators[32, :3] = [1, 0, 2]
    generators[33, :3] = [0, 2, 1]
    suffixes = prepare_k2_suffix_table(move_count=34, radius=2, max_count=2000)
    index = 1 + 34 + 32 * 34 + 33
    assert int(suffixes.words[0, index]) == 32 | (33 << 8)
    assert int(suffixes.words[2, index]) == 2
    # Probe the actual Pallas projection with the same packed suffix.
    compact = np.zeros((3, 128), np.uint32)
    compact[:, 1] = suffixes.words[:, index]
    projection = np.asarray(pallas_tiled_suffix_projection(jnp.asarray(generators),
        jnp.asarray(compact), count=2, interpret=True))
    start = parents[0, 0]
    np.testing.assert_array_equal(start[projection[:, 1]], start[generators[32]][generators[33]])

    goal = start[generators[33]][generators[32]]
    table = make_zobrist_words(3, 3, seed=781)
    record = np.zeros(10, np.uint32)
    record[:4] = np.bitwise_xor.reduce(table[:, np.arange(128) * 3 + goal], axis=1)
    record[7], record[8], record[9] = 33, 1, 1 + 32
    path = replay_touch_record(record, depth=1, history=RankHistoryStore(world_size=4),
        initial_parents=parents, initial_counts=counts, generators=generators,
        central=goal, zobrist=table, neighborhood=None, suffixes=suffixes)
    assert path.moves == (33, 32)
