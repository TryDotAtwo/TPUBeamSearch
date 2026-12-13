"""150-position state admission and exact 256-byte tiled data paths."""
import json

import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.stream1_architecture import Stream1Architecture


def wide_fixture(classes=6):
    rng = np.random.default_rng(261114)
    parents = np.zeros((4, 4, 256), np.uint8)
    parents[0, 0, :150] = rng.integers(0, classes, 150, dtype=np.uint8)
    parents[0, 1, :150] = parents[0, 0, :150][::-1]
    counts = np.array([2, 0, 0, 0], np.uint32)
    generators = np.broadcast_to(np.arange(256, dtype=np.int32), (2, 256)).copy()
    generators[1, [1, 127, 128, 149]] = [128, 149, 127, 1]
    goal = parents[0, 0, generators[1]].copy()
    table = rng.integers(0, 2**32, (4, 256 * classes), dtype=np.uint32)
    table[:, 150 * classes:] = 0
    architecture = Stream1Architecture(STATE_LEN=150, STATE_STORAGE_LEN=256,
        NUM_CLASSES=classes, HIDDEN1=2, HIDDEN2=2, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    return architecture, parents, counts, generators, goal, table


@pytest.mark.parametrize('classes,count', [(6, 1), (150, 2)])
def test_wide_hash_matches_numpy_across_tile_without_dynamic_gather(monkeypatch, classes, count):
    import tpu_beam_search.beam_stream2 as stream2
    _, parents, _, generators, goal, table = wide_fixture(classes)

    def forbidden(*args, **kwargs):
        raise AssertionError('wide states must not use the generic dynamic gather')

    monkeypatch.setattr(stream2, '_take_clipped', forbidden)
    hashes, goals, valid = map(np.asarray, stream2.pallas_hash_goal(
        *map(jnp.asarray, (parents[0, :2], generators, goal, table,
                           np.array([count], np.uint32))), interpret=True))
    expected = np.zeros((4, 128), np.uint32)
    expected_goal = np.zeros((1, 128), np.uint32)
    for parent in range(count):
        for move in range(2):
            child = parents[0, parent, generators[move]]
            index = parent * 2 + move
            expected[:, index] = np.bitwise_xor.reduce(
                table[:, np.arange(256) * classes + child.astype(np.int64)], axis=1)
            expected_goal[0, index] = np.array_equal(child, goal)
    np.testing.assert_array_equal(hashes, expected)
    np.testing.assert_array_equal(goals, expected_goal)
    np.testing.assert_array_equal(valid, (np.arange(128) < count * 2)[None, :])


def test_wide_api_validates_state_and_allocates_wide_frontier():
    from tpu_beam_search.beam_search_api import validate_search_inputs, _empty_depth_inputs
    arch, parents, counts, generators, goal, table = wide_fixture()
    kwargs = dict(parent_batch=2, bank_capacity=128, beam_width=8, max_depth=1)
    assert validate_search_inputs(parents, counts, generators, goal, table, arch, **kwargs) == 12
    *_, destination = _empty_depth_inputs(parents, counts, generators, goal, table,
        bank_capacity=128, beam_width=8, depth=1, bins=8)
    assert destination.frontier.shape == (4, 128, 256)
    bad = generators.copy()
    bad[0, 150] = 0
    with pytest.raises(ValueError, match='permutation'):
        validate_search_inputs(parents, counts, bad, goal, table, arch, **kwargs)


def test_wide_native_artifacts_and_cli_depth_zero(tmp_path):
    from tpu_beam_search.cli import main
    from tpu_beam_search.native_artifacts import load_native_export, load_puzzle_graph, make_zobrist_words

    folder = tmp_path / 'weights'
    folder.mkdir()
    manifest = dict(state_len=150, num_classes=6, hd1=2, hd2=2, nrd=0,
                    output_dim=2, dtype='fp16', batchnorm='folded into preceding linear weights')
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    for name, shape in {'input_weight_hxk': (900, 2), 'input_bias': (2,),
                        'hidden_weight_hxk': (2, 2), 'hidden_bias': (2,),
                        'output_weight_hxk': (2, 2), 'output_bias': (2,)}.items():
        np.zeros(shape, '<f2').tofile(folder / (name + '.fp16'))
    center = list(np.arange(150) % 6)
    center = list(map(int, center))
    turn = list(range(150))
    turn[127], turn[128] = turn[128], turn[127]
    path = tmp_path / 'puzzle.json'
    path.write_text(json.dumps({'central_state': center,
        'generators': {'identity': list(range(150)), 'turn': turn}}), encoding='utf-8')
    arch, _, _ = load_native_export(folder)
    puzzle = load_puzzle_graph(path, classes=6)
    assert arch.STATE_STORAGE_LEN == len(puzzle.central) == 256
    assert make_zobrist_words(150, 6, seed=42).shape == (4, 256 * 6)
    report = main(['--weights', str(folder), '--puzzle-info', str(path), '--scramble', 'turn',
        '--max-depth', '0', '--beam', '4', '--parent-batch', '2',
        '--output', str(tmp_path / 'result.json')])
    assert report['status'] == 'depth_limit' and report['depth'] == 0
    with pytest.raises(ValueError, match='geometry'):
        load_native_export(folder, storage_len=128)


@pytest.mark.parametrize('classes', [6, 150])
def test_wide_fixed_score_depth_deduplicates_materializes_and_publishes(classes):
    """Single-rank interpreter evidence, including history and cross-tile moves."""
    from types import SimpleNamespace
    import jax
    from test_beam_candidate_round import fixture
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states
    from tpu_beam_search.beam_fixed_score_depth import make_fixed_score_depth_call
    from tpu_beam_search.beam_history import RankHistoryStore

    state, args = fixture()
    zero = jnp.zeros((1, 128), jnp.uint32)
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(3)
    generators = np.tile(np.arange(256, dtype=np.int32), (2, 1))
    generators[0, [127, 149]] = [149, 127]
    generators[1, [0, 127, 128]] = [127, 128, 0]
    parent = np.zeros(256, np.uint8)
    parent[:150] = np.arange(150) % classes
    parents = np.stack((parent, parent[generators[1]][generators[0]]))
    goal = np.zeros(256, np.uint8)
    table = np.random.default_rng(321).integers(0, 2**32, (4, 256 * classes), dtype=np.uint32)
    table[:, 150 * classes:] = 0
    scores = np.zeros((2, 1, 128), np.uint32)
    scores[0, 0, :2], scores[1, 0, :2] = [7, 1], [0, 6]
    destination = FinalMaterializationState(
        jnp.zeros((128, 256), jnp.uint8), jnp.zeros((1, 5, 128), jnp.uint32),
        zero, jnp.zeros((2, 128), jnp.uint32), zero, jnp.zeros((2, 128), jnp.uint32), zero)
    run = jax.jit(make_fixed_score_depth_call(SimpleNamespace(size=1), state_len=150,
        move_count=2, parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stream3_batch_candidates=2, recv_slot_capacity=4, interpret=True))
    attempt = run(state, jnp.asarray(parents), jnp.asarray(generators), jnp.asarray(goal),
        jnp.asarray(table), jnp.asarray(scores), jnp.array([2], jnp.uint32),
        jnp.array([1], jnp.uint32), beam, jnp.array([1], jnp.uint32), args[-1], destination)
    assert not any(np.asarray(flag).any() for flag in (attempt.candidates.error,
        attempt.final.error, attempt.response_error, attempt.history_error))
    current = PublishedBeamDepth(0, (jnp.asarray(parents),), (2,), RankHistoryStore(world_size=1))
    published = commit_final_epoch_states(current, states_by_rank=(attempt.final,),
        target_counts=attempt.target_counts, move_count=2, interpret=True)
    assert published.depth == 1 and published.counts == (3,)
    entries = [published.history.read_entry(0, 0, i) for i in range(3)]
    assert {(e.parent_idx, e.route_packed) for e in entries} == {(0, 0), (1, 0), (1, 1)}
    for row, entry in zip(np.asarray(published.frontiers[0])[:3], entries, strict=True):
        np.testing.assert_array_equal(row, parents[entry.parent_idx][generators[entry.route_packed]])


def test_wide_host_loop_preserves_width_across_two_depths(monkeypatch):
    """Exercise frontier handoff; device computation is deliberately stubbed."""
    from types import SimpleNamespace
    import jax
    import tpu_beam_search.beam_search_api as api
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Weights

    arch, parents, counts, generators, goal, table = wide_fixture()
    dense = lambda rows, cols: DenseWeights(jnp.zeros((rows, cols), jnp.bfloat16),
                                           jnp.zeros((cols,), jnp.bfloat16))
    weights = Stream1Weights(dense(900, 2), dense(2, 2), (), dense(2, 2))
    calls = []

    def run_depth(*args):
        calls.append(args[1].shape)
        zero = np.zeros((4, 1, 128), np.uint32)
        candidates = SimpleNamespace(error=zero, stop=zero,
            solved=np.zeros((4, 10, 128), np.uint32),
            solved_control=np.zeros((4, 4, 128), np.uint32))
        targets = np.broadcast_to(np.array([2, 0, 0, 0], np.uint32), (4, 4)).copy()
        return SimpleNamespace(candidates=candidates, final=SimpleNamespace(error=zero),
            response_error=zero, history_error=zero, target_counts=targets)

    class FakeDevice:
        platform = 'tpu'
        device_kind = 'TPU v5e'

    def assemble(shape, sharding, shards):
        assert shape == (4, 4, 256)
        return np.concatenate(shards)

    fake_jax = SimpleNamespace(tree=jax.tree, process_count=lambda: 1,
        sharding=SimpleNamespace(Mesh=lambda *a: object(), PartitionSpec=lambda *a: a,
                                NamedSharding=lambda *a: object()),
        device_put=lambda x, *a: x, device_get=lambda x: x,
        shard_map=lambda *a, **k: run_depth, jit=lambda f: f,
        make_array_from_single_device_arrays=assemble)
    monkeypatch.setattr(api, 'jax', fake_jax)
    monkeypatch.setattr(api, 'make_model_score_depth_call', lambda *a, **k: None)
    monkeypatch.setattr(api, 'split_sharded_final_epoch_states', lambda *a, **k: None)
    monkeypatch.setattr(api, 'commit_final_epoch_states', lambda previous, **kw:
        PublishedBeamDepth(previous.depth + 1, previous.frontiers,
                           tuple(map(int, kw['target_counts'])), previous.history))
    result = api.search_model_frontiers(parents=parents, counts=counts, generators=generators,
        central=goal, zobrist=table, weights=weights, architecture=arch, beam_width=8,
        max_depth=2, parent_batch=2, bank_capacity=128, devices=tuple(FakeDevice() for _ in range(4)))
    assert result.status == 'depth_limit' and result.depth == 2
    assert calls == [(4, 4, 256), (4, 4, 256)]


def test_wide_30_move_model_depth_abstractly_lowers_for_four_v5e():
    """JAX TPU lowering evidence only; this does not compile or run Mosaic."""
    import jax
    from dataclasses import replace
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from test_beam_fixed_score_depth import fixed_score_inputs
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Weights

    arch, parents, _, generators, goal, table = wide_fixture(150)
    arch = replace(arch, MOVE_COUNT=30)
    generators = np.resize(generators, (30, 256))
    dense = lambda rows, cols: DenseWeights(jnp.zeros((rows, cols), jnp.bfloat16),
                                           jnp.zeros((cols,), jnp.bfloat16))
    weights = Stream1Weights(dense(22500, 2), dense(2, 2), (), dense(2, 30))
    inputs = list(fixed_score_inputs())
    inputs[1:5] = [jnp.asarray(parents[0, :2]), jnp.asarray(generators),
                   jnp.asarray(goal), jnp.asarray(table)]
    inputs[5] = weights
    inputs[-1] = inputs[-1]._replace(frontier=jnp.zeros((128, 256), jnp.uint8))
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, inputs[0])
    weight_specs = jax.tree.map(lambda _: part, inputs[5])
    final_specs = jax.tree.map(lambda _: part, inputs[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    tiles = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                 bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)
    with jax.sharding.use_abstract_mesh(mesh):
        depth = make_model_score_depth_call(mesh, arch, parent_batch=1, bins=32, period=1,
            clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=30,
            recv_slot_capacity=90, score_scale=1, score_max_q=31,
            pallas_options=tiles, inference_batch=2)
        def local(*args):
            args = jax.tree.map(lambda value: value[0], args)
            return jax.tree.map(lambda value: value[None], depth(*args))
        specs = (state_specs, *(part,) * 4, weight_specs, *(part,) * 5, final_specs)
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=specs,
                                       out_specs=result_specs, check_vma=False))
        structs = jax.tree.map(lambda value: jax.ShapeDtypeStruct((4, *value.shape), value.dtype,
            sharding=NamedSharding(mesh, part)), tuple(inputs))
        ir = mapped.trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir
