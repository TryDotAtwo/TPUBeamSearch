"""Scoring must preserve CUDA's parent-major candidate order and key rules."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from test_stream1_inference import tiny_architecture, tiny_weights


TILES = dict(bm=2, bk_input=2, bn_input=2, bk_hidden=2, bn_hidden=2,
             bk_residual=2, bn_residual=2, bk_output=2, bn_output=2)


def test_score_key_half_ties_follow_cuda_nearest_even():
    from tpu_beam_search.stream1_reference import quantize_score
    scores = jnp.array([.5, 1.5, 2.5, 3.5], jnp.float32) / 1024
    np.testing.assert_array_equal(quantize_score(scores, SCORE_SCALE=1024, SCORE_MAX_Q=300),
                                  [0, 2, 2, 4])


@pytest.mark.parametrize('parent_capacity', [2, 6, 8])
def test_streamed_score_schedule_admits_exactly_the_original_batches(parent_capacity):
    import jax
    from tpu_beam_search.beam_fixed_score_depth import _scan_score_batches

    parents = jnp.arange(1, parent_capacity + 1, dtype=jnp.uint8)[:, None]
    def score_chunk(chunk, generators, weights):
        values = chunk[:, 0].astype(jnp.uint32)
        scores = jnp.stack((values, values + 100), axis=1).reshape((-1, 4))
        return jnp.pad(scores, ((0, 0), (0, 124)))[:, None, :]
    def admit(accumulator, item):
        index, scores = item
        return accumulator.at[index].set(scores[0, :4]), None
    def run():
        return _scan_score_batches(jnp.zeros((parent_capacity // 2, 4), jnp.uint32),
            parents, None, None, parent_batch=2, inference_batch=4,
            score_batch_fn=score_chunk, run_batch=admit)
    actual = jax.jit(run)()
    values = np.arange(1, parent_capacity + 1, dtype=np.uint32)
    expected = np.stack((values, values + 100), axis=1).reshape((-1, 4))
    np.testing.assert_array_equal(actual, expected)


def test_streamed_first_stop_does_not_score_later_groups_or_the_tail():
    import jax
    from typing import NamedTuple
    from tpu_beam_search.beam_fixed_score_depth import _scan_score_batches

    class State(NamedTuple):
        seen: jnp.ndarray
        stop: jnp.ndarray

    parents = jnp.arange(5, dtype=jnp.uint8)[:, None]
    scored = []
    def score_chunk(chunk, generators, model):
        jax.debug.callback(lambda value: scored.append(int(value)), chunk[0, 0], ordered=True)
        return jnp.zeros((2, 1, 128), jnp.uint32)
    def admit(state, item):
        index, _ = item
        # In production, candidate_round performs this all-rank agreement.
        seen = state.seen + (state.stop[0, 0] == 0).astype(jnp.uint32)
        stop = state.stop.at[0, 0].set(jnp.uint32(1))
        return State(seen, stop), None
    initial = State(jnp.uint32(0), jnp.zeros((1, 128), jnp.uint32))
    result = jax.jit(lambda: _scan_score_batches(initial, parents, None, None,
        parent_batch=1, inference_batch=2, score_batch_fn=score_chunk,
        run_batch=admit, stop_on_found=True))()
    result.seen.block_until_ready()
    assert int(result.seen) == 1
    assert scored == [0]


@pytest.mark.parametrize('live_count', [0, 3, 4, 5, 8, 9, 10])
def test_streamed_scoring_skips_empty_groups_but_keeps_every_candidate_epoch(live_count):
    import jax
    from tpu_beam_search.beam_fixed_score_depth import _scan_score_batches

    parents = jnp.arange(1, 11, dtype=jnp.uint8)[:, None]
    scored = []
    def score_chunk(chunk, generators, weights):
        jax.debug.callback(lambda value: scored.append(int(value)), chunk[0, 0], ordered=True)
        values = chunk[:, 0].astype(jnp.uint32)
        scores = jnp.stack((values, values + 100), axis=1).reshape((2, 4))
        return jnp.pad(scores, ((0, 0), (0, 124)))[:, None, :]
    def admit(accumulator, item):
        index, scores = item
        # Recording every epoch models the collective participation requirement.
        return accumulator.at[index].set(jnp.concatenate((index[None] + 1, scores[0, :4]))), None

    def run(count):
        return _scan_score_batches(jnp.zeros((5, 5), jnp.uint32), parents, None, None,
            parent_batch=2, inference_batch=4, score_batch_fn=score_chunk,
            run_batch=admit, parent_count=count)

    actual = np.asarray(jax.jit(run)(jnp.asarray([live_count], jnp.uint32)))
    np.testing.assert_array_equal(actual[:, 0], np.arange(1, 6))
    values = np.arange(1, 11, dtype=np.uint32)
    expected = np.stack((values, values + 100), axis=1).reshape((-1, 4))
    for parent in range(live_count):
        row, pair = divmod(parent, 2)
        np.testing.assert_array_equal(actual[row, 1 + 2 * pair:3 + 2 * pair],
                                      expected[row, 2 * pair:2 + 2 * pair])
    assert scored == [start + 1 for start in (0, 4, 8) if start < live_count]


def test_model_depth_validates_bounded_inference_batch():
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    for invalid in (0, 3, -2, True):
        with pytest.raises(ValueError, match='inference batch'):
            make_model_score_depth_call(SimpleNamespace(size=1), tiny_architecture(),
                parent_batch=2, bins=8, period=1, clean_ready_threshold=120,
                dirty_trigger=1, score_scale=1, score_max_q=7,
                inference_batch=invalid, interpret=True)


def scalar_model():
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights
    arch = Stream1Architecture(STATE_LEN=2, STATE_STORAGE_LEN=4, NUM_CLASSES=3,
        HIDDEN1=2, HIDDEN2=2, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    weights = Stream1Weights(
        DenseWeights(jnp.array([[1, 0], [2, 0], [3, 0], [0, 4], [0, 5], [0, 6]], jnp.bfloat16),
                     jnp.zeros(2, jnp.bfloat16)),
        DenseWeights(jnp.eye(2, dtype=jnp.bfloat16), jnp.zeros(2, jnp.bfloat16)), (),
        DenseWeights(jnp.array([[2], [1]], jnp.bfloat16), jnp.zeros(1, jnp.bfloat16)))
    return arch, weights


@pytest.mark.parametrize('scalar', [False, True])
@pytest.mark.parametrize('backend', ['reference', 'pallas'])
def test_streamed_model_score_schedule_matches_full_frontier(scalar, backend):
    import jax
    from tpu_beam_search.beam_fixed_score_depth import _scan_score_batches
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    arch, weights = scalar_model() if scalar else (tiny_architecture(), tiny_weights())
    parents = jnp.array([[0, 2, 0, 0], [2, 1, 0, 0], [1, 0, 0, 0],
                         [1, 2, 0, 0], [2, 0, 0, 0], [0, 1, 0, 0]], jnp.uint8)
    generators = jnp.asarray(np.tile(np.arange(4, dtype=np.int32), (arch.MOVE_COUNT, 1)))
    generators = generators.at[1, :2].set(jnp.array([1, 0], jnp.int32))
    options = dict(backend=backend, interpret=True, parent_batch=2,
                   pallas_options=TILES if backend == 'pallas' else None)
    expected = prepare_model_score_batches(parents, weights, arch, generators=generators, **options)
    def score_chunk(chunk, gen, model):
        return prepare_model_score_batches(chunk, model, arch, generators=gen, **options)
    def admit(accumulator, item):
        index, scores = item
        return accumulator.at[index].set(scores), None
    def run(inputs, model):
        return _scan_score_batches(jnp.zeros_like(expected), inputs, generators, model,
            parent_batch=2, inference_batch=4, score_batch_fn=score_chunk, run_batch=admit)
    np.testing.assert_array_equal(jax.jit(run)(parents, weights), expected)


@pytest.mark.parametrize('backend', ['reference', 'pallas'])
def test_scalar_model_scores_children_in_parent_move_order_with_native_offset(backend):
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    arch, weights = scalar_model()
    parents = jnp.array([[0, 2, 0, 0], [2, 1, 0, 0]], jnp.uint8)
    generators = jnp.array([[0, 1, 2, 3], [1, 0, 2, 3]], jnp.int32)
    opts = dict(pallas_options=TILES) if backend == 'pallas' else {}
    scores = prepare_model_score_batches(parents, weights, arch, generators=generators,
        parent_batch=2, backend=backend, interpret=True, **opts)
    np.testing.assert_array_equal(np.asarray(scores)[0, 0, :4], np.array([11, 13, 14, 13]) * 1024)
    assert np.all(np.asarray(scores)[0, 0, 4:] == 0)


def test_scalar_head_accumulates_before_float_bias_and_offset_without_bf16_rounding():
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    arch, weights = scalar_model()
    weights = weights._replace(
        input=weights.input._replace(weight=jnp.zeros_like(weights.input.weight),
                                     bias=jnp.array([1, 1 / 256], jnp.bfloat16)),
        output=weights.output._replace(weight=jnp.ones((2, 1), jnp.bfloat16)))
    scores = prepare_model_score_batches(jnp.zeros((2, 4), jnp.uint8), weights, arch,
        generators=jnp.array([[0, 1, 2, 3], [1, 0, 2, 3]], jnp.int32),
        parent_batch=2, backend='reference')
    np.testing.assert_array_equal(np.asarray(scores)[0, 0, :4], [4100] * 4)


def test_scalar_scores_abstractly_lower_for_four_v5e_devices():
    import jax
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights
    arch = Stream1Architecture(STATE_LEN=16, STATE_STORAGE_LEN=128, NUM_CLASSES=16,
        HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    weights = Stream1Weights(
        DenseWeights(jnp.zeros((256, 128), jnp.bfloat16), jnp.zeros(128, jnp.bfloat16)),
        DenseWeights(jnp.zeros((128, 128), jnp.bfloat16), jnp.zeros(128, jnp.bfloat16)), (),
        DenseWeights(jnp.zeros((128, 1), jnp.bfloat16), jnp.zeros(1, jnp.bfloat16)))
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    options = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                   bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)
    with jax.sharding.use_abstract_mesh(mesh):
        def local(parents, generators, model):
            model = jax.tree.map(lambda x: x[0], model)
            return prepare_model_score_batches(parents[0], model, arch, generators=generators[0],
                                              parent_batch=16, pallas_options=options)[None]
        weight_specs = jax.tree.map(lambda _: part, weights)
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, part, weight_specs),
                                       out_specs=part, check_vma=False))
        spec = lambda shape, dtype: jax.ShapeDtypeStruct((4, *shape), dtype,
                                                         sharding=NamedSharding(mesh, part))
        structs = (spec((16, 128), jnp.uint8), spec((2, 128), jnp.int32),
                   jax.tree.map(lambda x: spec(x.shape, x.dtype), weights))
        ir = mapped.trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir and 'stablehlo.gather' in ir


def test_model_scores_are_batched_parent_then_move_and_padding_is_neutral():
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    parents = jnp.array([[0, 2, 99, 88], [1, 0, 77, 66],
                         [0, 2, 55, 44], [1, 0, 33, 22]], jnp.uint8)
    scores = prepare_model_score_batches(parents, tiny_weights(), tiny_architecture(),
        parent_batch=2, interpret=True, pallas_options=TILES)
    expected = np.zeros((2, 1, 128), np.uint32)
    expected[:, 0, :6] = np.array([7, 25, 7, 1, 9, 5], np.uint32) * 1024
    np.testing.assert_array_equal(scores, expected)


def test_output_bias_is_added_in_float_after_the_bfloat16_matrix_result():
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    weights = tiny_weights()
    weights = weights._replace(output=weights.output._replace(
        bias=weights.output.bias.at[0].set(jnp.bfloat16(1 / 512))))
    parents = jnp.array([[0, 2, 99, 88], [1, 0, 77, 66]], jnp.uint8)
    scores = prepare_model_score_batches(parents, weights, tiny_architecture(),
        parent_batch=2, interpret=True, pallas_options=TILES)
    # CUDA's CUTLASS epilogue loads the BF16 matmul output, adds the BF16 bias
    # in FP32, and only then converts to integer score keys.
    assert int(scores[0, 0, 0]) == 6146
    assert int(scores[0, 0, 3]) == 2


def test_hidden_matrix_is_rounded_before_cuda_bias_and_activation():
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights
    arch = Stream1Architecture(STATE_LEN=1, STATE_STORAGE_LEN=4, NUM_CLASSES=2,
        HIDDEN1=2, HIDDEN2=1, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    weights = Stream1Weights(
        DenseWeights(jnp.zeros((2, 2), jnp.bfloat16), jnp.ones(2, jnp.bfloat16)),
        DenseWeights(jnp.array([[1], [1 / 256]], jnp.bfloat16),
                     jnp.array([1 / 256], jnp.bfloat16)),
        (), DenseWeights(jnp.ones((1, 2), jnp.bfloat16), jnp.zeros(2, jnp.bfloat16)))
    scores = prepare_model_score_batches(jnp.zeros((2, 4), jnp.uint8), weights,
        arch, parent_batch=2, interpret=True, pallas_options=TILES)
    # 1 + 1/256 rounds to BF16 1; adding another 1/256 then rounds to 1.
    np.testing.assert_array_equal(np.asarray(scores)[0, 0, :4], [1024] * 4)


def test_model_depth_rejects_a_score_histogram_narrower_than_the_key_range():
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    with pytest.raises(ValueError, match='score key range'):
        make_model_score_depth_call(SimpleNamespace(size=1), tiny_architecture(),
            parent_batch=2, bins=4096, period=1, clean_ready_threshold=120,
            dirty_trigger=1, interpret=True)


@pytest.mark.parametrize(('inference_batch', 'live_count'),
    [(None, 2), (2, 2), (1, 1), (1, 0)],
    ids=['full-frontier', 'streamed', 'one-empty-group', 'empty-rank'])
def test_scalar_model_depth_matches_independent_fixed_score_depth(inference_batch, live_count):
    import jax
    from test_beam_fixed_score_depth import depth_call, fixed_score_inputs
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights
    values = list(fixed_score_inputs())
    values[6] = jnp.array([live_count], jnp.uint32)
    state, parents, generators, central, zobrist, _, counts, depth, beam, force, neutral, dst = values
    arch = Stream1Architecture(STATE_LEN=120, STATE_STORAGE_LEN=128, NUM_CLASSES=5,
        HIDDEN1=2, HIDDEN2=2, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    iw = np.zeros((600, 2), np.float32)
    iw[:5, 0] = np.arange(5)
    weights = Stream1Weights(
        DenseWeights(jnp.asarray(iw, jnp.bfloat16), jnp.zeros(2, jnp.bfloat16)),
        DenseWeights(jnp.eye(2, dtype=jnp.bfloat16), jnp.zeros(2, jnp.bfloat16)), (),
        DenseWeights(jnp.array([[1], [0]], jnp.bfloat16), jnp.zeros(1, jnp.bfloat16)))
    expected_scores = np.zeros((2, 1, 128), np.uint32)
    for parent in range(2):
        for move in range(2):
            expected_scores[parent, 0, move] = 3 + int(parents[parent, generators[move, 0]])
    values[5] = jnp.asarray(expected_scores)
    fixed = depth_call()(*values)
    model = make_model_score_depth_call(SimpleNamespace(size=1), arch, parent_batch=1,
        bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
        stream3_batch_candidates=2, recv_slot_capacity=4, score_scale=1, score_max_q=7,
        interpret=True, pallas_options=TILES, inference_batch=inference_batch)
    actual = jax.jit(model)(state, parents, generators, central, zobrist, weights, counts,
                            depth, beam, force, neutral, dst)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(fixed), strict=True):
        np.testing.assert_array_equal(got, want)


def test_streamed_scalar_depth_with_tail_matches_independent_fixed_scores():
    """The final padded inference group must not add a candidate/collective round."""
    import jax
    from test_beam_fixed_score_depth import depth_call, fixed_score_inputs
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights
    values = list(fixed_score_inputs())
    state, original, generators, central, zobrist, _, _, depth, beam, force, neutral, dst = values
    parents = jnp.concatenate((original, original[0:1, generators[0]]), axis=0)
    counts = jnp.array([3], jnp.uint32)
    values[1], values[6] = parents, counts
    arch = Stream1Architecture(STATE_LEN=120, STATE_STORAGE_LEN=128, NUM_CLASSES=5,
        HIDDEN1=2, HIDDEN2=2, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    iw = np.zeros((600, 2), np.float32)
    iw[:5, 0] = np.arange(5)
    weights = Stream1Weights(
        DenseWeights(jnp.asarray(iw, jnp.bfloat16), jnp.zeros(2, jnp.bfloat16)),
        DenseWeights(jnp.eye(2, dtype=jnp.bfloat16), jnp.zeros(2, jnp.bfloat16)), (),
        DenseWeights(jnp.array([[1], [0]], jnp.bfloat16), jnp.zeros(1, jnp.bfloat16)))
    expected_scores = np.zeros((3, 1, 128), np.uint32)
    for parent in range(3):
        for move in range(2):
            expected_scores[parent, 0, move] = 3 + int(parents[parent, generators[move, 0]])
    values[5] = jnp.asarray(expected_scores)
    fixed = depth_call()(*values)
    model = make_model_score_depth_call(SimpleNamespace(size=1), arch, parent_batch=1,
        bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
        stream3_batch_candidates=2, recv_slot_capacity=4, score_scale=1, score_max_q=7,
        interpret=True, pallas_options=TILES, inference_batch=2)
    actual = jax.jit(model)(state, parents, generators, central, zobrist, weights, counts,
                            depth, beam, force, neutral, dst)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(fixed), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize('stop_on_found', [False, True])
def test_streamed_model_depth_abstractly_lowers_on_four_v5e(stop_on_found):
    import jax
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from test_beam_fixed_score_depth import fixed_score_inputs
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights

    inputs = list(fixed_score_inputs())
    # Exercise both one full inference group and the padded tail group.
    inputs[1] = jnp.pad(inputs[1], ((0, 4), (0, 0)))
    arch = Stream1Architecture(STATE_LEN=120, STATE_STORAGE_LEN=128, NUM_CLASSES=5,
        HIDDEN1=128, HIDDEN2=128, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    def dense(rows, cols):
        return DenseWeights(jnp.zeros((rows, cols), jnp.bfloat16), jnp.zeros(cols, jnp.bfloat16))
    weights = Stream1Weights(dense(600, 128), dense(128, 128), (), dense(128, 1))
    values = (*inputs[:5], weights, *inputs[6:])
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, values[0])
    weight_specs = jax.tree.map(lambda _: part, weights)
    final_specs = jax.tree.map(lambda _: part, values[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    tiles = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                 bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)
    with jax.sharding.use_abstract_mesh(mesh):
        depth = make_model_score_depth_call(mesh, arch, parent_batch=1, bins=8, period=1,
            clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=2,
            recv_slot_capacity=6, score_scale=1, score_max_q=7, inference_batch=4,
            pallas_options=tiles, stop_on_found=stop_on_found)
        def local(*args):
            args = jax.tree.map(lambda value: value[0], args)
            return jax.tree.map(lambda value: value[None], depth(*args))
        specs = (state_specs, *(part,) * 4, weight_specs, *(part,) * 5, final_specs)
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=specs,
                                       out_specs=result_specs, check_vma=False))
        structs = jax.tree.map(lambda value: jax.ShapeDtypeStruct((4, *value.shape), value.dtype,
            sharding=NamedSharding(mesh, part)), values)
        ir = mapped.trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir and 'stablehlo.while' in ir
