from dataclasses import replace

import jax
import numpy as np
import tpu_beam_search
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from benchmarks import stream1_exact_inference_frontier as frontier
from test_layernorm_followup import model_fixture
from tpu_beam_search.artgor_exact_inference import (
    ArtgorExactConfig,
    choose_artgor_inference_engine,
    prepare_artgor_exact_inference_from_weights,
    prepare_artgor_pallas_exact_inference_from_weights,
)
from tpu_beam_search.stream1_layernorm_exact import (
    stream1_layernorm_exact_prefix,
)
from tpu_beam_search.stream1_layernorm_pallas_exact import (
    PallasExactConfig,
    stream1_layernorm_pallas_exact_inference,
)


def test_selected_config_is_frozen_and_invalid_overrides_fail():
    assert ArtgorExactConfig() == ArtgorExactConfig(
        prefix_bm=4096,
        head_bm=256,
        head_bk=1024,
        head_bn=128,
        dense_rounding="late",
        inference_chunk=32768,
        parent_chunk=131072,
    )
    with np.testing.assert_raises(ValueError):
        ArtgorExactConfig(inference_chunk=24576).validate()
    with np.testing.assert_raises_regex(ValueError, "precision must be"):
        ArtgorExactConfig(precision="float16").validate()


def test_all_pallas_engine_is_exported_from_the_package_api():
    assert tpu_beam_search.PallasExactConfig is PallasExactConfig
    assert (
        tpu_beam_search.prepare_artgor_pallas_exact_inference_from_weights
        is prepare_artgor_pallas_exact_inference_from_weights
    )


def test_unsupported_modes_choose_explicit_jax_fallback():
    assert (
        choose_artgor_inference_engine("exact_split", None, 0.0).selected
        == "exact_split"
    )
    decision = choose_artgor_inference_engine(
        "exact_split", ["q555_6k.pt"], 0.0
    )
    assert decision.selected == "original_jax"
    assert "BLEND_CHECKPOINTS" in decision.reason

    decision = choose_artgor_inference_engine("exact_split", None, 0.25)
    assert decision.selected == "original_jax"
    assert "QV_CONSISTENCY" in decision.reason

    assert (
        choose_artgor_inference_engine("pallas_exact", None, 0.0).selected
        == "pallas_exact"
    )
    decision = choose_artgor_inference_engine(
        "pallas_exact", ["q555_6k.pt"], 0.0
    )
    assert decision.selected == "original_jax"
    assert "BLEND_CHECKPOINTS" in decision.reason

    decision = choose_artgor_inference_engine("pallas_exact", None, 0.25)
    assert decision.selected == "original_jax"
    assert "QV_CONSISTENCY" in decision.reason


def test_interpreted_engine_matches_selected_prefix_and_head_formulas():
    _, states, architecture, weights = model_fixture()
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("core",))
    engine, prepared = prepare_artgor_exact_inference_from_weights(
        weights,
        architecture,
        mesh=mesh,
        config=ArtgorExactConfig(
            prefix_bm=2,
            head_bm=2,
            head_bk=8,
            head_bn=3,
            inference_chunk=2,
            parent_chunk=4,
        ),
        interpret=True,
    )
    states_d = jax.device_put(
        states, NamedSharding(mesh, P("core", None))
    )
    prepared_d = jax.tree.map(
        lambda value: jax.device_put(value, NamedSharding(mesh, P())),
        prepared,
    )

    hidden = engine.prefix(states_d, prepared_d)
    actual = engine.head(hidden, prepared_d)
    benchmark_prefix = frontier._mapped(
        lambda value, runtime_weights: stream1_layernorm_exact_prefix(
            value,
            runtime_weights,
            architecture,
            bm=2,
            interpret=True,
        ),
        mesh=mesh,
        weights_example=prepared,
    )
    benchmark_head = frontier._mapped(
        frontier.head_call(
            {
                "backend": "pallas",
                "bm": 2,
                "bk": 8,
                "bn": 3,
                "dense_rounding": "late",
            },
            architecture,
            interpret=True,
        ),
        mesh=mesh,
        weights_example=prepared,
    )
    expected_hidden = benchmark_prefix(states_d, prepared_d)
    expected = benchmark_head(expected_hidden, prepared_d)

    np.testing.assert_array_equal(hidden, expected_hidden)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(engine(states_d, prepared_d), actual)


def test_cuda_fp16_reference_rounds_body_and_preserves_fp32_readout(monkeypatch):
    import jax.numpy as jnp
    from tpu_beam_search import artgor_exact_inference as api
    from tpu_beam_search.beam_score import pallas_score_keys

    params, states, architecture, bf16_weights = model_fixture()
    mesh = Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    config = ArtgorExactConfig(
        prefix_bm=2, head_bm=2, head_bk=4, head_bn=3,
        inference_chunk=2, parent_chunk=4, precision='cuda_fp16_reference')
    with np.testing.assert_raises_regex(ValueError, 'requires FP32 logical weights'):
        prepare_artgor_exact_inference_from_weights(
            bf16_weights, architecture, mesh=mesh, config=config, interpret=True)
    with np.testing.assert_raises_regex(ValueError, 'staged Artgor beam assembles BF16'):
        tpu_beam_search.prepare_artgor_exact_beam_runtime(params, mesh=mesh, exact_config=config)

    params['embed'] = jnp.ones((3, 2), jnp.float32).at[0, 0].set(0.10953058302402496)
    # A bias and dot correction of 3/8192 each give a half-rounded Dense
    # output of 1+1/1024 in channel 0, with 1 in the other seven channels.
    # Rounding the dot before its bias would produce eight identical 1s.
    params['input_stack'] = [dict(
        lin_w=jnp.zeros((4, 8), jnp.float32).at[1, :].set(1).at[2, 0].set(3/8192),
        lin_b=jnp.zeros(8, jnp.float32).at[0].set(3/8192),
        ln_gamma=jnp.ones(8, jnp.float32), ln_beta=jnp.zeros(8, jnp.float32))]
    params['res_blocks'] = [{name: jnp.zeros_like(array)
                             for name, array in params['res_blocks'][0].items()}]
    params['res_blocks'][0]['ln2_beta'] = jnp.zeros(8, jnp.float32).at[0].set(3/16384)
    params['head_w'] = jnp.zeros((8, 3), jnp.float32).at[0, 0].set(3)
    params['head_b'] = jnp.zeros(3, jnp.float32).at[0].set(0.0012211)

    # Use the checkpoint preparation entry point with the existing tiny model.
    monkeypatch.setattr(api, 'ARTGOR_Q_CONTRACT', (2, 3, 2, 8, 8, 1, 3))
    engine, weights, _ = api.prepare_artgor_exact_inference(
        params, mesh=mesh, config=config, state_storage_len=2, interpret=True)
    assert float(weights.embedding.low[0, 0, 0]) == 0.10955810546875
    assert float(weights.output.bias[0]) == 5/4096

    hidden = engine.prefix(states[:1], weights)
    assert hidden.dtype == jnp.float32
    # FP32 LayerNorm rounded to half gives .268798828125. The residual adds
    # 3/16384 and rounds once more to the next half value.
    np.testing.assert_array_equal(hidden, [[0.26904296875, 0, 0, 0, 0, 0, 0, 0]])
    scores = engine.head(jnp.asarray([[1, 0, 0, 0, 0, 0, 0, 0]], jnp.float32), weights)
    assert scores.dtype == jnp.float32
    np.testing.assert_array_equal(scores, [[3.001220703125, 0, 0]])
    for dtype, expected_key in ((jnp.float32, 3073), (jnp.float16, 3074), (jnp.bfloat16, 3072)):
        keys, error = pallas_score_keys(
            scores.astype(dtype), jnp.array([1], jnp.uint32), score_scale=1024,
            score_max_q=16, interpret=True)
        assert int(keys[0, 0]) == expected_key and int(error[0, 0]) == 0


def test_interpreted_artgor_pallas_exact_engine_matches_direct_all_pallas_call():
    _, states, architecture, weights = model_fixture()
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("core",))
    config = PallasExactConfig(
        embedding_bm=2,
        input_bm=2,
        input_bk=8,
        input_bn=8,
        residual_bm=2,
        residual_bk=8,
        residual_bn=8,
        head_bm=2,
        head_bk=8,
        head_bn=8,
        layernorm_arithmetic="legacy_bf16",
    )
    engine, prepared = prepare_artgor_pallas_exact_inference_from_weights(
        weights,
        architecture,
        mesh=mesh,
        config=config,
        interpret=True,
    )
    states_d = jax.device_put(states, NamedSharding(mesh, P("core", None)))
    prepared_d = jax.tree.map(
        lambda value: jax.device_put(value, NamedSharding(mesh, P())), prepared,
    )

    actual = engine(states_d, prepared_d)
    expected = stream1_layernorm_pallas_exact_inference(
        states,
        prepared,
        architecture,
        config=config,
        interpret=True,
    )

    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_exact_artgor_engine_is_external_scorer_for_donor_frontier_ring():
    import jax.numpy as jnp
    from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
    from tpu_beam_search.beam_frontier_scheduler import make_sharded_frontier_calls
    from tpu_beam_search.beam_stream2_batch import Stream2Batch

    _, fixture_states, architecture, model_weights = model_fixture()
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("core",))
    config = ArtgorExactConfig(
        prefix_bm=2, head_bm=2, head_bk=8, head_bn=3,
        inference_chunk=2, parent_chunk=4)
    logical_engine, _ = prepare_artgor_exact_inference_from_weights(
        model_weights, architecture, mesh=mesh, config=config, interpret=True)
    architecture = replace(architecture, STATE_STORAGE_LEN=architecture.STATE_LEN + 2)
    engine, prepared = prepare_artgor_exact_inference_from_weights(
        model_weights, architecture, mesh=mesh, config=config, interpret=True)
    prepared = jax.tree.map(
        lambda value: jax.device_put(value, NamedSharding(mesh, P())), prepared)
    ranks = mesh.size

    def empty_ring(count, capacity):
        batch = Stream2Batch(
            jnp.zeros((8, capacity), jnp.uint32).at[6].set(0xffffffff),
            jnp.zeros((1, capacity), jnp.uint32), count,
            jnp.zeros((2, 128), jnp.uint32),
            jnp.zeros((1, capacity), jnp.uint32),
            jnp.zeros((4, capacity), jnp.uint32),
            jnp.zeros((1, capacity), jnp.uint32))
        return CandidateRingBatch(
            batch, jnp.zeros((1, capacity), jnp.uint32),
            jnp.zeros((1, 128), jnp.uint32),
            jnp.zeros((2, 128), jnp.uint32))

    class LocalRound:
        candidate_capacity = 512

        def produce_ring(self, parent_slots, generators, central, zobrist,
                         parent_counts, score_slots, parent_bases,
                         payload_ring_base, **kwargs):
            del parent_slots, generators, central, zobrist, parent_counts
            del parent_bases, payload_ring_base, kwargs
            total = jnp.sum(jnp.abs(score_slots.astype(jnp.float32)))
            count = total.astype(jnp.uint32).reshape((1,))
            return empty_ring(count, self.candidate_capacity)

        def consume_ring(self, state, ring, depth, beam, force, neutral):
            del ring, depth, beam, force, neutral
            return state, jnp.zeros((1, 1, 128), jnp.uint32)

    calls = make_sharded_frontier_calls(
        LocalRound(), mesh, state_specs=P("core", None),
        score_ring=engine, parents_per_slot=128, slot_count=1,
        move_count=architecture.MOVE_COUNT,
        weights_example=prepared)
    # Poison storage padding. The compiled prefix must score only the logical state.
    parent_slots = jnp.pad(jnp.tile(fixture_states, (64, 1)), ((0, 0), (0, 2)),
                           constant_values=255)
    frontier = jnp.broadcast_to(
        parent_slots[None, ...], (ranks, 128, architecture.STATE_STORAGE_LEN))
    frontier = jax.device_put(
        frontier, NamedSharding(mesh, P("core", None, None)))
    counts = jnp.full((ranks,), 128, jnp.uint32)
    args = (
        frontier, counts, jnp.asarray([0], jnp.uint32), prepared,
        jnp.zeros((architecture.MOVE_COUNT, 2), jnp.int32),
        jnp.zeros((architecture.STATE_STORAGE_LEN,), jnp.uint8),
        jnp.zeros((4, architecture.STATE_STORAGE_LEN * 2), jnp.uint32),
        None, None)

    actual_ring = calls.producer(*args)
    flat_states = frontier.reshape(
        (ranks * 128, architecture.STATE_STORAGE_LEN))
    expected_scores = logical_engine(flat_states[:, :architecture.STATE_LEN], prepared)
    np.testing.assert_array_equal(engine(flat_states, prepared), expected_scores)
    expected_counts = jnp.sum(
        jnp.abs(expected_scores.astype(jnp.float32)).reshape(
            (ranks, 128, architecture.MOVE_COUNT)),
        axis=(1, 2)).astype(jnp.uint32)[:, None]

    np.testing.assert_array_equal(
        np.asarray(actual_ring.batch.count), np.asarray(expected_counts))
