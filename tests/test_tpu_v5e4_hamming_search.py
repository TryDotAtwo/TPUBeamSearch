"""Preparation and evidence checks for the large native Hamming TPU case."""
import numpy as np


def test_hamming_fixture_has_exact_ranked_children_and_graph_binding():
    from validation.tpu_v5e4_hamming_search import fixture
    arch, parents, generators, goal, weights, provenance, children, expected = fixture(16, 64)
    assert parents.shape == (4, 16, 128)
    assert arch.MOVE_COUNT == 2 and weights.output.weight.shape == (8, 1)
    assert provenance['normalization'] == 'none' and len(provenance['graph_hash']) == 64
    assert len(children) == 128 and bytes(goal) not in children
    candidate = np.take_along_axis(parents[:, :, None, :], generators[None, None, :, :], axis=3)
    keys = (np.count_nonzero(candidate[:, :, :, :16] != goal[:16], axis=3) + 3) * 1024
    np.testing.assert_array_equal(expected, np.sort(keys.reshape(-1))[:64])


def test_hamming_suite_gate_rejects_partial_or_inexact_results():
    from validation.tpu_v5e4_suite import _hamming_evidence_valid
    valid = dict(status='passed', runtime={'devices': [
        {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
        parents_per_rank=4096, candidate_slots=32768, unique_candidate_states=32768,
        beam=16384, inference_batch=128, model_source_dtype='fp16',
        model_normalization='none', graph_hash_verified=True, depth=1,
        fully_replayed_final_rows=16384, unique_final_states=16384, top_score_mismatches=0)
    assert _hamming_evidence_valid(valid)
    for invalid in (dict(valid, candidate_slots=32767), dict(valid, graph_hash_verified=False),
                    dict(valid, fully_replayed_final_rows=1), dict(valid, top_score_mismatches=1)):
        assert not _hamming_evidence_valid(invalid)


def test_hamming_streamed_depth_abstractly_lowers_for_four_v5e():
    import jax
    import jax.numpy as jnp
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from test_beam_fixed_score_depth import fixed_score_inputs
    from validation.tpu_v5e4_hamming_search import fixture
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call

    arch, parents, generators, goal, weights, _, _, _ = fixture(16, 64)
    inputs = list(fixed_score_inputs())
    inputs[1:5] = [jnp.asarray(parents[0]), jnp.asarray(generators), jnp.asarray(goal),
                   jnp.zeros((4, 128 * 16), jnp.uint32)]
    inputs[5] = jax.tree.map(jnp.asarray, weights)
    inputs[6] = jnp.array([16], jnp.uint32)
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, inputs[0])
    weight_specs = jax.tree.map(lambda _: part, inputs[5])
    final_specs = jax.tree.map(lambda _: part, inputs[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    tiles = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                 bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)
    with jax.sharding.use_abstract_mesh(mesh):
        depth = make_model_score_depth_call(mesh, arch, parent_batch=16, bins=32, period=1,
            clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=32,
            recv_slot_capacity=96, score_scale=1, score_max_q=31,
            pallas_options=tiles, inference_batch=128)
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
