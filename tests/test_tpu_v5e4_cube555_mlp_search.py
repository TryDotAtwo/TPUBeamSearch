"""Independent exact oracle and hardware-evidence gate for the ResMLP fixture."""
import jax
import jax.numpy as jnp
import numpy as np


def test_cube555_fixture_scores_match_exact_parity_oracle():
    from validation.tpu_v5e4_cube555_mlp_search import POSITIONS, expected_score_keys, fixture
    from tpu_beam_search.cube555_mlp import cube555_mlp_logits
    from tpu_beam_search.stream1_reference import quantize_score

    arch, parents, generators, _, weights, provenance, model_hashes, children, keys, top = fixture(16, 64)
    assert parents.shape == (4, 16, 256) and generators.shape == (30, 256)
    assert len(children) == 4 * 16 * 30 and len(model_hashes) == 15
    assert provenance['graph_hash'] and np.any(parents[..., :150] >= 128)
    assert len(np.unique((parents[..., POSITIONS] % 2).reshape(-1, 4), axis=0)) == 16
    expected = expected_score_keys(parents)
    np.testing.assert_array_equal(keys, expected)
    np.testing.assert_array_equal(top, np.sort(expected.reshape(-1))[:64])
    call = jax.jit(lambda value: quantize_score(cube555_mlp_logits(value, weights, arch),
                                                SCORE_SCALE=1024, SCORE_MAX_Q=300))
    observed = call(jnp.asarray(parents.reshape(-1, 256)))
    np.testing.assert_array_equal(np.asarray(observed).reshape(4, 16, 30), expected)


def test_cube555_suite_gate_requires_physical_probe_and_complete_replay():
    from validation.tpu_v5e4_suite import _cube555_mlp_evidence_valid
    valid = dict(status='passed', runtime={'devices': [
        {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
        state_len=150, storage_len=256, move_count=30, num_classes=150,
        parents_per_rank=4096, candidate_slots=491520, unique_candidate_states=491520,
        beam=16384, inference_batch=128, parent_batch=4, bank_capacity=16384,
        model_source_dtype='fp32', model_conversion='fp32_to_fp16_to_bfloat16',
        model_artifact_family='upstream_native_to_portable',
        model_artifact_sha256={'manifest.json': 'a'*64, 'parameters.npz': 'b'*64},
        model_type='cube555_resmlpq', trained=False, graph_hash='a'*64, graph_hash_verified=True,
        depth=1, physical_probe_values_exact=3840, fully_replayed_final_rows=16384,
        unique_final_states=16384, top_score_mismatches=0)
    assert _cube555_mlp_evidence_valid(valid)
    for invalid in (dict(valid, physical_probe_values_exact=1), dict(valid, trained=True),
                    dict(valid, model_artifact_family='direct_state_dict'),
                    dict(valid, model_artifact_sha256={'manifest.json': 'a'*64}),
                    dict(valid, candidate_slots=491519), dict(valid, fully_replayed_final_rows=1),
                    dict(valid, runtime={'devices': valid['runtime']['devices'][:3]})):
        assert not _cube555_mlp_evidence_valid(invalid)
