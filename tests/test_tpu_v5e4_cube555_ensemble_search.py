"""Exact synthetic ensemble oracle and physical-evidence acceptance gate."""
import jax
import jax.numpy as jnp
import numpy as np


def test_ensemble_stress_fixture_matches_independent_exact_oracle():
    from tpu_beam_search.cube555_ensemble import cube555_ensemble_logits
    from tpu_beam_search.stream1_reference import quantize_score
    from validation.tpu_v5e4_cube555_ensemble_search import fixture

    arch, parents, _, _, weights, provenance, _, children, keys, top = fixture(16, 64)
    assert parents.shape == (4, 16, 256) and len(children) == 4*16*30
    assert provenance['graph_hash'] == 'c0edb241cf09ce022df360de2a54985009bf6de4a2cb62f26de722bb0fd93400'
    assert weights.coefficients == (.5, .5)
    observed = jax.jit(lambda x: quantize_score(cube555_ensemble_logits(x, weights, arch),
                                                SCORE_SCALE=1024, SCORE_MAX_Q=300))(
                                                    jnp.asarray(parents.reshape(-1, 256)))
    np.testing.assert_array_equal(np.asarray(observed).reshape(4, 16, 30), keys)
    np.testing.assert_array_equal(top, np.sort(keys.reshape(-1))[:64])


def test_ensemble_gate_requires_two_members_and_full_physical_replay():
    from validation.tpu_v5e4_suite import _cube555_ensemble_evidence_valid
    valid = dict(status='passed', runtime={'devices': [{'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
        state_len=150, storage_len=256, num_classes=150, move_count=30,
        parents_per_rank=4096, candidate_slots=491520, unique_candidate_states=491520,
        beam=16384, inference_batch=128, parent_batch=4, bank_capacity=16384,
        resident_shards_per_rank=2,
        graph_hash='a'*64, graph_hash_verified=True, depth=1, trained=False,
        model_type='cube555_transformer_resmlp_ensemble', coefficients=[.5, .5],
        artifact_families=['cube555_transformer', 'cube555_mlp'],
        transformer_artifact_sha256={'manifest.json': 'a'*64, 'parameters.npz': 'b'*64, 'layout.json': 'c'*64},
        mlp_artifact_sha256={'manifest.json': 'd'*64, 'parameters.npz': 'e'*64},
        source_sha256={**{f'validation/fixtures/cube555_native_transformer_stress/{name}': value
                          for name, value in {'manifest.json': 'a'*64, 'parameters.npz': 'b'*64, 'layout.json': 'c'*64}.items()},
                       **{f'validation/fixtures/cube555_native_stress/{name}': value
                          for name, value in {'manifest.json': 'd'*64, 'parameters.npz': 'e'*64}.items()}},
        physical_probe_values_exact=3840, fully_replayed_final_rows=16384,
        unique_final_states=16384, top_score_mismatches=0)
    assert _cube555_ensemble_evidence_valid(valid)
    for bad in (dict(valid, coefficients=[1., 0.]), dict(valid, artifact_families=['cube555_mlp']),
                dict(valid, physical_probe_values_exact=0), dict(valid, trained=True),
                dict(valid, resident_shards_per_rank=1),
                dict(valid, resident_shards_per_rank=2.0),
                dict(valid, unique_final_states=10)):
        assert not _cube555_ensemble_evidence_valid(bad)
