"""Host preparation and physical-evidence gates for the native LN search."""
import numpy as np
import pytest


def test_large_layernorm_fixture_has_only_distinct_non_goal_children():
    from validation.tpu_v5e4_native_layernorm import fixture, oracle_keys
    arch, parents, counts, generators, goal, weights, children = fixture(live_per_rank=16)
    assert counts.tolist() == [16, 16, 16, 16]
    assert parents.shape == (4, 32, 128)
    assert len(children) == 128 and bytes(goal) not in children
    keys = oracle_keys(parents[:, :16], weights, arch)
    assert keys.shape == (4, 16, 2) and keys.dtype == np.uint32
    assert np.unique(keys).size > 1


@pytest.mark.parametrize('head', ['per_move', 'scalar'])
def test_fixture_oracle_matches_live_score_layout_on_cpu(head):
    import jax.numpy as jnp
    from validation.tpu_v5e4_native_layernorm import fixture, oracle_keys
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    arch, parents, _, generators, _, weights, _ = fixture(live_per_rank=16, head=head)
    expected = oracle_keys(parents[:, :16], weights, arch, generators=generators)[0]
    actual = prepare_model_score_batches(jnp.asarray(parents[0, :16]), weights, arch,
                                         parent_batch=16, backend='reference',
                                         generators=jnp.asarray(generators))
    actual = np.asarray(actual[0, 0, :32]).reshape(16, 2)
    assert np.max(np.abs(actual.astype(np.int64) - expected.astype(np.int64))) <= 128


def test_suite_layernorm_gate_requires_full_frontier_and_numeric_evidence():
    from validation.tpu_v5e4_suite import _layernorm_evidence_valid
    valid = dict(status='passed', runtime={'devices': [
        {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
        head='per_move', live_per_rank=1024, candidate_slots=8192, beam=8192, score_values=8192,
        max_abs_key_difference=128, top128_intersection=96,
        depth=1, replayed_rows=8192, unique_rows=8192, expected_rows=8192)
    assert _layernorm_evidence_valid(valid)
    assert not _layernorm_evidence_valid(dict(valid, max_abs_key_difference=129))
    assert not _layernorm_evidence_valid(dict(valid, top128_intersection=95))
    assert not _layernorm_evidence_valid(dict(valid, replayed_rows=8191))
    assert not _layernorm_evidence_valid(dict(valid, head='scalar'))
    assert _layernorm_evidence_valid(dict(valid, head='scalar'), head='scalar')
