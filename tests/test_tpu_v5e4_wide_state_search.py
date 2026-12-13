"""Preparation and strict evidence gate for the 150-position v5e-4 case."""
import numpy as np


def test_wide_fixture_has_30_moves_and_an_independent_ranked_oracle():
    from validation.tpu_v5e4_wide_state_search import fixture
    arch, parents, generators, goal, weights, provenance, children, expected = fixture(16, 64)
    assert (arch.STATE_LEN, arch.STATE_STORAGE_LEN, arch.NUM_CLASSES, arch.MOVE_COUNT) == (150, 256, 150, 30)
    assert parents.shape == (4, 16, 256)
    assert len(children) == 4 * 16 * 30
    assert provenance['graph_hash'] and weights.output.weight.shape[1] == 1
    assert np.any(generators[:, :128] >= 128) and np.any(generators[:, 128:150] < 128)
    candidate = np.take_along_axis(parents[:, :, None, :], generators[None, None, :, :], axis=3)
    scores = ((candidate[:, :, :, :150] != goal[:150]).sum(axis=3) + 3) * 1024
    np.testing.assert_array_equal(expected, np.sort(scores.astype(np.uint32).reshape(-1))[:64])


def test_wide_case_gate_requires_four_devices_all_candidates_and_full_replay():
    from validation.tpu_v5e4_suite import _wide_state_evidence_valid
    valid = dict(status='passed', runtime={'devices': [
        {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
        state_len=150, storage_len=256, move_count=30, num_classes=150,
        parents_per_rank=4096, candidate_slots=491520, unique_candidate_states=491520,
        beam=16384, inference_batch=128, parent_batch=4, bank_capacity=16384,
        model_source_dtype='fp16', model_normalization='none', model_output_dim=1,
        graph_hash='a'*64, graph_hash_verified=True, depth=1,
        fully_replayed_final_rows=16384, unique_final_states=16384, top_score_mismatches=0)
    assert _wide_state_evidence_valid(valid)
    for invalid in (dict(valid, candidate_slots=491519), dict(valid, graph_hash_verified=False),
                    dict(valid, fully_replayed_final_rows=1), dict(valid, top_score_mismatches=1),
                    dict(valid, runtime={'devices': valid['runtime']['devices'][:3]})):
        assert not _wide_state_evidence_valid(invalid)
