"""Plan a meaningful four-rank K2 search gate without allocating a TPU."""
import numpy as np
import pytest


@pytest.mark.parametrize('mode', ['k2_only', 'k1_k2'])
def test_large_radius_three_fixture_has_one_independent_touch(mode):
    from validation.tpu_v5e4_touch_search import fixture

    _, parents, generators, goal, _, immediate, suffix = fixture(1024, mode=mode, radius=3)
    assert parents.shape == (4, 1024, 128) and len(generators) == 2
    assert not immediate and (2, 512, 1, (1,)) in suffix
    state = parents[2, 512].copy()
    for move in ((1, 1, 1) if mode == 'k1_k2' else (1, 1)):
        state = state[generators[move]]
    np.testing.assert_array_equal(state, goal)


def test_suite_requires_four_chip_replayed_large_k2_evidence():
    from validation.tpu_v5e4_suite import CASES, _touch_evidence_valid

    assert 'k2_loop_large' in CASES and 'k1_k2_loop_large' in CASES
    report = {'status': 'passed', 'runtime': {'devices': [
        {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
        'events': [{'case': 'k2_only', 'status': 'passed',
                    'parents_per_rank': 1024, 'candidate_slots': 8192,
                    'k2_radius': 3, 'k2_scan': 'loop_tiled',
                    'depth': 1, 'replay_verified': True, 'origin_rank': 2,
                    'origin_parent': 512, 'moves': [1, 1],
                    'oracle_immediate_hits': 0, 'oracle_additional_suffix_hits': 1}]}
    assert _touch_evidence_valid(report, 'k2_only')
    report['events'][0]['replay_verified'] = False
    assert not _touch_evidence_valid(report, 'k2_only')
