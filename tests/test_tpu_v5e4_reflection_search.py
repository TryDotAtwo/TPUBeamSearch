"""Preparation and evidence checks; physical execution remains separate."""
import numpy as np
import pytest


def test_reflection_fixture_has_unique_two_step_paths_in_both_frames():
    from validation.tpu_v5e4_reflection_search import fixture, shortest_paths, replay
    arch, parents, counts, generators, goal, _ = fixture()
    start = parents[2, 0]
    assert counts.tolist() == [0, 0, 1, 0]
    assert arch.MOVE_COUNT == 3
    assert shortest_paths(start, goal, generators, limit=2) == [(1, 1)]
    reflected_start = replay(goal, (1, 1), generators)
    assert shortest_paths(reflected_start, goal, generators, limit=2) == [(2, 2)]
    assert np.array_equal(replay(start, (1, 1), generators), goal)


def test_reflection_fixture_verifies_provenance_and_replay():
    from tpu_beam_search.beam_search_api import BeamReflectionRun, BeamSearchResult, BeamSolution
    from validation.tpu_v5e4_reflection_search import fixture, verify_search_result
    _, parents, _, generators, goal, _ = fixture()
    solution = BeamSolution((1, 1), 2, 0, 'reflected', (2, 2), (1, 1))
    runs = tuple(BeamReflectionRun(name, 'solved', 2, (1, 1, 1, 1), 1, None)
                 for name in ('original', 'reflected'))
    result = BeamSearchResult('solved', 2, solution, (1, 1, 1, 1), None,
                              (solution,), None, 'after_original', runs)
    evidence = verify_search_result(result, parents, generators, goal)
    assert evidence['original_replay_verified'] and evidence['reflected_replay_verified']
    broken = BeamSearchResult('solved', 2, BeamSolution((1, 1), 2, 0),
                              (1, 1, 1, 1), None, (), None, 'after_original', runs)
    with pytest.raises(AssertionError, match='provenance'):
        verify_search_result(broken, parents, generators, goal)


def test_suite_reflection_evidence_requires_physical_devices_and_two_replays():
    from validation.tpu_v5e4_suite import _reflection_evidence_valid
    valid = dict(status='passed', runtime={'devices': [
        {'id': i, 'kind': 'TPU v5 lite'} for i in range(4)]},
        reflect_mode='after_original', run_orientations=['original', 'reflected'],
        run_depths=[2, 2], final_moves=[1, 1], searched_moves=[2, 2], source_moves=[1, 1],
        original_replay_verified=True, reflected_replay_verified=True)
    assert _reflection_evidence_valid(valid)
    assert not _reflection_evidence_valid(dict(valid, original_replay_verified=False))
    assert not _reflection_evidence_valid(dict(valid, runtime={'devices': [
        {'id': 0, 'kind': 'cpu'} for _ in range(4)]}))
