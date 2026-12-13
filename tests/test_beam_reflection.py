"""Reference-compatible reflection, independently replayed in the original frame."""
import numpy as np
import pytest

from tpu_beam_search.beam_search_api import BeamSearchResult, BeamSolution


def graph(*, repeated=False):
    goal = np.zeros(128, np.uint8)
    goal[:3] = [0, 0, 1] if repeated else [0, 1, 2]
    permutations = [(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    generators = np.tile(np.arange(128, dtype=np.int32), (len(permutations), 1))
    generators[:, :3] = permutations
    parents = np.zeros((4, 2, 128), np.uint8)
    parents[2, 0] = goal[generators[0 if repeated else 2]]
    counts = np.array([0, 0, 1, 0], np.uint32)
    return dict(parents=parents, counts=counts, generators=generators, central=goal)


def outcome(paths, *, status='solved'):
    solutions = tuple(BeamSolution(tuple(path), 2, 0) for path in paths)
    best = min(solutions, key=lambda x: len(x.moves), default=None)
    return BeamSearchResult(status, 1, best, (0, 0, 1, 0), None, solutions)


def replay(state, moves, generators):
    for move in moves:
        state = state[generators[move]]
    return state


def test_only_reflection_replays_the_transformed_solution_in_the_original_frame():
    from tpu_beam_search.beam_reflection import search_with_reflection

    kwargs = graph()
    saved = kwargs['parents'].copy()
    seen = []

    def search(**values):
        seen.append(values['parents'][2, 0].copy())
        # This independently selected move takes the reflected start to goal.
        assert np.array_equal(replay(seen[-1], (2,), kwargs['generators']), kwargs['central'])
        return outcome([(2,)])

    result = search_with_reflection(search, kwargs, reflect_mode='only', reflection_source=(3,))
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], replay(kwargs['central'], (3,), kwargs['generators']))
    np.testing.assert_array_equal(kwargs['parents'], saved)
    assert result.solution.moves == (3,)
    assert result.solution.final_orientation == 'reflected'
    assert result.solution.searched_moves == (2,) and result.solution.reflection_source == (3,)
    np.testing.assert_array_equal(replay(saved[2, 0], result.solution.moves, kwargs['generators']),
                                  kwargs['central'])
    assert result.reflect_mode == 'only' and result.reflection_runs[0].orientation == 'reflected'


def test_after_original_combines_collections_deduplicates_and_keeps_shortest():
    from dataclasses import replace
    from tpu_beam_search.beam_reflection import search_with_reflection

    kwargs = graph()
    seen = []

    def search(**values):
        seen.append(values['parents'][2, 0].copy())
        paths = [(3, 3), (2,)] if len(seen) == 1 else [(3,), (2, 2)]
        rank = 0 if len(seen) == 1 else 2
        return replace(outcome(paths), solved_overflow_ranks=(rank,),
                       solved_attempted_counts=(129, 0, 0, 0) if rank == 0 else (0, 0, 130, 0))

    # Use a self-consistent original start for both supplied original paths.
    kwargs['parents'][2, 0] = replay(kwargs['central'], (3,), kwargs['generators'])
    result = search_with_reflection(search, kwargs, reflect_mode='after_original')
    assert len(seen) == 2 and result.solution.moves == (2,)
    assert {solution.moves for solution in result.solutions} == {(2,), (3, 3)}
    assert all(solution.final_orientation == 'reflected' for solution in result.solutions)
    assert [run.orientation for run in result.reflection_runs] == ['original', 'reflected']
    assert [run.solved_overflow_ranks for run in result.reflection_runs] == [(0,), (2,)]
    assert [run.solved_attempted_counts for run in result.reflection_runs] == [
        (129, 0, 0, 0), (0, 0, 130, 0)]
    for solution in result.solutions:
        np.testing.assert_array_equal(replay(kwargs['parents'][2, 0], solution.moves,
                                             kwargs['generators']), kwargs['central'])


def test_reflection_rejects_valid_reflected_path_that_fails_in_original_colors():
    from tpu_beam_search.beam_reflection import search_with_reflection

    kwargs = graph(repeated=True)
    assert np.array_equal(replay(kwargs['parents'][2, 0], (0,), kwargs['generators']), kwargs['central'])

    def search(**values):
        assert np.array_equal(replay(values['parents'][2, 0], (3,), kwargs['generators']), kwargs['central'])
        return outcome([(3,)])

    with pytest.raises(ValueError, match='original frame'):
        search_with_reflection(search, kwargs, reflect_mode='only', reflection_source=(0,))


def test_invalid_source_or_non_inverse_closed_moves_fail_before_search():
    from tpu_beam_search.beam_reflection import search_with_reflection

    kwargs = graph()
    def search(**_):
        pytest.fail('invalid reflection input must not launch a search')
    with pytest.raises(ValueError, match='does not solve'):
        search_with_reflection(search, kwargs, reflect_mode='only', reflection_source=(0,))
    with pytest.raises(ValueError, match='inverse-closed'):
        search_with_reflection(search, dict(kwargs, generators=kwargs['generators'][2:3]),
                               reflect_mode='only', reflection_source=(0,))
    with pytest.raises(ValueError, match='requires.*source'):
        search_with_reflection(search, kwargs, reflect_mode='only')


def test_after_original_unsolved_without_source_returns_the_original_result():
    from tpu_beam_search.beam_reflection import search_with_reflection

    kwargs = graph()
    first = outcome([], status='depth_limit')
    calls = []
    def search(**_):
        calls.append(1)
        return first
    assert search_with_reflection(search, kwargs, reflect_mode='after_original') is first
    assert calls == [1]


def test_reflection_rejects_incompatible_multiset_or_multiple_roots_before_search():
    from tpu_beam_search.beam_reflection import search_with_reflection

    kwargs = graph()
    def search(**_):
        pytest.fail('invalid reflection input must not launch a search')
    invalid = kwargs['parents'].copy()
    invalid[2, 0, 0] = 12
    with pytest.raises(ValueError, match='multiset'):
        search_with_reflection(search, dict(kwargs, parents=invalid), reflect_mode='after_original')
    with pytest.raises(ValueError, match='one valid initial'):
        search_with_reflection(search, dict(kwargs, counts=np.array([1, 0, 1, 0])),
                               reflect_mode='after_original')


def test_explicit_source_runs_reflection_even_when_original_search_is_unsolved():
    from tpu_beam_search.beam_reflection import search_with_reflection

    kwargs = graph()
    outcomes = iter([outcome([], status='depth_limit'), outcome([(2,)])])
    result = search_with_reflection(lambda **_: next(outcomes), kwargs,
                                    reflect_mode='after_original', reflection_source=(3,))
    assert result.solution.moves == (3,)
    assert [run.status for run in result.reflection_runs] == ['depth_limit', 'solved']


def test_reflection_off_does_not_require_a_single_initial_state():
    from tpu_beam_search.beam_reflection import search_with_reflection

    marker = object()
    kwargs = {'counts': [2, 0, 0, 0]}
    assert search_with_reflection(lambda **values: marker if values == kwargs else None,
                                  kwargs, reflect_mode='off') is marker
