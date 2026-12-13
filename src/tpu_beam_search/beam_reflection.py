"""Solution-based reflection with replay in the original puzzle frame.

The orchestration follows MultiGPUBeamSearch's source-pinned native adapter.
Each search uses the supplied existing device list; this module never creates
or manages TPU resources. Reflection is defined for a single initial state.
"""
from dataclasses import replace
import numpy as np

from .beam_search_api import BeamReflectionRun, BeamSolution


def _setup(options):
    parents, counts, generators, goal = map(np.asarray, (options['parents'], options['counts'],
                                                         options['generators'], options['central']))
    if (parents.ndim != 3 or parents.shape[0] != 4 or not parents.shape[1]
            or parents.dtype != np.uint8 or goal.shape != (parents.shape[2],)
            or goal.dtype != np.uint8 or counts.shape != (4,)
            or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0) or np.any(counts > parents.shape[1])
            or sum(map(int, counts)) != 1):
        raise ValueError('reflection requires exactly one valid initial frontier state')
    width = parents.shape[2]
    if (generators.ndim != 2 or not len(generators) or generators.shape[1] != width
            or generators.dtype != np.int32):
        raise ValueError('reflection requires int32 source-index generators')
    expected = np.arange(width, dtype=np.int32)
    if any(not np.array_equal(np.sort(row), expected) for row in generators):
        raise ValueError('reflection generators must be permutations')
    index = {}
    for move, row in enumerate(generators):
        index.setdefault(tuple(map(int, row)), move)
    inverses = []
    for row in generators:
        key = tuple(map(int, np.argsort(row)))
        if key not in index:
            raise ValueError('reflection requires inverse-closed generators')
        inverses.append(index[key])
    rank = next(i for i, n in enumerate(counts) if n)
    if not np.array_equal(np.sort(parents[rank, 0]), np.sort(goal)):
        raise ValueError('reflection start multiset must match the goal')
    return parents, counts, generators, goal, rank, tuple(inverses)


def _replay(start, path, generators):
    state = np.array(start, copy=True)
    for move in path:
        if type(move) is not int or not 0 <= move < len(generators):
            raise ValueError('reflection path contains an invalid move')
        state = state[generators[move]]
    return state


def _solutions(result):
    return result.solutions or ((result.solution,) if result.solution is not None else ())


def _summary(orientation, result):
    return BeamReflectionRun(orientation, result.status, result.depth, tuple(result.counts),
                             len(_solutions(result)), result.collection_status,
                             result.solved_overflow_ranks, result.solved_attempted_counts)


def search_with_reflection(search, options, *, reflect_mode='off', reflection_source=None):
    """Run original/reflected searches and return paths valid for the original.

    The returned result's depth/counts/published frontier belong to the last
    (reflected) search; `reflection_runs` records both searches separately.
    A nontrivial stabilizer may invalidate an inverted reflected path even when
    it reaches the transformed goal; in that case fail closed as the donor does.
    """
    if reflect_mode not in ('off', 'after_original', 'only'):
        raise ValueError('reflect_mode must be off, after_original or only')
    options = dict(options)
    if reflect_mode == 'off':
        return search(**options)
    parents, _, generators, goal, rank, inverses = _setup(options)
    start = parents[rank, 0].copy()

    def validate_source(source):
        try:
            source = tuple(source)
        except TypeError:
            raise ValueError('reflection_source must be a sequence of moves') from None
        if not np.array_equal(_replay(start, source, generators), goal):
            raise ValueError('reflection_source does not solve the original puzzle')
        return source

    if reflection_source is not None:
        reflection_source = validate_source(reflection_source)
    elif reflect_mode == 'only':
        raise ValueError('reflect_mode=only requires a reflection_source')

    original = search(**options) if reflect_mode == 'after_original' else None
    if reflection_source is None and original is not None and original.solution is not None:
        reflection_source = validate_source(original.solution.moves)
    if reflection_source is None:
        return original

    unique = {}
    runs = []
    if original is not None:
        runs.append(_summary('original', original))
        for item in _solutions(original):
            if ((item.origin_rank, item.origin_parent) != (rank, 0)
                    or not np.array_equal(_replay(start, item.moves, generators), goal)):
                raise ValueError('original solution does not replay in original frame')
            unique[tuple(item.moves)] = replace(item, final_orientation='original',
                                                searched_moves=None, reflection_source=None)
        # The already-replayed paths and summary are sufficient; do not retain
        # the first run's potentially large published frontier during the second.
        original = None

    reflected_parents = parents.copy()
    reflected_parents[rank, 0] = _replay(goal, reflection_source, generators)
    reflected = search(**dict(options, parents=reflected_parents))
    runs.append(_summary('reflected', reflected))
    for item in _solutions(reflected):
        path = tuple(item.moves)
        if ((item.origin_rank, item.origin_parent) != (rank, 0)
                or not np.array_equal(_replay(reflected_parents[rank, 0], path, generators), goal)):
            raise ValueError('reflected search returned an invalid path')
        converted = tuple(inverses[move] for move in reversed(path))
        if not np.array_equal(_replay(start, converted, generators), goal):
            raise ValueError('reflected solution does not replay in original frame')
        unique[converted] = BeamSolution(converted, rank, 0, 'reflected', path, reflection_source)
    best = min(unique.values(), key=lambda item: len(item.moves), default=None)
    return replace(reflected, status='solved' if best is not None else reflected.status,
                   solution=best, solutions=tuple(unique.values()), reflect_mode=reflect_mode,
                   reflection_runs=tuple(runs))
