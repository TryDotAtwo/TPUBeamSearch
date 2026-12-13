"""Compare reflection orchestration with the exact pinned CUDA adapter source.

This is a host semantic check with scripted search results, not a TPU run.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

from tpu_beam_search.beam_reflection import search_with_reflection
from tpu_beam_search.beam_search_api import BeamSearchResult, BeamSolution


ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'c6d2d92b1f6c60ef75f0103e28271495be4c4c0c'
REFERENCE_DIR = 'integrations/cayleypy_native/multigpubeamsearch'
GENERATORS = ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


@dataclass(frozen=True)
class ReferenceResult:
    path_found: bool
    path_length: int
    path: list | None
    solutions: tuple
    native_metadata: dict


def load_reference(upstream):
    package_name = '_frozen_multigpu_reference'
    package = ModuleType(package_name)
    package.__path__ = []
    sys.modules[package_name] = package
    receipts = {}
    for short in ('errors', 'contracts', 'reflection'):
        name = f'{REFERENCE_DIR}/{short}.py'
        content = subprocess.check_output(['git', '-C', str(upstream), 'show', f'{COMMIT}:{name}'])
        blob = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', f'{COMMIT}:{name}'],
                                       text=True).strip()
        module = ModuleType(f'{package_name}.{short}')
        module.__file__ = f'{COMMIT}:{name}'
        module.__package__ = package_name
        sys.modules[module.__name__] = module
        exec(compile(content, module.__file__, 'exec'), module.__dict__)
        receipts[name] = {'git_blob': blob, 'sha256': sha256(content).hexdigest()}
    return sys.modules[f'{package_name}.reflection'].reflected_search, receipts


def replay(state, path):
    for move in path:
        state = tuple(state[index] for index in GENERATORS[move])
    return state


def paths(start, goal, max_depth):
    return [path for depth in range(max_depth + 1)
            for path in product(range(len(GENERATORS)), repeat=depth)
            if replay(start, path) == goal]


def reference_result(path):
    return ReferenceResult(True, len(path), list(path), (path,),
                           {'collected_solutions': [{'path': list(path)}]})


def port_result(path):
    solution = BeamSolution(path, 2, 0)
    return BeamSearchResult('solved', 1, solution, (0, 0, 1, 0), None, (solution,))


def compare_one(reflect, goal, start, source, reflected_path, mode, explicit_source):
    definition = SimpleNamespace(is_permutation_group=lambda: True, state_size=3,
                                 central_state=list(goal), generators_permutations=GENERATORS,
                                 generator_names=[str(i) for i in range(len(GENERATORS))])
    graph = SimpleNamespace(definition=definition)
    reflected_start = replay(goal, source)
    expected_starts = ([start] if mode == 'after_original' else []) + [reflected_start]
    ref_starts = []
    def ref_search(kwargs):
        ref_starts.append(tuple(kwargs['start_state']))
        assert ref_starts[-1] == expected_starts[len(ref_starts) - 1]
        return reference_result(source if len(ref_starts) == 1 and mode == 'after_original'
                                else reflected_path)
    ref_options = dict(start_state=list(start), return_path=True, reflect_mode=mode)
    if explicit_source:
        ref_options['reflection_source'] = source
    try:
        reference = reflect(ref_search, graph, ref_options, 'native')
        ref_error = False
    except ValueError as exc:
        assert 'reflected solution does not replay' in str(exc), str(exc)
        ref_error = True

    padded_generators = np.tile(np.arange(128, dtype=np.int32), (len(GENERATORS), 1))
    padded_generators[:, :3] = GENERATORS
    parents = np.zeros((4, 1, 128), np.uint8)
    parents[2, 0, :3] = start
    central = np.zeros(128, np.uint8)
    central[:3] = goal
    port_starts = []
    def port_search(**kwargs):
        port_starts.append(tuple(map(int, kwargs['parents'][2, 0, :3])))
        assert port_starts[-1] == expected_starts[len(port_starts) - 1]
        return port_result(source if len(port_starts) == 1 and mode == 'after_original'
                           else reflected_path)
    try:
        actual = search_with_reflection(port_search, dict(parents=parents,
            counts=np.array([0, 0, 1, 0], np.uint32), generators=padded_generators,
            central=central), reflect_mode=mode, reflection_source=source if explicit_source else None)
        port_error = False
    except ValueError as exc:
        assert 'reflected solution does not replay' in str(exc), str(exc)
        port_error = True

    assert ref_error == port_error, (goal, start, source, reflected_path, mode)
    assert ref_starts == port_starts == expected_starts
    if not ref_error:
        assert actual.solution.moves == tuple(reference.path)
        assert tuple(item.moves for item in actual.solutions) == reference.solutions
        rows = []
        for item in actual.solutions:
            row = {'path': list(item.moves), 'final_orientation': item.final_orientation}
            if item.final_orientation == 'reflected':
                row.update(searched_path=list(item.searched_moves),
                           reflected_source_path=list(item.reflection_source))
            rows.append(row)
        assert rows == reference.native_metadata['collected_solutions']
    return ref_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh receipt')
    reflect, sources = load_reference(args.upstream)
    counts = Counter()
    for goal in ((0, 1, 2), (0, 0, 1), (0, 1, 1)):
        for start in sorted(set(permutations(goal))):
            reflected_paths = {state: paths(state, goal, 3)
                               for state in set(permutations(goal))}
            for source in paths(start, goal, 2):
                for path in reflected_paths[replay(goal, source)]:
                    for mode, explicit in (('only', True), ('after_original', True),
                                           ('after_original', False)):
                        rejected = compare_one(reflect, goal, start, source, path, mode, explicit)
                        counts['cases'] += 1
                        counts['rejected_stabilizer' if rejected else 'accepted'] += 1
                        counts['distinct' if len(set(goal)) == 3 else 'repeated'] += 1
                        counts[mode + ('_explicit' if explicit else '_derived')] += 1
    report = {'status': 'passed', 'scope': 'host reflection orchestration with scripted search results; no TPU',
              'reference_commit': COMMIT, 'reference_sources': sources,
              'port_sha256': sha256((ROOT / 'src/tpu_beam_search/beam_reflection.py').read_bytes()).hexdigest(),
              'validator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'coverage': dict(counts), 'max_source_length': 2, 'max_reflected_length': 3}
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
