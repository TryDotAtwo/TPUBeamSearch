"""Run the pinned native Hamming exporter and compare CPU scores and graph hashes."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_model_depth import prepare_model_score_batches
from tpu_beam_search.native_artifacts import load_native_export, load_puzzle_graph

COMMIT = 'c6d2d92b1f6c60ef75f0103e28271495be4c4c0c'
PREFIX = 'integrations/cayleypy_native/multigpubeamsearch/'


def load_pinned(upstream, name):
    path = PREFIX + name + '.py'
    source = subprocess.check_output(['git', '-C', str(upstream), 'show', f'{COMMIT}:{path}'])
    blob = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', f'{COMMIT}:{path}'],
                                   text=True).strip()
    package = '_pinned_native_hamming'
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = []
        sys.modules[package] = module
        errors = ModuleType(package + '.errors')
        errors.NativeUnavailable = type('NativeUnavailable', (Exception,), {})
        sys.modules[errors.__name__] = errors
    module = ModuleType(package + '.' + name)
    sys.modules[module.__name__] = module
    exec(compile(source, f'{COMMIT}:{path}', 'exec'), module.__dict__)
    return module, {'git_blob': blob, 'sha256': sha256(source).hexdigest()}


def run_case(output, name, center, count, contracts, exporter):
    folder = output / name
    folder.mkdir()
    size = len(center)
    swap = [1, 0, *range(2, size)]
    cycle = [*range(1, size), 0]
    definition = SimpleNamespace(state_size=size, central_state=center,
        generators_permutations=(swap, cycle), generator_names=('swap', 'cycle'),
        is_permutation_group=lambda: True)
    contract = contracts.GraphContract.from_graph(SimpleNamespace(definition=definition), center)
    weight_path = exporter.write_hamming_artifact(contract, folder)
    graph_path = folder / 'puzzle.json'
    graph_path.write_text(json.dumps(contract.to_puzzle_info()), encoding='utf-8')
    arch, weights, provenance = load_native_export(weight_path)
    graph = load_puzzle_graph(graph_path, classes=arch.NUM_CLASSES)
    if graph.graph_hash != provenance['graph_hash'] or graph.graph_hash != contract.graph_hash:
        raise AssertionError('source-pinned graph fingerprint mismatch')
    arch = replace(arch, MOVE_COUNT=len(graph.generators))
    rng = np.random.default_rng(20261126 + size)
    unique = set()
    while len(unique) < count:
        unique.add(tuple(map(int, rng.permutation(center))))
    parents = np.zeros((count, arch.STATE_STORAGE_LEN), np.uint8)
    parents[:, :size] = np.asarray(sorted(unique), np.uint8)
    models = jax.tree.map(jnp.asarray, weights)
    gens = jnp.asarray(graph.generators)
    score = jax.jit(lambda x: prepare_model_score_batches(
        x, models, arch, parent_batch=16, generators=gens, backend='reference'))
    got = np.asarray(score(jnp.asarray(parents)).block_until_ready())[:, 0, :32].reshape(-1)
    children = np.take_along_axis(parents[:, None, :], graph.generators[None, :, :], axis=2)
    expected = ((children[:, :, :size] != graph.central[None, None, :size]).sum(axis=2) + 3) * 1024
    expected = expected.astype(np.uint32).reshape(-1)
    np.testing.assert_array_equal(got, expected)
    return {'parents': count, 'scores': int(got.size), 'exact_matches': int((got == expected).sum()),
        'graph_hash': graph.graph_hash, 'parents_sha256': sha256(parents.tobytes()).hexdigest(),
        'score_keys_sha256': sha256(got.tobytes()).hexdigest(), 'artifact_files': provenance['files']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wide-only', action='store_true',
                        help='validate 150-position distinct and repeated-label states')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    contracts, contract_source = load_pinned(args.upstream, 'contracts')
    hamming, hamming_source = load_pinned(args.upstream, 'hamming')
    cases = ({
        'wide_distinct': run_case(args.output, 'wide_distinct', list(range(150)), 1024, contracts, hamming),
        'wide_repeated': run_case(args.output, 'wide_repeated', [i // 25 for i in range(150)],
                                  1024, contracts, hamming),
    } if args.wide_only else {
        'distinct': run_case(args.output, 'distinct', list(range(16)), 4096, contracts, hamming),
        'repeated': run_case(args.output, 'repeated', [i // 2 for i in range(12)], 4096, contracts, hamming),
    })
    report = {'status': 'passed', 'scope': 'pinned native exporter and JAX CPU; no physical TPU',
        'commit': COMMIT, 'contract_source': contract_source, 'hamming_source': hamming_source,
        'jax_version': jax.__version__, 'cases': cases,
        'validator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'loader_sha256': sha256((ROOT / 'src/tpu_beam_search/native_artifacts.py').read_bytes()).hexdigest(),
        'model_depth_sha256': sha256((ROOT / 'src/tpu_beam_search/beam_model_depth.py').read_bytes()).hexdigest()}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({name: {key: value for key, value in case.items() if key != 'artifact_files'}
                      for name, case in cases.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
