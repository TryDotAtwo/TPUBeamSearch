"""Check every score of the planned large native-Hamming TPU fixture on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from tpu_v5e4_hamming_search import fixture
from tpu_beam_search.beam_model_depth import prepare_model_score_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh result path')
    reference = json.loads(args.reference_report.read_text(encoding='utf-8'))
    if reference.get('status') != 'passed':
        raise ValueError('the source-pinned exporter reference must have passed')
    arch, parents, generators, goal, weights, provenance, children, expected = fixture()
    native = reference['cases']['distinct']
    if native['artifact_files'] != provenance['files'] or native['graph_hash'] != provenance['graph_hash']:
        raise AssertionError('planned TPU artifact differs from the pinned native exporter')
    values = jax.tree.map(jnp.asarray, weights)
    gens = jnp.asarray(generators)
    score = jax.jit(lambda x: prepare_model_score_batches(
        x, values, arch, parent_batch=16, generators=gens, backend='reference'))
    actual = np.asarray(score(jnp.asarray(parents.reshape(-1, 128))).block_until_ready())
    actual = actual[:, 0, :32].reshape(-1)
    children_array = np.take_along_axis(parents[:, :, None, :], generators[None, None, :, :], axis=3)
    oracle = (((children_array[:, :, :, :16] != goal[:16]).sum(axis=3) + 3) * 1024).astype(np.uint32).reshape(-1)
    np.testing.assert_array_equal(actual, oracle)
    np.testing.assert_array_equal(np.sort(actual)[:len(expected)], expected)
    report = {'status': 'passed', 'scope': 'large fixture and pinned native artifact, JAX CPU only',
        'candidate_slots': len(children), 'scores': len(actual), 'exact_matches': int((actual == oracle).sum()),
        'selected_scores': len(expected), 'graph_hash': provenance['graph_hash'],
        'artifact_files_match_pinned_exporter': True, 'scores_sha256': sha256(actual.tobytes()).hexdigest(),
        'reference_report_sha256': sha256(args.reference_report.read_bytes()).hexdigest(),
        'fixture_sha256': sha256((ROOT / 'validation/tpu_v5e4_hamming_search.py').read_bytes()).hexdigest(),
        'validator_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
