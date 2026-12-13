"""Large four-v5e synthetic Transformer+ResMLP search with an exact oracle.

The graph and both exported models are synthetic, with deliberately simple
weights. This is not trained Cube555 quality or native FP16 parity evidence.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'validation'))
from cube555_stress_model import transformer_source_parameters
from tpu_v5e4_cube555_mlp_search import PORTABLE as MLP_PORTABLE, fixture as mlp_fixture
from tpu_v5e4_wide_search import reconstruct
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.cube555_artifacts import load_portable_cube555
from tpu_beam_search.cube555_ensemble import Cube555EnsembleWeights, cube555_ensemble_logits
from tpu_beam_search.cube555_transformer import cube555_transformer_from_state_dict
from tpu_beam_search.cube555_transformer_artifacts import load_portable_cube555_transformer
from tpu_beam_search.native_artifacts import make_zobrist_words
from tpu_beam_search.stream1_reference import quantize_score

TRANSFORMER_PORTABLE = ROOT/'validation/fixtures/cube555_native_transformer_stress'


def expected_ensemble_keys(mlp_keys):
    """Both members have exact binary scores; integer division rounds ties to even."""
    numerator = np.asarray(mlp_keys, np.uint32) + np.uint32(854) + np.arange(30, dtype=np.uint32)
    quotient = numerator // 2
    return quotient + ((numerator & 1) & (quotient & 1))


def fixture(parents_per_rank=4096, beam=16384):
    _, parents, generators, goal, mlp, graph, mlp_hashes, children, mlp_keys, _ = mlp_fixture(
        parents_per_rank, beam)
    architecture, transformer, provenance = load_portable_cube555_transformer(TRANSFORMER_PORTABLE)
    if (provenance['graph_hash'] != graph['graph_hash']
            or provenance['move_names'] != [f'move{move:02d}' for move in range(30)]):
        raise AssertionError('Transformer artifact graph does not match the search fixture')
    layout = json.loads((TRANSFORMER_PORTABLE/'layout.json').read_text(encoding='utf-8'))
    expected_arch, expected_weights = cube555_transformer_from_state_dict(
        transformer_source_parameters(), layout, heads=2)
    if architecture != expected_arch or transformer.heads != expected_weights.heads:
        raise AssertionError('Transformer artifact geometry differs from its source fixture')
    for expected, actual in zip(jax.tree.leaves(expected_weights), jax.tree.leaves(transformer)):
        np.testing.assert_array_equal(expected, actual)
    weights = Cube555EnsembleWeights((transformer, mlp), (.5, .5))
    keys = expected_ensemble_keys(mlp_keys)
    return architecture, parents, generators, goal, weights, provenance, mlp_hashes, children, keys, np.sort(keys.reshape(-1))[:beam]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parents-per-rank', type=int, default=4096)
    parser.add_argument('--beam', type=int, default=16384)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh result path')
    report = {'status': 'initializing'}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        temporary.replace(args.output)

    save()
    try:
        architecture, parents, generators, goal, weights, provenance, hashes, children, keys, expected = fixture(
            args.parents_per_rank, args.beam)
        tracked = sorted((ROOT/'src').rglob('*.py')) + [Path(__file__).resolve(),
            ROOT/'validation/cube555_stress_model.py', ROOT/'validation/tpu_v5e4_wide_search.py',
            ROOT/'validation/tpu_v5e4_wide_state_search.py', ROOT/'validation/tpu_v5e4_cube555_mlp_search.py',
            *(MLP_PORTABLE/name for name in ('manifest.json', 'parameters.npz')),
            *(TRANSFORMER_PORTABLE/name for name in ('manifest.json', 'parameters.npz', 'layout.json'))]
        _, _, mlp_provenance = load_portable_cube555(MLP_PORTABLE)
        report.update(status='prepared', scope='synthetic Transformer and ResMLP, random graph; not trained Cube555',
            state_len=150, storage_len=256, num_classes=150, move_count=30,
            parents_per_rank=args.parents_per_rank, candidate_slots=120*args.parents_per_rank,
            unique_candidate_states=len(children), beam=args.beam, inference_batch=128, parent_batch=4,
            bank_capacity=16384, resident_shards_per_rank=2,
            model_type='cube555_transformer_resmlp_ensemble', trained=False,
            coefficients=list(weights.coefficients), artifact_families=['cube555_transformer', 'cube555_mlp'],
            graph_hash=provenance['graph_hash'], graph_hash_verified=True,
            transformer_source_sha256=provenance['source_files'], transformer_artifact_sha256=provenance['files'],
            mlp_source_sha256=mlp_provenance['source_files'], mlp_artifact_sha256=mlp_provenance['files'],
            mlp_parameter_sha256=hashes, parents_sha256=sha256(parents.tobytes()).hexdigest(),
            generators_sha256=sha256(generators.tobytes()).hexdigest(), goal_sha256=sha256(goal.tobytes()).hexdigest(),
            expected_scores_sha256=sha256(expected.tobytes()).hexdigest(),
            source_sha256={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in tracked})
        save()
        if args.prepare_only:
            return
        devices = tuple(jax.local_devices(backend='tpu'))
        if (len(devices) != 4 or len(set(devices)) != 4 or jax.process_count() != 1
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct local v5e chips')
        report.update(status='running', runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]})
        save()
        started = time.perf_counter()
        run = jax.jit(lambda x: quantize_score(cube555_ensemble_logits(x, weights, architecture),
                                                SCORE_SCALE=1024, SCORE_MAX_Q=300))
        observed = np.asarray(run(jnp.asarray(parents[0, :128])).block_until_ready())
        np.testing.assert_array_equal(observed, keys[0, :128])
        report['physical_probe_values_exact'] = int(observed.size)
        save()
        result = search_model_frontiers(parents=parents, counts=np.full(4, args.parents_per_rank, np.uint32),
            generators=generators, central=goal, zobrist=make_zobrist_words(150, 150, seed=20261130),
            weights=weights, architecture=architecture, beam_width=args.beam, max_depth=1, parent_batch=4,
            inference_batch=128, bank_capacity=16384, resident_shards=2, devices=devices)
        if result.status != 'depth_limit' or result.depth != 1 or sum(result.counts) != args.beam:
            raise AssertionError('ensemble search did not publish the requested frontier')
        actual = jax.device_get(result.published.frontiers)
        selected, unique = [], set()
        for rank, count in enumerate(result.counts):
            for target in range(count):
                entry = result.published.history.read_entry(rank, 0, target)
                source, move = entry.route_packed >> 16, entry.route_packed & 255
                if source >= 4 or entry.parent_idx >= args.parents_per_rank or move >= 30:
                    raise AssertionError('history route outside ensemble fixture')
                state = reconstruct(result.published.history, rank=rank, target=target,
                    layer=0, initial=parents, generators=generators)
                np.testing.assert_array_equal(state, actual[rank][target])
                item = bytes(state)
                if item not in children:
                    raise AssertionError('published state is not an initial child')
                unique.add(item)
                selected.append(keys[source, entry.parent_idx, move])
        if len(unique) != args.beam:
            raise AssertionError('ensemble search published duplicate states')
        np.testing.assert_array_equal(np.sort(np.asarray(selected, np.uint32)), expected)
        report.update(status='passed', depth=result.depth, final_counts=list(result.counts),
            fully_replayed_final_rows=len(selected), unique_final_states=len(unique),
            top_score_mismatches=0, seconds_with_compile=time.perf_counter()-started)
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({key: value for key, value in report.items() if key != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
