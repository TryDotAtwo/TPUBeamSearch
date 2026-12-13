"""Large four-chip synthetic Cube555 ResMLP search with exact score oracle.

This exercises 150-position/30-move geometry and the ResMLPQ dataflow; it is
not the real Cube555 graph, a trained model, or Transformer/ensemble coverage.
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
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from tpu_v5e4_wide_search import reconstruct
from tpu_v5e4_wide_state_search import fixture as wide_fixture
from cube555_stress_model import POSITIONS, source_parameters
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.cube555_artifacts import load_portable_cube555
from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict, cube555_mlp_logits
from tpu_beam_search.native_artifacts import make_zobrist_words
from tpu_beam_search.stream1_reference import quantize_score

PORTABLE = ROOT / 'validation/fixtures/cube555_native_stress'


def model_fixture():
    """Build an input/residual/readout graph with exactly predictable scores."""
    state = source_parameters()
    arch, weights = cube555_mlp_from_state_dict(state)
    hashes = {name: sha256(value.tobytes()).hexdigest() for name, value in sorted(state.items())}
    return arch, weights, hashes


def expected_score_keys(parents):
    """LN maps each complementary +/-0.5 pair to +/-1 after BF16 rounding."""
    bits = np.asarray(parents)[..., POSITIONS] % 2
    contributions = np.zeros(bits.shape[:-1], np.uint32)
    for index in range(len(POSITIONS)):
        contributions += np.where(bits[..., index] == 1, 1 << (2*index), 1 << (2*index+1)).astype(np.uint32)
    return 1024 + contributions[..., None] + np.arange(30, dtype=np.uint32)


def fixture(parents_per_rank=4096, beam=16384):
    _, parents, generators, goal, _, provenance, children, _ = wide_fixture(parents_per_rank, beam)
    reference_arch, reference_weights, model_hashes = model_fixture()
    arch, weights, model = load_portable_cube555(PORTABLE)
    if (arch != reference_arch or model['graph_hash'] != provenance['graph_hash']
            or model['move_names'] != [f'move{move:02d}' for move in range(30)]):
        raise AssertionError('portable model graph or geometry differs from the stress fixture')
    for expected_weight, observed_weight in zip(jax.tree.leaves(reference_weights), jax.tree.leaves(weights)):
        np.testing.assert_array_equal(observed_weight, expected_weight)
    keys = expected_score_keys(parents)
    expected = np.sort(keys.reshape(-1))[:beam]
    return arch, parents, generators, goal, weights, provenance, model_hashes, children, keys, expected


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
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.output)

    save()
    try:
        arch, parents, generators, goal, weights, provenance, model_hashes, children, keys, expected = fixture(
            args.parents_per_rank, args.beam)
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve(),
            ROOT / 'validation/tpu_v5e4_wide_search.py', ROOT / 'validation/tpu_v5e4_wide_state_search.py',
            ROOT / 'validation/cube555_stress_model.py', PORTABLE/'manifest.json', PORTABLE/'parameters.npz']
        _, _, portable = load_portable_cube555(PORTABLE)
        report.update(status='prepared', scope='synthetic ResMLPQ model and random graph; not trained Cube555',
            state_len=150, storage_len=256, num_classes=150, move_count=30,
            parents_per_rank=args.parents_per_rank, candidate_slots=120 * args.parents_per_rank,
            unique_candidate_states=len(children), beam=args.beam, inference_batch=128,
            parent_batch=4, bank_capacity=16384, model_type='cube555_resmlpq', trained=False,
            graph_hash=provenance['graph_hash'], graph_hash_verified=True, model_source_dtype='fp32',
            model_conversion='fp32_to_fp16_to_bfloat16',
            model_artifact_family='upstream_native_to_portable', model_artifact_sha256=portable['files'],
            model_upstream_sha256=portable['source_files'],
            model_parameter_sha256=model_hashes, parents_sha256=sha256(parents.tobytes()).hexdigest(),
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
        sample = parents[0, :128]
        run = jax.jit(lambda x: quantize_score(cube555_mlp_logits(x, weights, arch),
                                                SCORE_SCALE=1024, SCORE_MAX_Q=300.0))
        observed = np.asarray(run(jnp.asarray(sample)).block_until_ready())
        np.testing.assert_array_equal(observed, keys[0, :len(sample)])
        report['physical_probe_values_exact'] = int(observed.size)
        save()
        result = search_model_frontiers(parents=parents, counts=np.full(4, args.parents_per_rank, np.uint32),
            generators=generators, central=goal, zobrist=make_zobrist_words(150, 150, seed=20261130),
            weights=weights, architecture=arch, beam_width=args.beam, max_depth=1, parent_batch=4,
            inference_batch=128, bank_capacity=16384, devices=devices)
        if result.status != 'depth_limit' or result.depth != 1 or sum(result.counts) != args.beam:
            raise AssertionError('search did not publish the requested frontier')
        actual = jax.device_get(result.published.frontiers)
        selected, unique = [], set()
        for rank, count in enumerate(result.counts):
            for target in range(count):
                entry = result.published.history.read_entry(rank, 0, target)
                source, move = entry.route_packed >> 16, entry.route_packed & 255
                if source >= 4 or entry.parent_idx >= args.parents_per_rank or move >= 30:
                    raise AssertionError('history route outside fixture')
                state = reconstruct(result.published.history, rank=rank, target=target,
                    layer=0, initial=parents, generators=generators)
                np.testing.assert_array_equal(state, actual[rank][target])
                item = bytes(state)
                if item not in children:
                    raise AssertionError('published state is not an initial child')
                unique.add(item)
                selected.append(keys[source, entry.parent_idx, move])
        if len(unique) != args.beam:
            raise AssertionError('published states are not unique')
        np.testing.assert_array_equal(np.sort(np.asarray(selected, np.uint32)), expected)
        report.update(status='passed', depth=result.depth, final_counts=list(result.counts),
            fully_replayed_final_rows=len(selected), unique_final_states=len(unique),
            top_score_mismatches=0, seconds_with_compile=time.perf_counter() - started)
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
