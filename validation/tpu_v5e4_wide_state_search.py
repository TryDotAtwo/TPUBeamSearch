"""Large synthetic 150-position, 30-move Hamming search on four v5e chips.

This is a geometry and search-semantics stress case, not a Cube555 trained
Transformer/ResMLP model or a real Cube555 move graph.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from tpu_v5e4_wide_search import reconstruct
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.native_artifacts import load_native_export, load_puzzle_graph, make_zobrist_words


def fixture(parents_per_rank=4096, beam=16384):
    if (type(parents_per_rank) is not int or parents_per_rank <= 0 or parents_per_rank % 4
            or type(beam) is not int or not 1 <= beam <= 4 * parents_per_rank):
        raise ValueError('beam must fit the four rank frontiers, aligned to four parents')
    state_len, classes, moves, width = 150, 150, 30, 256
    goal = np.zeros(width, np.uint8)
    goal[:state_len] = np.arange(state_len, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(width, dtype=np.int32), (moves, width)).copy()
    rng = np.random.default_rng(20261129)
    for move in range(moves):
        generators[move, :state_len] = rng.permutation(state_len)
    parents = np.zeros((4, parents_per_rank, width), np.uint8)
    for rank in range(4):
        for index in range(parents_per_rank):
            parents[rank, index, :state_len] = rng.permutation(state_len)
    candidate = np.take_along_axis(parents[:, :, None, :], generators[None, None, :, :], axis=3)
    children = {bytes(state) for state in candidate.reshape(-1, width)}
    if (len(children) != 4 * parents_per_rank * moves or bytes(goal) in children
            or np.any(np.all(parents == goal, axis=2))):
        raise AssertionError('fixture requires distinct, non-goal parents and children')
    scores = ((candidate[:, :, :, :state_len] != goal[:state_len]).sum(axis=3) + 3) * 1024
    expected = np.sort(scores.astype(np.uint32).reshape(-1))[:beam]

    # The same unnormalized scalar construction used by MultiGPU's Hamming
    # exporter, independently checked against the pinned exporter on CPU.
    with tempfile.TemporaryDirectory(prefix='tpubeam-wide-hamming-') as temp:
        root = Path(temp)
        graph_path = root / 'puzzle.json'
        graph_path.write_text(json.dumps({'central_state': goal[:state_len].tolist(),
            'generators': {f'move{move:02d}': generators[move, :state_len].tolist()
                           for move in range(moves)}}), encoding='utf-8')
        graph = load_puzzle_graph(graph_path, classes=classes)
        manifest = dict(state_len=state_len, num_classes=classes, hidden1=8, hidden2=8,
            residual_count=1, output_dim=1, dtype='fp16', normalization='none',
            graph_hash=graph.graph_hash, heuristic='hamming', trained=False)
        (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        input_weight = np.zeros((state_len * classes, 8), dtype='<f2')
        input_weight[np.arange(state_len) * classes + goal[:state_len], 0] = -1
        hidden_weight = np.zeros((8, 8), dtype='<f2')
        hidden_weight[0, 0] = 1
        output_weight = np.zeros((8, 1), dtype='<f2')
        output_weight[0, 0] = 1
        arrays = {'input_weight_hxk': input_weight, 'input_bias': [state_len, 0, 0, 0, 0, 0, 0, 0],
            'hidden_weight_hxk': hidden_weight, 'hidden_bias': np.zeros(8),
            'residual0_fc1_weight_hxk': np.zeros((8, 8)), 'residual0_fc1_bias': np.zeros(8),
            'residual0_fc2_weight_hxk': np.zeros((8, 8)), 'residual0_fc2_bias': np.zeros(8),
            'output_weight_hxk': output_weight, 'output_bias': [0]}
        for name, values in arrays.items():
            np.asarray(values, dtype='<f2').tofile(root / (name + '.fp16'))
        arch, weights, provenance = load_native_export(root)
        if provenance['graph_hash'] != graph.graph_hash:
            raise AssertionError('Hamming graph binding mismatch')
        arch = replace(arch, MOVE_COUNT=moves)
    return arch, parents, generators, goal, weights, provenance, children, expected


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
        arch, parents, generators, goal, weights, provenance, children, expected = fixture(
            args.parents_per_rank, args.beam)
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve(),
            ROOT / 'validation/tpu_v5e4_wide_search.py']
        report.update(status='prepared', scope='synthetic Hamming; not Cube555 trained-model acceptance',
            state_len=150, storage_len=256, num_classes=150, move_count=30,
            parents_per_rank=args.parents_per_rank, candidate_slots=120 * args.parents_per_rank,
            unique_candidate_states=len(children), beam=args.beam, inference_batch=128,
            parent_batch=4, bank_capacity=16384, zobrist_seed=20261130,
            model_source_dtype=provenance['source_dtype'], model_normalization=provenance['normalization'],
            model_output_dim=int(weights.output.weight.shape[1]),
            graph_hash=provenance['graph_hash'], graph_hash_verified=True,
            model_files_sha256=provenance['files'], parents_sha256=sha256(parents.tobytes()).hexdigest(),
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
        result = search_model_frontiers(parents=parents, counts=np.full(4, args.parents_per_rank, np.uint32),
            generators=generators, central=goal, zobrist=make_zobrist_words(150, 150, seed=20261130),
            weights=weights, architecture=arch, beam_width=args.beam, max_depth=1, parent_batch=4,
            inference_batch=128, bank_capacity=16384, devices=devices,
            pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                                bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
        if result.status != 'depth_limit' or result.depth != 1 or sum(result.counts) != args.beam:
            raise AssertionError('search did not publish the requested frontier')
        actual = jax.device_get(result.published.frontiers)
        observed, unique = [], set()
        for rank, count in enumerate(result.counts):
            for target in range(count):
                state = reconstruct(result.published.history, rank=rank, target=target,
                    layer=0, initial=parents, generators=generators)
                np.testing.assert_array_equal(state, actual[rank][target])
                item = bytes(state)
                if item not in children:
                    raise AssertionError('published state is not an initial child')
                unique.add(item)
                observed.append((int(np.count_nonzero(state[:150] != goal[:150])) + 3) * 1024)
        if len(unique) != args.beam:
            raise AssertionError('published states are not unique')
        np.testing.assert_array_equal(np.sort(np.asarray(observed, np.uint32)), expected)
        report.update(status='passed', depth=result.depth, final_counts=list(result.counts),
            fully_replayed_final_rows=len(observed), unique_final_states=len(unique),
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
