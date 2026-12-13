"""Bounded TPU search on the local MultiGPU Megaminx graph and trained weights."""
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import jax
import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.stream1_architecture import (DenseWeights, ResidualWeights,
                                                  Stream1Architecture, Stream1Weights)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--bundle-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stress', action='store_true')
    parser.add_argument('--beam', type=int, default=80)
    parser.add_argument('--parent-capacity', type=int, default=32)
    parser.add_argument('--bank-capacity', type=int, default=512)
    parser.add_argument('--resident-shards', type=int, default=1)
    parser.add_argument('--inference-batch', type=int)
    parser.add_argument('--max-depth', type=int)
    parser.add_argument('--scramble-indices', help='comma-separated generator indices')
    args = parser.parse_args()
    report = {'status': 'initializing', 'bundle_sha256': args.bundle_sha256,
              'beam': args.beam, 'parent_capacity_per_rank': args.parent_capacity,
              'bank_capacity': args.bank_capacity, 'resident_shards_per_rank': args.resident_shards,
              'inference_batch': args.inference_batch}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(args.output)

    save()
    try:
        graph_file = args.input / 'puzzle_info.json'
        weights_path = args.input / 'weights'
        graph = json.loads(graph_file.read_text(encoding='utf-8'))
        manifest_file = weights_path / 'manifest.json'
        manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
        if (manifest['state_len'], manifest['num_classes'], manifest['output_dim'],
                manifest['dtype'], manifest['batchnorm']) != (120, 120, 24, 'fp16',
                                                               'folded into preceding linear weights'):
            raise ValueError('unexpected Megaminx weights')
        n, classes, h1, h2, moves, nrd = (manifest[k] for k in
            ('state_len', 'num_classes', 'hd1', 'hd2', 'output_dim', 'nrd'))
        arch = Stream1Architecture(STATE_LEN=n, STATE_STORAGE_LEN=128, NUM_CLASSES=classes,
            HIDDEN1=h1, HIDDEN2=h2, RESIDUAL_COUNT=nrd, MOVE_COUNT=moves)

        def raw(name, shape):
            values = np.fromfile(weights_path / (name + '.fp16'), dtype='<f2')
            if values.size != np.prod(shape):
                raise ValueError('invalid model file size: ' + name)
            return values.reshape(shape).astype(ml_dtypes.bfloat16)

        def dense(prefix, inputs, outputs):
            return DenseWeights(raw(prefix + '_weight_hxk', (inputs, outputs)),
                                raw(prefix + '_bias', (outputs,)))

        weights = Stream1Weights(dense('input', n * classes, h1), dense('hidden', h1, h2),
            tuple(ResidualWeights(dense(f'residual{i}_fc1', h2, h2),
                                  dense(f'residual{i}_fc2', h2, h2)) for i in range(nrd)),
            dense('output', h2, moves))
        generator_names = list(graph['generators'])
        generators = np.broadcast_to(np.arange(128, dtype=np.int32), (moves, 128)).copy()
        generators[:, :n] = np.asarray(list(graph['generators'].values()), np.int32)
        goal = np.zeros(128, np.uint8)
        goal[:n] = graph['central_state']
        if len(generator_names) != moves:
            raise ValueError('model and graph have different move counts')
        if args.scramble_indices is not None:
            try:
                scramble = tuple(int(value) for value in args.scramble_indices.split(','))
            except ValueError as exc:
                raise ValueError('scramble must contain comma-separated generator indices') from exc
            if len(scramble) < 2 or any(move < 0 or move >= moves for move in scramble):
                raise ValueError('scramble must contain at least two valid generator indices')
        else:
            scramble = (0, 4, 2, 8, 6, 10, 14, 20) if args.stress else (0, 4)
        initial = goal.copy()
        for move in scramble:
            initial = initial[generators[move]]
        if any(np.array_equal(initial[move], goal) for move in generators):
            raise ValueError('fixture must require at least two moves')
        if (args.beam <= 0 or args.parent_capacity <= 0 or args.parent_capacity % 4
                or args.beam > 4 * args.parent_capacity):
            raise ValueError('beam must fit four parent capacities divisible by parent batch 4')
        parents = np.zeros((4, args.parent_capacity, 128), np.uint8)
        parents[0, 0] = initial
        counts = np.array([1, 0, 0, 0], np.uint32)
        rng = np.random.default_rng(20261115)
        zobrist = rng.integers(0, 2**32, (4, 128 * classes), dtype=np.uint32)
        zobrist[:, n * classes:] = 0
        devices = jax.local_devices(backend='tpu')
        report.update(status='running', graph_sha256=sha256(graph_file.read_bytes()).hexdigest(),
            weights_manifest_sha256=sha256(manifest_file.read_bytes()).hexdigest(),
            weights_conversion='native exported FP16 -> BF16',
            graph={'state_len': n, 'classes': classes, 'moves': moves,
                   'generator_names': generator_names, 'scramble': [generator_names[i] for i in scramble]},
            model={'hidden1': h1, 'hidden2': h2, 'residual_blocks': nrd},
            runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
            source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in
                [Path(__file__).resolve(), ROOT / 'src/tpu_beam_search/beam_search_api.py',
                 ROOT / 'src/tpu_beam_search/beam_model_depth.py',
                 ROOT / 'src/tpu_beam_search/stream1_cutlass_bf16.py',
                 ROOT / 'src/tpu_beam_search/stream1_pallas.py',
                 ROOT / 'src/tpu_beam_search/beam_stream2.py']})
        save()
        # BF16 bias tiles smaller than their complete rank-one array must
        # contain at least 256 elements on Mosaic's 128x32b vector layout.
        tiles = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                     bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)
        begin = time.perf_counter()
        result = search_model_frontiers(parents=parents, counts=counts, generators=generators,
            central=goal, zobrist=zobrist, weights=weights, architecture=arch, beam_width=args.beam,
            max_depth=args.max_depth if args.max_depth is not None else (12 if args.stress else 2),
            parent_batch=4, bank_capacity=args.bank_capacity, resident_shards=args.resident_shards,
            inference_batch=args.inference_batch, devices=devices, pallas_options=tiles)
        report['seconds_with_compile'] = time.perf_counter() - begin
        if not args.stress and args.scramble_indices is None:
            assert result.status == 'solved' and result.depth == 2
        else:
            assert result.status in ('solved', 'depth_limit') and result.depth >= 2
        layer_counts = []
        for layer in range(result.depth):
            rank_counts = []
            for rank in range(4):
                count = 0
                while count < args.parent_capacity:
                    try:
                        result.published.history.read_entry(rank, layer, count)
                    except IndexError:
                        break
                    count += 1
                rank_counts.append(count)
            layer_counts.append(rank_counts)
        replay = False
        indices = []
        if result.solution:
            state = parents[result.solution.origin_rank, result.solution.origin_parent].copy()
            for move in result.solution.moves:
                state = state[generators[move]]
            np.testing.assert_array_equal(state, goal)
            replay = True
            indices = list(result.solution.moves)
        report.update(status='passed', search_status=result.status,
                      solution_moves=[generator_names[i] for i in indices],
                      solution_indices=indices, depth=result.depth,
                      final_counts=list(result.counts), layer_counts=layer_counts,
                      replay_verified=replay)
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
