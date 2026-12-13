"""Measure trained Megaminx score drift on four physical v5e chips.

This is an inference comparison, not a beam-search or solution-quality test.
The abstract mode lowers the full shapes but does not execute TPU code.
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
import ml_dtypes
import numpy as np
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, NamedSharding, PartitionSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from tpu_beam_search.stream1_architecture import DenseWeights, ResidualWeights, Stream1Architecture, Stream1Weights
from tpu_beam_search.stream1_cutlass_bf16 import stream1_cutlass_bf16_logits
from tpu_beam_search.stream1_reference import quantize_score
from compare_native_megaminx_scores import metrics
from cpu_native_precision_drift import read_bundle


ARCH = Stream1Architecture(STATE_LEN=120, STATE_STORAGE_LEN=128, NUM_CLASSES=120,
    HIDDEN1=2048, HIDDEN2=1024, RESIDUAL_COUNT=3, MOVE_COUNT=24)
TILES = dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
             bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def structure(array):
    dense = lambda layer: DenseWeights(array(layer[0]), array(layer[1]))
    inp, hidden, blocks, output = WEIGHT_SHAPES
    return Stream1Weights(dense(inp), dense(hidden),
        tuple(ResidualWeights(dense(first), dense(second)) for first, second in blocks), dense(output))


WEIGHT_SHAPES = (((14400, 2048), (2048,)), ((2048, 1024), (1024,)),
                 tuple((((1024, 1024), (1024,)), ((1024, 1024), (1024,))) for _ in range(3)),
                 ((1024, 24), (24,)))


def build_call(mesh, weight_structure, *, interpret=False):
    part = PartitionSpec('core')
    weights_spec = jax.tree.map(lambda _: PartitionSpec(), weight_structure)
    def local(parents, weights):
        logits = stream1_cutlass_bf16_logits(parents[0], weights, ARCH, backend='pallas',
                                             interpret=interpret, **TILES)
        keys = quantize_score(logits.astype(jnp.float32), SCORE_SCALE=1024, SCORE_MAX_Q=300)
        return logits[None], keys[None]
    return jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, weights_spec),
                                 out_specs=(part, part), check_vma=False))


def abstract_lower(output):
    output.mkdir(parents=True, exist_ok=False)
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    with jax.sharding.use_abstract_mesh(mesh):
        weight_struct = structure(lambda shape: jax.ShapeDtypeStruct(shape, jnp.bfloat16,
            sharding=NamedSharding(mesh, PartitionSpec())))
        parents = jax.ShapeDtypeStruct((4, 1024, 128), jnp.uint8, sharding=NamedSharding(mesh, part))
        ir = build_call(mesh, weight_struct).trace(parents, weight_struct).lower(
            lowering_platforms=('tpu',)).as_text()
    (output / 'wide-precision.mlir').write_text(ir, encoding='utf-8')
    result = {'status': 'lowered', 'scope': 'abstract four-v5e lowering; no hardware compilation or execution',
              'parents': 4096, 'candidates': 98304,
              'ir_sha256': sha256(ir.encode()).hexdigest(), 'validator_sha256': digest(Path(__file__))}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


def physical(args):
    if any(p.exists() for p in (args.output, args.output.with_suffix('.npz'), args.output.with_suffix('.tmp'))):
        raise FileExistsError('choose fresh result paths')
    if args.bundle is None or args.bundle_manifest is None or args.parents_dir is None:
        raise ValueError('physical mode needs bundle, bundle manifest and parents directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tracked = [*sorted((ROOT / 'src').rglob('*.py')), Path(__file__).resolve(),
               ROOT / 'validation/compare_native_megaminx_scores.py',
               ROOT / 'validation/cpu_native_precision_drift.py']
    report = {'status': 'initializing', 'scope': 'trained Megaminx score inference, not beam search',
              'source_sha256': {str(path.relative_to(ROOT)): digest(path) for path in tracked}}
    def save():
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(args.output)
    save()
    try:
        baseline = json.loads((args.parents_dir / 'report.json').read_text(encoding='utf-8'))
        parent_report = json.loads((args.parents_dir / 'parents.json').read_text(encoding='utf-8'))
        if (parent_report['parents'] != 4096
                or digest(args.bundle) != parent_report['source_bundle_sha256']
                or digest(args.bundle_manifest) != parent_report['source_manifest_sha256']
                or digest(args.parents_dir / 'parents.bin') != parent_report['parents_bin_sha256']
                or digest(args.parents_dir / 'parents.npz') != parent_report['parents_npz_sha256']
                or digest(args.parents_dir / 'scores.npz') != baseline['score_arrays_sha256']
                or digest(args.parents_dir / 'parents.json') != baseline['parent_report_sha256']
                or digest(args.parents_dir / 'baseline-256.json') != baseline['baseline_cuda_report_sha256']):
            raise ValueError('fixture digest mismatch')
        model, central, generators, layers = read_bundle(args.bundle, args.bundle_manifest)
        if tuple(model[k] for k in ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim')) != (120, 120, 2048, 1024, 3, 24):
            raise ValueError('unexpected model')
        dense = lambda layer: DenseWeights(*(np.asarray(x, dtype=ml_dtypes.bfloat16) for x in layer))
        inp, hidden, blocks, output = layers
        weights = Stream1Weights(dense(inp), dense(hidden),
            tuple(ResidualWeights(dense(first), dense(second)) for first, second in blocks), dense(output))
        parents = np.fromfile(args.parents_dir / 'parents.bin', np.uint8).reshape(4, 1024, 128)
        with np.load(args.parents_dir / 'parents.npz') as saved:
            flat = parents.reshape(-1, 128)
            if not np.array_equal(flat[:, :120], saved['states']) or np.any(flat[:, 120:]):
                raise ValueError('invalid parent bytes')
            paths, lengths = saved['scramble_moves'], saved['scramble_lengths']
            if paths.shape != (4096, 32) or lengths.shape != (4096,):
                raise ValueError('invalid path geometry')
            if len({row[:120].tobytes() for row in flat}) != 4096:
                raise ValueError('duplicate parents')
            for state, path, length in zip(flat, paths, lengths, strict=True):
                if (not 0 <= length <= 32 or np.any(path[:length] < 0)
                        or np.any(path[:length] >= 24) or np.any(path[length:] != -1)):
                    raise ValueError('invalid scramble')
                replay = central.copy()
                for move in path[:length]:
                    replay = replay[generators[int(move)]]
                if not np.array_equal(replay, state[:120]):
                    raise ValueError('parent scramble does not replay')
        with np.load(args.parents_dir / 'scores.npz') as saved:
            for stem in ('cuda_fp16', 'cuda_bf16', 'jax_bf16'):
                scores, keys = saved[stem + '_scores'], saved[stem + '_keys']
                if (scores.shape != (4096, 24) or keys.shape != (4096, 24)
                        or not np.isfinite(scores).all()
                        or not np.array_equal(np.rint(np.clip(scores, 0, 300) * 1024).astype(np.uint32), keys)):
                    raise ValueError('invalid baseline scores: ' + stem)
        if args.fixture_only:
            report.update(status='fixture_verified', scope='fixture and all parent replays only; no TPU execution',
                          parents=4096, candidates=98304,
                          fixture_parent_sha256=parent_report['parents_bin_sha256'],
                          fixture_model_sha256=parent_report['source_bundle_sha256'])
            return
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError(f'expected exactly four physical TPU v5e devices: {devices}')
        mesh = Mesh(np.asarray(devices), ('core',))
        replicated, part = NamedSharding(mesh, PartitionSpec()), NamedSharding(mesh, PartitionSpec('core'))
        report.update(status='running', parents=4096, candidates=98304,
            fixture_parent_sha256=parent_report['parents_bin_sha256'],
            fixture_model_sha256=parent_report['source_bundle_sha256'],
            baseline_report_sha256=digest(args.parents_dir / 'report.json'),
            runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
            validator_sha256=digest(Path(__file__)))
        save()
        mapped = build_call(mesh, weights)
        inputs = jax.device_put(parents, part), jax.tree.map(lambda x: jax.device_put(x, replicated), weights)
        start = time.perf_counter()
        logits, keys = jax.device_get(mapped(*inputs))
        seconds = time.perf_counter() - start
        logits, keys = np.asarray(logits).reshape(4096, 24), np.asarray(keys).reshape(4096, 24)
        if not np.isfinite(logits).all():
            raise ValueError('non-finite TPU score')
        expected_keys = np.rint(np.clip(logits, 0, 300) * 1024).astype(np.uint32)
        if not np.array_equal(keys, expected_keys):
            raise ValueError('TPU key differs from host quantization')
        with np.load(args.parents_dir / 'scores.npz') as saved:
            comparison = {name: metrics(saved[stem + '_scores'], logits, saved[stem + '_keys'], keys,
                                        (80, 1024, 4096, 16384))
                          for name, stem in [('native_cuda_fp16_vs_tpu_bf16', 'cuda_fp16'),
                                             ('native_cuda_bf16_vs_tpu_bf16', 'cuda_bf16'),
                                             ('jax_cpu_bf16_vs_tpu_bf16', 'jax_bf16')]}
        array_file = args.output.with_suffix('.npz')
        np.savez_compressed(array_file, logits=logits, keys=keys)
        report.update(status='measured', seconds_including_compile=seconds,
            scores_sha256=digest(array_file), comparisons=comparison,
            limitations=['BF16 rounded from exported FP16 weights',
                         'stable-index top-k before move filtering, deduplication and routing',
                         'does not validate search quality, solution replay or numerical identity'])
    except BaseException:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        save()
        print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--bundle-manifest', type=Path)
    parser.add_argument('--parents-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--abstract-only', action='store_true')
    parser.add_argument('--fixture-only', action='store_true')
    args = parser.parse_args()
    if args.abstract_only and args.fixture_only:
        raise ValueError('choose abstract or fixture mode')
    if args.abstract_only:
        abstract_lower(args.output)
    else:
        physical(args)


if __name__ == '__main__':
    main()
