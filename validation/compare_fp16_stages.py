"""Capture trained FP16 scorer stages on four devices and compare CUDA.

CPU mode is a local preflight with four logical CPU devices; only TPU mode
can establish a physical v5e result. Data is captured before search routing.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from cpu_native_precision_drift import read_bundle
from tpu_beam_search.fp16_rounding import round_fp16_to_float32
from tpu_beam_search.stream1_architecture import (DenseWeights, ResidualWeights,
                                                  Stream1Architecture, Stream1Weights)
from tpu_beam_search.stream1_fp16_precise import stream1_fp16_precise_logits


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def instrumented(states, weights, architecture):
    """Copy stage boundaries and verify final logits against the real scorer."""
    def relu(value):
        return jnp.where(value > jnp.float32(0), value, jnp.float32(0))

    def add_position(position, acc):
        row = position * architecture.NUM_CLASSES + states[:, position].astype(jnp.int32)
        return acc + weights.input.weight[row]

    def matrix(x, layer):
        return round_fp16_to_float32(jnp.matmul(
            x, layer.weight, precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32))

    value = jnp.broadcast_to(weights.input.bias, (states.shape[0], architecture.HIDDEN1))
    value = jax.lax.fori_loop(0, architecture.STATE_LEN, add_position, value)
    value = round_fp16_to_float32(relu(value))
    stages = [value]
    value = round_fp16_to_float32(relu(matrix(value, weights.hidden) + weights.hidden.bias))
    stages.append(value)
    for block in weights.residuals:
        branch = round_fp16_to_float32(relu(matrix(value, block.first) + block.first.bias))
        value = round_fp16_to_float32(relu((matrix(branch, block.second) + value) + block.second.bias))
        stages.append(value)
    logits = matrix(value, weights.output) + weights.output.bias
    return (*stages, logits, stream1_fp16_precise_logits(states, weights, architecture))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', choices=('cpu', 'tpu'), required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-manifest', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--cpu-reference', type=Path)
    parser.add_argument('--prior-tpu', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('choose a fresh output directory')
    if args.platform == 'tpu' and (args.cpu_reference is None or args.prior_tpu is None):
        raise ValueError('physical comparison requires saved CPU and prior TPU references')
    fixture_report = json.loads((args.fixture / 'stage-comparison.json').read_text())
    if digest(args.bundle) != fixture_report['input_sha256']['model']:
        raise ValueError('model bundle hash mismatch')
    if digest(args.fixture / 'parents-512.bin') != fixture_report['input_sha256']['parents']:
        raise ValueError('parent hash mismatch')
    model, _, _, layers = read_bundle(args.bundle, args.bundle_manifest)
    n, classes, h1, h2, blocks, moves = (model[key] for key in
        ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim'))
    if (n, classes, h1, h2, blocks, moves) != (120, 120, 2048, 1024, 3, 24):
        raise ValueError('unexpected model geometry')
    arch = Stream1Architecture(STATE_LEN=n, STATE_STORAGE_LEN=128, NUM_CLASSES=classes,
                               HIDDEN1=h1, HIDDEN2=h2, RESIDUAL_COUNT=blocks, MOVE_COUNT=moves)
    dense = lambda layer: DenseWeights(*(np.asarray(value, dtype=np.float32) for value in layer))
    inp, hidden, residuals, output = layers
    weights = Stream1Weights(dense(inp), dense(hidden),
        tuple(ResidualWeights(dense(first), dense(second)) for first, second in residuals), dense(output))
    parents = np.fromfile(args.fixture / 'parents-512.bin', np.uint8).reshape(4, 128, 128)
    names = ('input', 'hidden', 'residual0', 'residual1', 'residual2')
    native = {}
    for name in names:
        path = args.fixture / 'stages' / (name + '.bin')
        if digest(path) != fixture_report['cuda_output_sha256'][name]:
            raise ValueError('CUDA stage hash mismatch: ' + name)
        native[name] = np.fromfile(path, '<u2').reshape(512, h1 if name == 'input' else h2)
    devices = jax.local_devices(backend=args.platform)
    if len(devices) != 4 or (args.platform == 'tpu'
                             and any(device.device_kind != 'TPU v5 lite' for device in devices)):
        raise ValueError('expected exactly four local devices of the requested type')
    mesh = Mesh(np.asarray(devices), ('core',))
    part, replicated = PartitionSpec('core'), PartitionSpec()
    weight_specs = jax.tree.map(lambda _: replicated, weights)

    def local(states, w):
        return tuple(value[None] for value in instrumented(states[0], w, arch))

    start = time.perf_counter()
    compiled = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, weight_specs),
                                     out_specs=part, check_vma=False))
    model_weights = jax.tree.map(lambda value: jax.device_put(value, NamedSharding(mesh, replicated)), weights)
    batch = jax.device_put(parents, NamedSharding(mesh, part))
    values = [np.asarray(value) for value in compiled(batch, model_weights)]
    elapsed = time.perf_counter() - start
    np.testing.assert_array_equal(values[-2], values[-1])
    stages = {name: value.reshape(512, -1).astype(np.float16).view(np.uint16)
              for name, value in zip(names, values[:-2])}
    scores = values[-2].reshape(512, moves)
    if not np.isfinite(scores).all():
        raise ValueError('non-finite scores')
    metrics = {}
    for name in names:
        delta = stages[name] != native[name]
        metrics[name] = {'elements': int(delta.size), 'key_mismatches': int(delta.sum()),
                         'rows_with_mismatch': int(np.any(delta, axis=1).sum())}
    if args.platform == 'cpu':
        for name in names:
            assert metrics[name]['key_mismatches'] == fixture_report['stages'][name]['mismatches'], name
    extra = {}
    if args.cpu_reference is not None:
        with np.load(args.cpu_reference) as cpu:
            for name in names:
                if cpu[name].shape != native[name].shape:
                    raise ValueError('invalid CPU stage shape')
                gpu, host, candidate = native[name], cpu[name], stages[name]
                extra[name] = {
                    'all_equal': int(np.count_nonzero((gpu == host) & (host == candidate))),
                    'cpu_tpu_equal_cuda_differs': int(np.count_nonzero((host == candidate) & (gpu != host))),
                    'cuda_cpu_equal_tpu_differs': int(np.count_nonzero((gpu == host) & (candidate != gpu))),
                    'cuda_tpu_equal_cpu_differs': int(np.count_nonzero((gpu == candidate) & (host != gpu))),
                    'all_different': int(np.count_nonzero((gpu != host) & (gpu != candidate) & (host != candidate))),
                }
                assert sum(extra[name].values()) == gpu.size
    prior_difference = None
    if args.prior_tpu is not None:
        with np.load(args.prior_tpu) as prior:
            assert np.array_equal(prior['indices'][:512], np.arange(512))
            prior_difference = int(np.count_nonzero(scores != prior['scores'][:512]))
    args.output_dir.mkdir(parents=True)
    output_file = args.output_dir / 'stages.npz'
    np.savez_compressed(output_file, scores=scores, **stages)
    report = {
        'status': 'measured', 'platform': args.platform,
        'scope': '512 fixed parents; four device shards; instrumented scorer versus integrated scorer; '
                 'no multi-depth search or performance acceptance',
        'parents': 512, 'parents_per_device': 128, 'elapsed_including_compile': elapsed,
        'devices': [{'id': device.id, 'kind': device.device_kind} for device in devices],
        'jax': jax.__version__, 'jaxlib': version('jaxlib'),
        'libtpu': version('libtpu') if args.platform == 'tpu' else None,
        'scores_different_from_prior_tpu': prior_difference,
        'integrated_vs_instrumented_logits_mismatches': 0,
        'stage_comparisons_vs_cuda': metrics, 'three_way_stage_partitions': extra,
        'input_hashes': {'bundle': digest(args.bundle), 'bundle_manifest': digest(args.bundle_manifest),
                         'parents': digest(args.fixture / 'parents-512.bin'),
                         'cuda_fixture_report': digest(args.fixture / 'stage-comparison.json'),
                         'cpu_reference': digest(args.cpu_reference) if args.cpu_reference else None,
                         'prior_tpu': digest(args.prior_tpu) if args.prior_tpu else None},
        'source_hashes': {'driver': digest(Path(__file__)),
                          'production': digest(ROOT / 'src/tpu_beam_search/stream1_fp16_bitround.py'),
                          'rounding': digest(ROOT / 'src/tpu_beam_search/fp16_rounding.py')},
        'result_sha256': digest(output_file),
    }
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
