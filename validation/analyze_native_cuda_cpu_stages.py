"""Compare CUDA scratch snapshots with the actual FP16-stage CPU scorer.

This is a layer-localization diagnostic on saved parents, not TPU or beam
acceptance. The CUDA adapter reruns the unchanged native implementation with
0..3 residual blocks so that each hidden activation remains in its scratch.
"""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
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


def relu(value):
    return jnp.where(value > jnp.float32(0), value, jnp.float32(0))


def with_stages(states, weights, architecture):
    """Diagnostic copy; final logits are checked against the integrated scorer."""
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
    production = stream1_fp16_precise_logits(states, weights, architecture)
    return (*stages, logits, production)


RUN = ROOT / 'test_results/native-cuda-stages-20261115'
BASE = ROOT / 'test_results/native-cuda-megaminx-wide-20261114'
CPU = ROOT / 'test_results/fp16-precise-cpu-20261115b'
MODEL = ROOT / '.local/megaminx-native-20261114.tar.gz'
MANIFEST = ROOT / '.local/megaminx-native-20261114.tar.manifest.json'
names = ('input', 'hidden', 'residual0', 'residual1', 'residual2')
count, batch = 512, 128

parent_report = json.loads((BASE / 'parents.json').read_text())
assert digest(BASE / 'parents.bin') == parent_report['parents_bin_sha256']
assert (RUN / 'parents-512.bin').read_bytes() == (BASE / 'parents.bin').read_bytes()[:count * 128]
assert digest(MODEL) == parent_report['source_bundle_sha256']
assert digest(MANIFEST) == parent_report['source_manifest_sha256']
full_keys = np.fromfile(BASE / 'fp16.keys.bin', '<u4').reshape(4096, 24)
full_output = np.fromfile(BASE / 'fp16.raw.bin', '<u2').reshape(4096, 24)
native_keys = np.fromfile(RUN / 'keys.bin', '<u4').reshape(count, 24)
native_output = np.fromfile(RUN / 'raw-output.bin', '<u2').reshape(count, 24)
np.testing.assert_array_equal(native_keys, full_keys[:count])
np.testing.assert_array_equal(native_output, full_output[:count])
saved_cpu_report = json.loads((CPU / 'report.json').read_text())
assert digest(CPU / 'scores.npz') == saved_cpu_report['result_sha256']
with np.load(CPU / 'scores.npz') as saved:
    saved_cpu_scores = saved['scores'][:count].copy()
    assert np.array_equal(saved['indices'][:count], np.arange(count))
model, _, _, layers = read_bundle(MODEL, MANIFEST)
n, classes, h1, h2, blocks, moves = (model[key] for key in
    ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim'))
assert (n, classes, h1, h2, blocks, moves) == (120, 120, 2048, 1024, 3, 24)
arch = Stream1Architecture(STATE_LEN=n, STATE_STORAGE_LEN=128, NUM_CLASSES=classes,
                           HIDDEN1=h1, HIDDEN2=h2, RESIDUAL_COUNT=blocks, MOVE_COUNT=moves)
dense = lambda layer: DenseWeights(*(np.asarray(value, dtype=np.float32) for value in layer))
inp, hidden, residuals, output = layers
weights = Stream1Weights(dense(inp), dense(hidden),
    tuple(ResidualWeights(dense(first), dense(second)) for first, second in residuals), dense(output))
parents = np.fromfile(RUN / 'parents-512.bin', np.uint8).reshape(count, 128)
reference = {name: np.fromfile(RUN / 'stages' / (name + '.bin'), '<u2').reshape(
    count, h1 if name == 'input' else h2) for name in names}
totals = {name: {'elements': 0, 'mismatches': 0, 'rows_with_mismatch': 0,
                 'absolute_difference_sum': 0.0, 'max_absolute_difference': 0.0}
          for name in names}
row_masks = {name: np.zeros(count, dtype=bool) for name in names}
outputs, keys = [], []
devices = jax.devices('cpu')
with jax.default_device(devices[0]):
    model_weights = jax.tree.map(lambda value: jnp.asarray(value, jnp.float32), weights)
    run = jax.jit(lambda state, w: with_stages(state, w, arch))
    for first in range(0, count, batch):
        evaluated = tuple(np.asarray(x) for x in run(jnp.asarray(parents[first:first + batch]), model_weights))
        np.testing.assert_array_equal(evaluated[-2], evaluated[-1])
        outputs.append(evaluated[-2])
        for name, stage in zip(names, evaluated[:-2]):
            gpu_bits = reference[name][first:first + batch]
            cpu_bits = stage.astype(np.float16).view(np.uint16)
            diff = cpu_bits != gpu_bits
            gpu_float = gpu_bits.view(np.float16).astype(np.float32)
            absdiff = np.abs(stage - gpu_float)
            entry = totals[name]
            entry['elements'] += stage.size
            entry['mismatches'] += int(diff.sum())
            entry['rows_with_mismatch'] += int(np.any(diff, axis=1).sum())
            entry['absolute_difference_sum'] += float(np.sum(absdiff, dtype=np.float64))
            entry['max_absolute_difference'] = max(entry['max_absolute_difference'], float(np.max(absdiff)))
            row_masks[name][first:first + batch] = np.any(diff, axis=1)

scores = np.concatenate(outputs)
score_keys = np.rint(np.clip(scores, 0, 300) * 1024).astype(np.uint32)
for entry in totals.values():
    entry['mean_absolute_difference'] = entry.pop('absolute_difference_sum') / entry['elements']
first_difference = {}
seen = np.zeros(count, dtype=bool)
for name in names:
    first_difference[name] = int(np.count_nonzero(row_masks[name] & ~seen))
    seen |= row_masks[name]
first_difference['no_stage_difference'] = int(np.count_nonzero(~seen))
receipt = {
    'status': 'measured', 'scope': '512 parent states on one local CUDA GPU versus JAX CPU; '
                                   'no physical TPU intermediate activations or full beam parity',
    'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'parent_count': count,
    'reference': 'unchanged native Stream1, reexecuted with 0..3 residual blocks',
    'output_matches_preexisting_cuda_fixture': True,
    'production_logits_match_instrumented_logits': True,
    'candidate_score_mismatches_vs_saved_cpu': int(np.count_nonzero(scores != saved_cpu_scores)),
    'cuda_cpu_score_key_mismatches': int(np.count_nonzero(score_keys != native_keys)),
    'stages': totals, 'first_row_difference': first_difference,
    'source_sha256': {
        'analyzer': digest(Path(__file__)),
        'native_probe': digest(ROOT / 'validation/native_megaminx_stage_probe.cu'),
        'native_binary': digest(ROOT / '.local/native-megaminx-stage-probe-c6.exe'),
        'cuda_stream1': digest(ROOT / '.local/MultiGPUBeamSearch-upstream/cuda/stream1.cu'),
        'jax_scorer': digest(ROOT / 'src/tpu_beam_search/stream1_fp16_bitround.py'),
        'jax_rounding': digest(ROOT / 'src/tpu_beam_search/fp16_rounding.py'),
    },
    'input_sha256': {'model': digest(MODEL), 'parents': digest(RUN / 'parents-512.bin')},
    'cuda_output_sha256': {'keys': digest(RUN / 'keys.bin'),
                           'output': digest(RUN / 'raw-output.bin'),
                           **{name: digest(RUN / 'stages' / (name + '.bin')) for name in names}},
}
with (RUN / 'stage-comparison.json').open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
