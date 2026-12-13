"""Localize the first CUDA/CPU hidden-layer difference to its matrix product."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.fp16_rounding import round_fp16_to_float32


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


RUN = ROOT / 'test_results/native-cuda-stages-20261115'
WEIGHTS = ROOT / '.local/native-megaminx-probe-input-20261114'
MANIFEST = ROOT / '.local/megaminx-native-20261114.tar.manifest.json'
stage_report = json.loads((RUN / 'stage-comparison.json').read_text())
manifest = json.loads(MANIFEST.read_text())
weight_path, bias_path = WEIGHTS / 'hidden_weight_hxk.fp16', WEIGHTS / 'hidden_bias.fp16'
assert digest(weight_path) == manifest['weights/hidden_weight_hxk.fp16']['sha256']
assert digest(bias_path) == manifest['weights/hidden_bias.fp16']['sha256']
assert digest(RUN / 'stages/input.bin') == stage_report['cuda_output_sha256']['input']
assert digest(RUN / 'stages/hidden.bin') == stage_report['cuda_output_sha256']['hidden']
inputs = np.fromfile(RUN / 'stages/input.bin', '<f2').reshape(512, 2048)
weights = np.fromfile(weight_path, '<f2').reshape(2048, 1024)
bias = np.fromfile(bias_path, '<f2').astype(np.float32)
cuda_product_bits = np.fromfile(RUN / 'hidden-product.bin', '<u2').reshape(512, 1024)
cuda_product = cuda_product_bits.view(np.float16).astype(np.float32)
cuda_hidden_bits = np.fromfile(RUN / 'stages/hidden.bin', '<u2').reshape(512, 1024)
reconstructed_hidden = np.where(cuda_product + bias > 0, cuda_product + bias, 0).astype(np.float16)
np.testing.assert_array_equal(reconstructed_hidden.view(np.uint16), cuda_hidden_bits)

device = jax.devices('cpu')[0]
with jax.default_device(device):
    x, w = jnp.asarray(inputs, dtype=jnp.float32), jnp.asarray(weights, dtype=jnp.float32)
    run = jax.jit(lambda a, b: round_fp16_to_float32(jnp.matmul(
        a, b, precision=jax.lax.Precision.HIGHEST, preferred_element_type=jnp.float32)))
    cpu_product = np.concatenate([np.asarray(run(x[i:i + 128], w)) for i in range(0, 512, 128)])
cpu_bits = cpu_product.astype(np.float16).view(np.uint16)
cpu_hidden = np.where(cpu_product + bias > 0, cpu_product + bias, 0).astype(np.float16)
hidden_difference = cpu_hidden.view(np.uint16) != cuda_hidden_bits
assert int(hidden_difference.sum()) == stage_report['stages']['hidden']['mismatches']
assert int(np.any(hidden_difference, axis=1).sum()) == stage_report['stages']['hidden']['rows_with_mismatch']

rows, cols = np.nonzero(cpu_bits != cuda_product_bits)
reference_bits = np.empty(len(rows), np.uint16)
# Each selected product is accumulated in FP64 as a numerical reference; this
# is a diagnostic comparison, not a proof of exact real arithmetic.
for start in range(0, len(rows), 128):
    selected_rows, selected_cols = rows[start:start + 128], cols[start:start + 128]
    products = inputs[selected_rows].astype(np.float64) * weights[:, selected_cols].T.astype(np.float64)
    reference_bits[start:start + len(selected_rows)] = np.sum(products, axis=1, dtype=np.float64).astype(np.float16).view(np.uint16)
native_match = cuda_product_bits[rows, cols] == reference_bits
cpu_match = cpu_bits[rows, cols] == reference_bits
receipt = {
    'status': 'measured',
    'scope': 'Same 512 CUDA input activations and FP16 weights; native CUDA CUTLASS '
             'versus JAX CPU hidden GEMM, no TPU intermediate evaluation',
    'elements': int(cuda_product_bits.size),
    'gemm_product_mismatches': len(rows),
    'rows_with_product_mismatch': int(np.unique(rows).size),
    'hidden_stage_mismatches_after_bias_relu': int(hidden_difference.sum()),
    'native_product_reconstructs_saved_cuda_hidden_stage': True,
    'fp64_reference_among_differing_products': {
        'cuda_matches': int(native_match.sum()),
        'cpu_matches': int(cpu_match.sum()),
        'neither_matches': int(np.count_nonzero(~native_match & ~cpu_match)),
        'both_match': int(np.count_nonzero(native_match & cpu_match)),
        'qualification': 'FP64 dot accumulation followed by FP16 conversion; not a formal exact-real oracle',
    },
    'source_sha256': {'analyzer': digest(Path(__file__)),
                      'cuda_probe': digest(ROOT / 'validation/native_hidden_gemm_probe.cu'),
                      'cuda_binary': digest(ROOT / '.local/native-hidden-gemm-probe.exe'),
                      'cuda_stream1': digest(ROOT / '.local/MultiGPUBeamSearch-upstream/cuda/stream1.cu'),
                      'rounding': digest(ROOT / 'src/tpu_beam_search/fp16_rounding.py')},
    'input_sha256': {'input': digest(RUN / 'stages/input.bin'), 'weight': digest(weight_path),
                     'bias': digest(bias_path)},
    'native_product_sha256': digest(RUN / 'hidden-product.bin'),
}
with (RUN / 'hidden-gemm-comparison.json').open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
