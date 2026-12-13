"""Source-pinned native LayerNorm exporter and independent CPU score comparison.

Synthetic model and reachable permutation states only; no CUDA/TPU execution.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.native_artifacts import load_native_export
from tpu_beam_search.stream1_native_layernorm import native_layernorm_logits

COMMIT = 'c6d2d92b1f6c60ef75f0103e28271495be4c4c0c'
PATH = 'tools/export_stream1_mlp.py'


def make_checkpoint():
    rng = torch.Generator().manual_seed(20261121)
    def rand(*shape):
        return torch.randn(*shape, generator=rng) * .08
    def linear(state, name, rows, cols):
        state[name + '.weight'] = rand(rows, cols)
        state[name + '.bias'] = rand(rows)
    def norm(state, name, size):
        state[name + '.weight'] = 1 + rand(size)
        state[name + '.bias'] = rand(size)
    state = {'embedding.weight': rand(8, 16)}
    linear(state, 'input_stack.0', 32, 8 * 16)
    norm(state, 'input_stack.1', 32)
    linear(state, 'input_stack.3', 16, 32)
    norm(state, 'input_stack.4', 16)
    for block in range(2):
        for index in (1, 2):
            linear(state, f'res_blocks.{block}.lin{index}', 16, 16)
            norm(state, f'res_blocks.{block}.ln{index}', 16)
    linear(state, 'head', 2, 16)
    state['head.bias'] = torch.tensor([2., 1.8])
    return state


def torch_staged(states, weights, arch):
    def fp32(value):
        return torch.from_numpy(np.asarray(value, dtype=np.float32))
    def rounded(value):
        return value.to(torch.bfloat16).float()
    def norm_relu(value, layer, residual=None):
        value = value + fp32(layer.dense.bias)
        centered = value - value.mean(dim=1, keepdim=True)
        variance = (centered * centered).mean(dim=1, keepdim=True)
        output = centered * torch.rsqrt(variance + 1e-5)
        output = output * fp32(layer.normalization.scale) + fp32(layer.normalization.bias)
        return rounded(torch.relu(output if residual is None else output + residual))
    states = torch.tensor(states[:, :arch.STATE_LEN].astype(np.int64))
    rows = torch.arange(arch.STATE_LEN)[None, :] * arch.NUM_CLASSES + states
    hidden = rounded(fp32(weights.input.dense.weight)[rows].sum(dim=1))
    hidden = norm_relu(hidden, weights.input)
    hidden = norm_relu(rounded(hidden @ fp32(weights.hidden.dense.weight)), weights.hidden)
    for block in weights.residuals:
        branch = norm_relu(rounded(hidden @ fp32(block.first.dense.weight)), block.first)
        branch = rounded(branch @ fp32(block.second.dense.weight))
        hidden = norm_relu(branch, block.second, residual=hidden)
    return (rounded(hidden @ fp32(weights.output.weight)) + fp32(weights.output.bias)).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    raw = subprocess.check_output(['git', '-C', str(args.upstream), 'show', f'{COMMIT}:{PATH}'])
    blob = subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', f'{COMMIT}:{PATH}'],
                                   text=True).strip()
    (args.output / 'pinned_exporter.py').write_bytes(raw)
    exporter = ModuleType('source_pinned_exporter')
    exec(compile(raw, f'{COMMIT}:{PATH}', 'exec'), exporter.__dict__)
    checkpoint = make_checkpoint()
    checkpoint_path = args.output / 'synthetic_resmlp.pt'
    torch.save(checkpoint, checkpoint_path)
    rng = np.random.default_rng(20261122)
    unique = set()
    while len(unique) < 4096:
        unique.add(tuple(map(int, rng.permutation(8))))
    states = np.zeros((len(unique), 128), np.uint8)
    states[:, :8] = np.array(sorted(unique), dtype=np.uint8)
    results = {}
    for dtype in ('fp16', 'bf16'):
        folder = args.output / dtype
        exporter.export_resmlp_layernorm(checkpoint_path, folder, dtype)
        architecture, weights, provenance = load_native_export(folder)
        first = checkpoint['input_stack.0.weight'].reshape(32, 8, 16)
        folded = torch.stack([checkpoint['embedding.weight'] @ first[:, pos, :].t()
                              for pos in range(8)]).reshape(64, 32)
        if dtype == 'fp16':
            expected = folded.to(torch.float16).float().numpy().astype(ml_dtypes.bfloat16)
        else:
            expected = folded.to(torch.bfloat16).float().numpy().astype(ml_dtypes.bfloat16)
        np.testing.assert_array_equal(weights.input.dense.weight.view(np.uint16), expected.view(np.uint16))
        oracle = torch_staged(states, weights, architecture)
        run = jax.jit(lambda x: native_layernorm_logits(x, weights, architecture, backend='reference'))
        actual = np.asarray(run(jnp.asarray(states)).block_until_ready())
        difference = np.abs(actual - oracle)
        if not np.isfinite(actual).all() or float(difference.max()) > .05:
            raise AssertionError('JAX reference diverged from independent staged Torch CPU oracle')
        oracle_keys = np.rint(np.clip(oracle, 0, 300) * 1024).astype(np.uint32).ravel()
        actual_keys = np.rint(np.clip(actual, 0, 300) * 1024).astype(np.uint32).ravel()
        oracle_top = np.lexsort((np.arange(oracle_keys.size), oracle_keys))[:128]
        actual_top = np.lexsort((np.arange(actual_keys.size), actual_keys))[:128]
        results[dtype] = {'export_file_sha256': provenance['files'],
            'source_dtype': provenance['source_dtype'], 'target_dtype': provenance['target_dtype'],
            'folded_input_bitwise_equal': True, 'score_values': int(actual.size),
            'max_abs_score_difference': float(difference.max()),
            'mean_abs_score_difference': float(difference.mean()),
            'exact_score_keys': int(np.count_nonzero(actual_keys == oracle_keys)),
            'top128_intersection': int(len(set(oracle_top) & set(actual_top)))}
    receipt = {'status': 'passed', 'scope': 'synthetic model, CPU exporter and score oracle; no GPU/TPU',
        'reference_commit': COMMIT, 'exporter_blob': blob, 'exporter_sha256': sha256(raw).hexdigest(),
        'checkpoint_sha256': sha256(checkpoint_path.read_bytes()).hexdigest(),
        'states_sha256': sha256(states.tobytes()).hexdigest(),
        'reachability': {'goal': list(range(8)), 'generators': [[1, 0, 2, 3, 4, 5, 6, 7],
            [1, 2, 3, 4, 5, 6, 7, 0]],
            'certificate': 'adjacent transposition and full cycle generate S8'},
        'versions': {'jax': jax.__version__, 'torch': torch.__version__},
        'synthetic_max_abs_score_tolerance': .05,
        'top128_tie_break': 'flattened candidate index ascending',
        'port_sha256': sha256((ROOT / 'src/tpu_beam_search/stream1_native_layernorm.py').read_bytes()).hexdigest(),
        'validator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'reachable_parent_states': len(states), 'cases': results}
    (args.output / 'report.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'cases'}), flush=True)
    print(json.dumps({name: {k: v for k, v in result.items() if k != 'export_file_sha256'}
                      for name, result in results.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
