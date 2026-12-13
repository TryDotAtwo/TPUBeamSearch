"""Compare a synthetic Cube555 ResMLP with pinned upstream PyTorch on CPU.

This measures BF16 conversion effects and JAX-vs-PyTorch BF16 agreement.  It is
not a trained-checkpoint test, GPU/TPU result, or end-to-end search acceptance.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict, cube555_mlp_logits

COMMIT = 'd60977cc1888955db6ffad37b61cf4658587fa22'
MODEL = 'tools/cube555/models.py'


def compare(left, right):
    a, b = np.asarray(left, np.float32), np.asarray(right, np.float32)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('scores must be finite and identically shaped')
    x = np.rint(np.clip(a, 0, 300) * 1024).astype(np.uint32).ravel()
    y = np.rint(np.clip(b, 0, 300) * 1024).astype(np.uint32).ravel()
    flat = np.arange(len(x))
    xa = np.lexsort((flat, x))[:128]
    ya = np.lexsort((flat, y))[:128]
    return {'values': int(a.size), 'max_abs_difference': float(np.max(np.abs(a-b))),
        'mean_abs_difference': float(np.mean(np.abs(a-b))),
        'equal_score_keys': int(np.count_nonzero(x == y)),
        'top128_intersection': len(set(xa) & set(ya))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    raw = subprocess.check_output(['git', '-C', str(args.upstream), 'show', f'{COMMIT}:{MODEL}'])
    blob = subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', f'{COMMIT}:{MODEL}'],
                                   text=True).strip()
    (args.output / 'pinned_models.py').write_bytes(raw)
    module = ModuleType('pinned_cube555_models')
    exec(compile(raw, f'{COMMIT}:{MODEL}', 'exec'), module.__dict__)
    config = dict(model_class='ResMLPQ', state_size=150, num_classes=150, output_dim=30,
                  encoding='embedding', d_model=64, embed_dim=8, num_res_blocks=3)
    torch.manual_seed(20261130)
    model = module.ResMLPQ(config).eval()
    for parameter in model.parameters():
        torch.nn.init.uniform_(parameter, -.2, .2)
    with torch.no_grad():
        model.q_head.bias.uniform_(.4, 1.0)
    checkpoint = args.output / 'synthetic_resmlpq.pt'
    torch.save(dict(model_config=config, model=model.state_dict()), checkpoint)
    arch, weights = cube555_mlp_from_state_dict(model.state_dict())
    rng = np.random.default_rng(20261130)
    states = np.full((1024, 256), 255, np.uint8)
    states[:, :150] = np.stack([rng.permutation(150) for _ in range(len(states))]).astype(np.uint8)
    fp16 = deepcopy(model).half().eval()
    bf16 = deepcopy(fp16).to(dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        ts = torch.from_numpy(states)
        feat16, featbf = fp16.features(ts), bf16.features(ts)
        bias32 = fp16.q_head.bias.float()
        torch16 = (feat16.float() @ fp16.q_head.weight.float().T + bias32).numpy()
        torchbf = (featbf.float() @ bf16.q_head.weight.float().T + bias32).numpy()
    run = jax.jit(lambda x: cube555_mlp_logits(x, weights, arch))
    jaxbf = np.asarray(run(jnp.asarray(states)).block_until_ready())
    model_comparison = compare(torchbf, jaxbf)
    if model_comparison['max_abs_difference'] > .01:
        raise AssertionError('JAX BF16 result exceeds .01 synthetic CPU agreement tolerance')
    report = {
        'status': 'passed', 'scope': 'synthetic CPU source model and score comparison; no TPU or search',
        'reference_commit': COMMIT, 'source_path': MODEL, 'source_blob': blob,
        'source_sha256': sha256(raw).hexdigest(),
        'port_sha256': sha256((ROOT / 'src/tpu_beam_search/cube555_mlp.py').read_bytes()).hexdigest(),
        'validator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'checkpoint_sha256': sha256(checkpoint.read_bytes()).hexdigest(),
        'states_sha256': sha256(states.tobytes()).hexdigest(),
        'config': config, 'parents': len(states), 'states_are_random_permutations': True,
        'versions': {'torch': torch.__version__, 'jax': jax.__version__},
        'jax_bf16_vs_torch_bf16': model_comparison,
        'jax_bf16_vs_torch_fp16': compare(torch16, jaxbf),
        'top128_scope': 'score-only flattened parent/move order before all search filtering',
        'jax_bf16_torch_bf16_max_abs_tolerance': .01,
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
