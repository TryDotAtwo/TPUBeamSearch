"""Compare donor CUDA and Pallas Stream3 for four *virtual* source ranks.

The same single GPU runs each source-rank kernel serially; the Pallas side is
the CPU interpreter. Neither communication nor multi-device execution is
covered. The captured input contains two batches at each of three depths.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_hash import pallas_route_hashes  # noqa: E402
from tpu_beam_search.beam_stream3 import pallas_stream3_split  # noqa: E402

RUN = ROOT / 'test_results/cuda-multidepth-20261115'
BINARY = ROOT / '.local/cuda_multidepth_df696b7/s2s3_route_oracle.exe'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    fixture = RUN / 'fixture.json'
    captured = json.loads(fixture.read_text(encoding='utf-8'))
    route = jax.jit(lambda h: pallas_route_hashes(h, world_size=4, shard_count=1,
                                                  interpret=True))
    split = [jax.jit(lambda w, o, n, rank=rank: pallas_stream3_split(
        w, o, n, local_rank=rank, world_size=4, interpret=True)) for rank in range(4)]
    comparisons = []
    for depth in captured['depths']:
        path = RUN / f"depth-{depth['depth']}-s2s3.bin"
        if sha(path) != depth['files_sha256'][path.name]:
            raise ValueError(f'corrupted captured input: {path.name}')
        prepared = []
        for batch in depth['batches']:
            records = np.asarray(batch['records'], dtype=np.uint32).reshape(-1, 8)
            words = np.zeros((8, 128), np.uint32)
            words[:, :len(records)] = records.T
            owners = route(jnp.asarray(words[:4]))[0:1]
            prepared.append((jnp.asarray(words), owners, jnp.asarray([len(records)], jnp.uint32)))
        for rank in range(4):
            run = subprocess.run([str(BINARY), str(path), str(rank)], capture_output=True,
                                 text=True, check=True)
            actual = json.loads(run.stdout)['batches']
            for index, (gpu, original, args) in enumerate(zip(actual, depth['batches'], prepared, strict=True)):
                assert gpu['hashes'] == original['hashes'] and gpu['count'] == original['count']
                assert not gpu['solved_count'] and not gpu['solved_overflow']
                local, remote, count, counts, offsets = map(np.asarray, split[rank](*args))
                local_count = int(count[0, 0])
                remote_count = int(offsets[0, 4])
                assert local[:, :local_count].T.tolist() == gpu['records'], (depth['depth'], rank, index, 'local')
                assert remote[:, :remote_count].T.tolist() == gpu['remote'], (depth['depth'], rank, index, 'remote')
                assert counts[0, :4].tolist() == gpu['send_count']
                assert offsets[0, :5].tolist() == gpu['send_offsets']
                comparisons.append({'depth': depth['depth'], 'source_rank': rank,
                                    'batch': index, 'local': local_count, 'remote': remote_count})
        print(f"depth={depth['depth']}: four virtual source ranks and both batches agree", flush=True)
    receipt = {
        'scope': 'serial one-GPU donor CUDA vs Pallas CPU interpreter, four virtual source ranks; '
                 'owner routing and grouped buffers only, no NCCL, remote DMA, or physical multi-rank TPU',
        'fixture_sha256': sha(fixture), 'donor_commit': captured['donor_commit'],
        'cuda_adapter_sha256': sha(ROOT / 'validation/cuda_multidepth/s2s3_route_oracle.cu'),
        'cuda_binary_sha256': sha(BINARY), 'comparison_source_sha256': sha(Path(__file__)),
        'pallas_hash_source_sha256': sha(ROOT / 'src/tpu_beam_search/beam_hash.py'),
        'pallas_split_source_sha256': sha(ROOT / 'src/tpu_beam_search/beam_stream3.py'),
        'jax_version': jax.__version__, 'devices': [str(d) for d in jax.devices()],
        'comparisons': comparisons,
    }
    with (RUN / 'cuda-pallas-routing.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
