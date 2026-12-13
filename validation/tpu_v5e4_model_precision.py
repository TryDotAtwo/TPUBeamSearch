"""Physical v5e check of CUDA's BF16 matmul and score-bias boundaries."""
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
from pathlib import Path
import sys
import traceback

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from tpu_beam_search.beam_model_depth import prepare_model_score_batches
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Weights
from tpu_v5e4_model_depth import ARCH, TILES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    report = {'status': 'initializing'}

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4
                or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError(f'expected four physical v5e devices: {devices}')
        # Two input lanes equal 1. The first hidden dot is exactly 1 + 1/256,
        # a BF16 tie which rounds to 1. Adding BF16 bias 1/256 then rounds
        # to 1 again. Adding that bias before the dot's BF16 round yields
        # 1 + 1/128, i.e. score 1032 instead of the CUDA-stage score 1024.
        iw = np.zeros((600, 128), np.float32)
        ib = np.zeros(128, np.float32)
        ib[:2] = 1
        hw = np.zeros((128, 128), np.float32)
        hw[0, 0], hw[1, 0] = 1, 1 / 256
        hb = np.zeros(128, np.float32)
        hb[0] = 1 / 256
        ow = np.zeros((128, 2), np.float32)
        ow[0] = 1
        ob = np.array([0, 1 / 512], np.float32)
        a, b, c, d, e, f = (np.asarray(x, dtype=ml_dtypes.bfloat16)
                            for x in (iw, ib, hw, hb, ow, ob))
        weights = Stream1Weights(DenseWeights(a, b), DenseWeights(c, d), (), DenseWeights(e, f))
        weights = jax.tree.map(lambda x: np.broadcast_to(x, (4, *x.shape)).copy(), weights)
        parents = np.zeros((4, 16, 128), np.uint8)
        part = jax.sharding.PartitionSpec('core')
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        sharding = jax.sharding.NamedSharding(mesh, part)

        def local_score(parents, local_weights):
            return prepare_model_score_batches(parents[0],
                jax.tree.map(lambda x: x[0], local_weights), ARCH,
                parent_batch=16, pallas_options=TILES)[None]

        call = jax.jit(jax.shard_map(local_score, mesh=mesh,
            in_specs=(part, jax.tree.map(lambda _: part, weights)),
            out_specs=part, check_vma=False))
        report['status'] = 'running'
        save()
        scores = np.asarray(jax.device_get(call(*jax.device_put((parents, weights), sharding))))
        expected = np.zeros((4, 1, 1, 128), np.uint32)
        expected[:, 0, 0, :32] = np.tile([1024, 1026], 16)
        np.testing.assert_array_equal(scores, expected)
        tracked = [Path(__file__).resolve(), ROOT / 'src/tpu_beam_search/beam_model_depth.py',
                   ROOT / 'src/tpu_beam_search/stream1_cutlass_bf16.py',
                   ROOT / 'src/tpu_beam_search/stream1_pallas.py',
                   ROOT / 'validation/tpu_v5e4_model_depth.py']
        report.update(status='passed', scores_per_rank=[scores[r, 0, 0, :4].tolist() for r in range(4)],
            checked='hidden matmul BF16 tie, post-matmul bias, output bias, all padding',
            runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
            source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked})
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
