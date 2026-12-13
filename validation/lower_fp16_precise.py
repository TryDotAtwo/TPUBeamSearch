"""Lower the four-v5e FP16-stage scorer using abstract devices, without executing it."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.stream1_architecture import DenseWeights, ResidualWeights, Stream1Architecture, Stream1Weights
from tpu_beam_search.stream1_fp16_precise import stream1_fp16_precise_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-rank', type=int, default=256)
    args = parser.parse_args()
    if args.per_rank <= 0 or args.output.exists():
        raise ValueError('positive batch and fresh output directory required')
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    arch = Stream1Architecture(STATE_LEN=120, STATE_STORAGE_LEN=128, NUM_CLASSES=120,
                               HIDDEN1=2048, HIDDEN2=1024, RESIDUAL_COUNT=3, MOVE_COUNT=24)
    def array(shape):
        return jax.ShapeDtypeStruct(shape, jnp.float32, sharding=NamedSharding(mesh, PartitionSpec()))
    def dense(rows, cols):
        return DenseWeights(array((rows, cols)), array((cols,)))
    weights = Stream1Weights(dense(14400, 2048), dense(2048, 1024),
        tuple(ResidualWeights(dense(1024, 1024), dense(1024, 1024)) for _ in range(3)),
        dense(1024, 24))
    states = jax.ShapeDtypeStruct((4, args.per_rank, 128), jnp.uint8,
                                  sharding=NamedSharding(mesh, PartitionSpec('core')))
    specs = jax.tree.map(lambda _: PartitionSpec(), weights)
    def local(value, model):
        return stream1_fp16_precise_logits(value[0], model, arch)[None]
    with jax.sharding.use_abstract_mesh(mesh):
        scorer = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(PartitionSpec('core'), specs),
                                        out_specs=PartitionSpec('core'), check_vma=False))
        ir = scorer.trace(states, weights).lower(lowering_platforms=('tpu',)).as_text()
    args.output.mkdir(parents=True)
    (args.output / 'scorer.mlir').write_text(ir, encoding='utf-8')
    report = {'status': 'lowered', 'scope': 'abstract TPU lowering only; no TPU compilation or execution',
              'per_rank_batch': args.per_rank, 'jax_version': jax.__version__,
              'ir_sha256': sha256(ir.encode('utf-8')).hexdigest(),
              'candidate_sha256': sha256((ROOT / 'src/tpu_beam_search/stream1_fp16_precise.py').read_bytes()).hexdigest(),
              'driver_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
