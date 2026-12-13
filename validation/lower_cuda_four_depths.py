"""Lower the new fixed-score case against an abstract four-v5e mesh."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'validation')]
from tpu_v5e4_cuda_four_depths import BATCH, BEAM, CAPACITY, RANKS, WIDTH, checked_fixture, packed_scores
from tpu_v5e4_fixed_depth import build_args, make_call

data, expected, hashes = checked_fixture(ROOT / 'test_results/cuda-multidepth-four-ranks-20261115')
generators = np.broadcast_to(data['moves'], (RANKS, 2, WIDTH)).astype(np.int32).copy()
central = np.broadcast_to(data['goal'], (RANKS, WIDTH)).copy()
zobrist = np.broadcast_to(data['zobrist'], (RANKS, *data['zobrist'].shape)).copy()
args = list(build_args(data['d1_parents'], generators, central, zobrist,
                       packed_scores(data['d1_scores']), data['d1_counts'][:, None],
                       BATCH, 256, BEAM, 1))
args[9][:, 0] = 2
mesh = jax.sharding.AbstractMesh((RANKS,), ('core',),
        abstract_device=jax.sharding.AbstractDevice('TPU v5 lite', 1, 'tpu'))
sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
structs = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding), args)
start = time.perf_counter()
with jax.sharding.use_abstract_mesh(mesh):
    lowered = make_call(mesh, BATCH, 256, False).trace(*structs).lower(lowering_platforms=('tpu',))
    text = lowered.as_text()
assert 'tpu_custom_call' in text
report = {'status': 'lowered',
          'scope': 'abstract TPU lowering only; no physical device execution or runtime parity',
          'elapsed_seconds': time.perf_counter() - start, **hashes,
          'lowering_source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
          'runner_source_sha256': sha256((ROOT / 'validation/tpu_v5e4_cuda_four_depths.py').read_bytes()).hexdigest()}
path = ROOT / 'test_results/cuda-multidepth-four-ranks-20261115/abstract-lowering.json'
with path.open('x', encoding='utf-8') as stream:
    json.dump(report, stream, indent=2)
    stream.write('\n')
print(json.dumps(report, indent=2))
