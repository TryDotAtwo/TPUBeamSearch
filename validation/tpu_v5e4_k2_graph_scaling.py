"""Compare abstract TPU graph sizes for identical K2 inputs and different counts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import jax
import numpy as np
from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from tpu_beam_search.beam_stream2_k2 import pallas_hash_k2_goal
from tpu_beam_search.beam_stream2_k2_loop import pallas_hash_k2_goal_loop
from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table
from validation.tpu_v5e4_k2_probe import fixture


def lower_graph(kind, suffix_count):
    if kind not in ('loop', 'unrolled') or suffix_count not in (3, 15, 156):
        raise ValueError('unknown graph comparison')
    values, expected = fixture('k2_loop_tiled_r3')
    parents, generators, central, zobrist, count, _, _ = values
    generators = np.concatenate([generators, generators[:1], generators[1:], generators[:1]])
    words = prepare_k2_suffix_table(move_count=5, radius=3).words
    inputs = (parents, generators, central, zobrist, count, words)
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')

    def local(*xs):
        par, gen, goal, z, n, suffix = (x[0] for x in xs)
        function = pallas_hash_k2_goal_loop if kind == 'loop' else pallas_hash_k2_goal
        result = function(par, gen, goal, z, n, None, suffix,
                          bucket_count=0, suffix_count=suffix_count)
        return tuple(y[None] for y in result)

    with jax.sharding.use_abstract_mesh(mesh):
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * len(inputs),
                                       out_specs=(part,) * len(expected), check_vma=False))
        structs = tuple(jax.ShapeDtypeStruct((4,) + x.shape, x.dtype,
            sharding=NamedSharding(mesh, part)) for x in inputs)
        return mapped.trace(*structs).lower(lowering_platforms=('tpu',)).as_text()


def metrics(text):
    return {'bytes': len(text.encode('utf-8')), 'sha256': sha256(text.encode('utf-8')).hexdigest(),
            'tpu_custom_calls': text.count('stablehlo.custom_call @tpu_custom_call'),
            'stablehlo_while': text.count('stablehlo.while')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'scope': 'abstract TPU lowering only; not TPU compilation, execution or timing',
              'same_inputs': {'ranks': 4, 'moves': 5, 'state_width': 128,
                              'parents_per_rank': 16, 'suffix_capacity': 256}, 'cases': []}
    for kind, count in (('unrolled', 3), ('unrolled', 15),
                        ('loop', 3), ('loop', 15), ('loop', 156)):
        text = lower_graph(kind, count)
        name = f'{kind}-{count}.mlir'
        (args.output / name).write_text(text, encoding='utf-8')
        report['cases'].append({'kind': kind, 'suffix_count': count, 'file': name, **metrics(text)})
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(kind, count, metrics(text), flush=True)


if __name__ == '__main__':
    main()
