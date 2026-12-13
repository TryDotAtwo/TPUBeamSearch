"""Lower isolated K2 probes for an abstract four-v5e mesh, without hardware."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import numpy as np
from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
from validation.tpu_v5e4_k2_probe import MODES, fixture, run_mode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    report = {'scope': 'abstract TPU lowering only; no compilation or hardware execution', 'cases': []}
    with jax.sharding.use_abstract_mesh(mesh):
        for mode in MODES:
            inputs, expected = fixture(mode)

            def local(*xs):
                return tuple(y[None] for y in run_mode(mode, tuple(x[0] for x in xs)))

            mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * len(inputs),
                                           out_specs=(part,) * len(expected), check_vma=False))
            structs = tuple(jax.ShapeDtypeStruct((4,) + x.shape, x.dtype,
                sharding=NamedSharding(mesh, part)) for x in inputs)
            text = mapped.trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
            path = args.output / f'{mode}.mlir'
            path.write_text(text, encoding='utf-8')
            report['cases'].append({'mode': mode, 'status': 'lowered',
                'mlir_sha256': sha256(text.encode()).hexdigest(),
                'input_shapes': [list(x.shape) for x in inputs],
                'output_shapes': [list(x.shape) for x in expected]})
            (args.output / 'abstract-lowering.json').write_text(
                json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(mode, 'lowered', flush=True)


if __name__ == '__main__':
    main()
