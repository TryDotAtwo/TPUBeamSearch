"""Replay archived response fixtures on eight logical CPU devices.

From the checkout with PYTHONPATH=src, run:
    python -m benchmarks.beam_response_epoch_cpu_replay --output .local/response-replay
The default replays epoch 0 of self and cycle. Use --cases all --epochs 0 1 2
for the complete fixture matrix. The output directory must be new.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import jax
import jaxlib
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from benchmarks.beam_external_dedup_probe import digest
from benchmarks.beam_response_epoch_fixture import expected_epoch, fixtures
from benchmarks.beam_response_epoch_probe import sharded_calls, validate_epoch


def selected_fixtures(names):
    requested = set(names)
    if requested == {'all'}:
        return dict(fixtures())
    selected = {name: inputs for name, inputs in fixtures() if name in requested}
    unknown = requested.difference(selected)
    if unknown or not selected:
        raise ValueError(f'expected named response fixtures or all; unknown: {sorted(unknown)}')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', default=['self', 'cycle'])
    parser.add_argument('--epochs', type=int, nargs='+', choices=(0, 1, 2), default=[0])
    args = parser.parse_args()
    cases = selected_fixtures(args.cases)
    epochs = list(dict.fromkeys(args.epochs))
    jax.config.update('jax_platforms', 'cpu')
    jax.config.update('jax_num_cpu_devices', 8)
    devices = jax.devices('cpu')
    if len(devices) != 8:
        raise RuntimeError('run this module in a fresh Python process with eight logical CPU devices')
    mesh = Mesh(np.asarray(devices), ('core',))
    sharding = NamedSharding(mesh, PartitionSpec('core', None, None))
    replicated = NamedSharding(mesh, PartitionSpec())
    prep, step = sharded_calls(mesh, prepare_interpret=True,
                               epoch_interpret=pltpu.InterpretParams(random_seed=42))

    args.output.mkdir(parents=True, exist_ok=False)
    report_file = args.output / 'cpu_response_epoch.json'
    root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(('git', 'rev-parse', 'HEAD'), cwd=root, text=True).strip()
    changes = subprocess.check_output(('git', 'diff', '--no-ext-diff', 'HEAD', '--',
                                       'src/tpu_beam_search', 'benchmarks'), cwd=root)
    report = dict(scope='CPU simulation of response routing, packing, exchange and receive',
                  preparation='Pallas HLO interpreter', epoch='Pallas TPU interpreter with simulated DMA and semaphores',
                  devices=[dict(id=d.id, kind=d.device_kind, platform=d.platform) for d in devices],
                  jax=jax.__version__, jaxlib=jaxlib.__version__, source_revision=revision,
                  tracked_diff_sha256=hashlib.sha256(changes).hexdigest(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  requested_cases=list(cases), requested_epochs=epochs, results=[], exact=False)

    def save():
        report_file.write_text(json.dumps(report, indent=2), encoding='utf-8')

    save()
    for name, inputs in cases.items():
        wire, requests, control, validation = inputs
        source_hash = digest(inputs)
        prepared = jax.block_until_ready(prep(*(jax.device_put(x, sharding) for x in inputs)))
        for index in epochs:
            print(name, index, flush=True)
            number = jax.device_put(np.array([index], dtype=np.uint32), replicated)
            actual = jax.block_until_ready(step(*prepared, number))
            expected = expected_epoch(wire, requests, control[:, 0, 0],
                                      (control[:, 1, 0] != 0) | (validation[:, 0, 0] != 0), index)
            result = validate_epoch(actual, expected)
            report['results'].append(dict(case=name, epoch=index, input_sha256=source_hash,
                                          expected_sha256=digest(expected), **result))
            save()
            if not result['exact']:
                raise AssertionError(f'{name} epoch {index} mismatched; see {report_file}')
    report['exact'] = True
    save()


if __name__ == '__main__':
    main()
