"""Check 256-position K2 projection and composition on four physical v5e chips."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import jax
import jax.numpy as jnp
import numpy as np
from tpu_beam_search.beam_stream2_k2 import pallas_compose_immediate_suffix
from tpu_beam_search.beam_suffix_projection import pallas_suffix_projection
from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'scope': '256-position K2 projection and composition',
              'events': [], 'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                  for p in [*sorted((ROOT / 'src').rglob('*.py')), Path(__file__).resolve()]}}

    def save():
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temp.replace(args.output)

    try:
        devices = jax.local_devices(backend='tpu')
        if (len(devices) != 4 or len({d.id for d in devices}) != 4 or
                any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('requires four distinct physical v5e chips')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                             'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        rng = np.random.default_rng(20261114)
        generators = np.stack([rng.permutation(256) for _ in range(3)]).astype(np.int32)
        table = prepare_k2_suffix_table(move_count=3, radius=2)
        expected = np.zeros((256, 128), np.int32)
        for suffix in range(table.count):
            state = np.arange(256, dtype=np.int32)
            packed, length = int(table.words[0, suffix]), int(table.words[2, suffix])
            for step in range(length):
                state = state[generators[(packed >> (5 * step)) & 31]]
            expected[:, suffix] = state
        report.update(suffix_count=table.count, state_width=256,
                      generators_sha256=sha256(generators.tobytes()).hexdigest(),
                      expected_sha256=sha256(expected.tobytes()).hexdigest())
        save()
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)
        args_in = tuple(jax.device_put(np.broadcast_to(x, (4,) + x.shape).copy(), sharding)
                        for x in (generators, table.words))

        def local(gen, words):
            projection = pallas_suffix_projection(gen[0], words[0], count=table.count)
            composed = pallas_compose_immediate_suffix(gen[0], projection, suffix_id=5)
            return projection[None], composed[None]

        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part, part),
                                       out_specs=(part, part), check_vma=False))
        projection, composed = jax.device_get(mapped(*args_in))
        want_composed = generators[:, expected[:, 5]]
        for rank in range(4):
            np.testing.assert_array_equal(projection[rank], expected)
            np.testing.assert_array_equal(composed[rank], want_composed)
        report['events'].append({'status': 'passed', 'ranks': 4,
                                 'projection_values_per_rank': expected.size,
                                 'composition_values_per_rank': want_composed.size})
        report['status'] = 'passed'
    except BaseException:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
