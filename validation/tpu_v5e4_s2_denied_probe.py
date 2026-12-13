"""Exercise oversized tied-score pressure after valid S2/S3 rings on four TPU ranks."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time
import traceback

import jax
import numpy as np

# Installs the grouped-score ring factory while leaving baseline.main uncalled.
from validation import tpu_v5e4_s2_prefetch_pressure as pressure


def main():
    root = Path(__file__).resolve().parents[1]
    output = Path(sys.argv[1])
    if output.exists():
        raise FileExistsError(output)
    enabled = os.environ.get('TPU_TEST_S2_OVERLAP') == '1'
    assert os.environ.get('TPU_TEST_SCORE_SPREAD') == '0'
    report = {'status': 'initializing', 'split_peer_s2_overlap': enabled,
              'scope': 'oversubscribed tied-score pressure, not proof of a specific internal denial branch'}

    def save():
        temp = output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temp.replace(output)

    try:
        baseline = pressure.baseline
        capacity, batch, bank, beam = 65536, 16, 2048, 1024
        values = baseline.make_inputs(capacity, batch, bank, beam,
                                      saturated_scores=True, tied_winner_scores=True)
        _, tie_stats = baseline.expected_winners(values, batch, allow_ties=True,
                                                  return_stats=True, require_cutoff_split=True)
        assert tie_stats['equal_total'] == 18975
        assert np.all(values[6][:, 0] == capacity)
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4
                or {d.id for d in devices} != {0, 1, 2, 3}
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct local v5e chips')
        tracked = sorted((root / 'src').rglob('*.py')) + [
            root / 'tests/test_beam_hash.py', root / 'validation/tpu_v5e4_fixed_depth.py',
            root / 'validation/tpu_v5e4_s2_prefetch_pressure.py', Path(__file__).resolve()]
        report.update(parent_capacity_per_rank=capacity, parent_batch=batch, bank_capacity=bank,
            beam_width=beam, candidate_slots=4 * capacity * baseline.MOVES,
            prepared_tie_boundary=tie_stats, initial_input_sha256=baseline.input_digest(values),
            source_sha256={str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in tracked},
            runtime={'backend': 'tpu', 'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                     'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]})
        report['status'] = 'compiling'
        save()
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
        placed = jax.device_put(values, sharding)
        started = time.perf_counter()
        executable = baseline.make_call(mesh, batch, bank, False).lower(*placed).compile()
        report['compile_seconds'] = time.perf_counter() - started
        report['status'] = 'running'
        save()
        started = time.perf_counter()
        result = jax.device_get(jax.block_until_ready(executable(*placed)))
        report['execute_seconds'] = time.perf_counter() - started
        np.testing.assert_array_equal(result.candidates.error[:, 0, 0], 1)
        np.testing.assert_array_equal(result.candidates.stop[:, 0, 0], 1)
        np.testing.assert_array_equal(result.final.error[:, 0, 0], 1)
        np.testing.assert_array_equal(result.final.frontier, 0)
        np.testing.assert_array_equal(result.final.history, 0)
        epochs = np.asarray(result.candidates.streams.epoch[:, 1, 0]).astype(int).tolist()
        assert min(epochs) >= 1, epochs
        report['pressure_updates_per_rank'] = epochs
        report['all_array_fingerprints'] = [
            {'shape': list(np.asarray(value).shape), 'dtype': str(np.asarray(value).dtype),
             'sha256': sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
            for value in jax.tree.leaves(result)]
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k not in ('source_sha256', 'all_array_fingerprints')},
                         indent=2), flush=True)


if __name__ == '__main__':
    main()
