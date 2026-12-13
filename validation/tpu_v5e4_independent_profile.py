"""Capture a warmed four-v5e fixed-score depth for offline TPU timeline analysis."""
from hashlib import sha256
import json
from pathlib import Path
import time
import traceback

import jax
import numpy as np

from validation import tpu_v5e4_fixed_depth as baseline
from validation.tpu_v5e4_independent_benchmark import ring_call

ROOT = Path('/opt/tpu-beam-run')
RESULTS = ROOT / 'results'
PROFILE = ROOT / 'independent-profile-small-d3845e29'


def main():
    output = RESULTS / 'independent-profile-small.json'
    if output.exists() or PROFILE.exists():
        raise FileExistsError('profile must use a fresh destination')
    report = {'status': 'initializing', 'scope': 'one warmed synthetic fixed-score depth; no model',
              'candidate_slots': 131072, 'profile_source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        devices = jax.local_devices(backend='tpu')
        if len(devices) != 4 or len(set(devices)) != 4:
            raise RuntimeError('expected four local TPU chips')
        report['devices'] = [{'id': d.id, 'kind': d.device_kind} for d in devices]
        inputs = list(baseline.make_inputs(parent_capacity=16384, parent_batch=16, bank_capacity=2048,
                                           beam_width=1024, saturated_scores=True, tied_winner_scores=True))
        inputs[10] = np.zeros((4, 8, 512), np.uint32)
        inputs[10][:, 6] = np.uint32(0xffffffff)
        inputs = tuple(inputs)
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
        placed = jax.device_put(inputs, sharding)
        start = time.perf_counter()
        compiled = ring_call(mesh, 16, 2048, independent=True).lower(*placed).compile()
        report['compile_seconds'] = time.perf_counter() - start
        warm = jax.block_until_ready(compiled(*placed))
        baseline.check_success(jax.device_get(warm), inputs, 16, allow_ties=True)
        options = jax.profiler.ProfileOptions()
        options.python_tracer_level = 0
        with jax.profiler.trace(PROFILE, profiler_options=options):
            start = time.perf_counter()
            result = jax.block_until_ready(compiled(*placed))
            report['profiled_seconds'] = time.perf_counter() - start
        report['independent_oracle'] = baseline.check_success(
            jax.device_get(result), inputs, 16, allow_ties=True)
        report['files'] = [{'path': str(p.relative_to(PROFILE)), 'bytes': p.stat().st_size,
                            'sha256': sha256(p.read_bytes()).hexdigest()}
                           for p in sorted(PROFILE.rglob('*')) if p.is_file()]
        if not report['files']:
            raise RuntimeError('profiler produced no files')
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
