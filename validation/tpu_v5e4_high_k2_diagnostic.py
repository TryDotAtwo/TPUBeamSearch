"""Repeat the failing K2 search and save private error controls before reject.

Instrumentation executes a modified copy of the public Python entrypoint in
memory. It does not change the source on the VM or turn failed work into a
published search result.
"""
from __future__ import annotations

import json
from pathlib import Path
import traceback

import tpu_v5e4_high_move_k2_search as case
import tpu_beam_search.beam_search_api as api

RESULTS = Path('/opt/tpu-beam-run/results')
path = Path(api.__file__)
source = path.read_text(encoding='utf-8')
needle = "        if np.any(errors[0]):\n            raise BeamDepthError(f'depth {number} failed its device acceptance checks')"
replacement = """        if np.any(errors[0]):
            import json as _json
            _controls, _epoch, _th_a, _th_b, _th_active = jax.device_get((
                attempt.candidates.streams.controls, attempt.candidates.streams.epoch,
                attempt.candidates.streams.threshold_a, attempt.candidates.streams.threshold_b,
                attempt.candidates.streams.threshold_active))
            _diag = {'errors': [np.asarray(x)[:, :, 0].tolist() for x in errors],
                     'stops': np.asarray(stops)[:, :, 0].tolist(),
                     'solved_control': np.asarray(solved_control)[:, :, 0].tolist(),
                     'bank_controls': np.asarray(_controls)[:, :, :, 0].tolist(),
                     'epochs': np.asarray(_epoch)[:, :, 0].tolist(),
                     'threshold_a': np.asarray(_th_a)[:, :, 0].tolist(),
                     'threshold_b': np.asarray(_th_b)[:, :, 0].tolist(),
                     'threshold_active': np.asarray(_th_active)[:, :, 0].tolist()}
            with open('/opt/tpu-beam-run/results/high-k2-controls.json', 'w') as _f:
                _json.dump(_diag, _f, indent=2)
            raise BeamDepthError(f'depth {number} failed its device acceptance checks')"""
assert source.count(needle) == 1
exec(compile(source.replace(needle, replacement), str(path), 'exec'), api.__dict__)
try:
    result = case.run(*case.fixture())
except Exception:
    result = {'status': 'failed', 'traceback': traceback.format_exc()}
    controls = RESULTS / 'high-k2-controls.json'
    if controls.exists():
        result['controls'] = json.loads(controls.read_text())
(RESULTS / 'high-k2-diagnostic.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
raise SystemExit(0 if result['status'] == 'passed' else 1)
