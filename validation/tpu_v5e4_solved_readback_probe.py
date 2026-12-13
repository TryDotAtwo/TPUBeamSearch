"""Run a real trained search while auditing explicit solved-array readbacks."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import runpy
import sys
import traceback

import jax
import numpy as np

root = Path('/opt/tpu-beam-run')
work = Path(__file__).resolve().parents[1]
results = root / 'results'
output = results / 'solved-readback-probe.json'
search_output = results / 'solved-readback-trained.json'
if output.exists() or search_output.exists():
    raise FileExistsError('use a new probe output')
report = {'status': 'initializing', 'scope': 'explicit jax.device_get calls for solved records '
          'in one physical four-v5e trained search', 'controls': [], 'solved_readbacks': []}
original_get = jax.device_get


def audited_get(value):
    leaves = jax.tree.leaves(value)
    is_solved = [x for x in leaves if getattr(x, 'shape', None) == (4, 10, 1024)
                 and getattr(x, 'dtype', None) == np.uint32]
    result = original_get(value)
    if (isinstance(value, tuple) and len(value) == 4
            and getattr(value[-1], 'shape', None) == (4, 4, 128)):
        counts = np.asarray(result[-1])[:, 0, 0].astype(int).tolist()
        report['controls'].append(counts)
    if is_solved:
        report['solved_readbacks'].append({'arrays': len(is_solved),
            'latest_attempted_counts': report['controls'][-1] if report['controls'] else None})
    return result


try:
    devices = jax.local_devices(backend='tpu')
    assert jax.process_count() == 1 and len(devices) == len(set(devices)) == 4
    assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
    api_path = work / 'src/tpu_beam_search/beam_search_api.py'
    report.update(runtime={'jax': jax.__version__, 'jaxlib': version('jaxlib'),
        'libtpu': version('libtpu'),
        'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
        source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), api_path)})
    jax.device_get = audited_get
    sys.argv = ['tpu_beam_search.cli', '--weights', str(root / 'model/weights'),
        '--puzzle-info', str(root / 'model/puzzle_info.json'),
        '--scramble=U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F',
        '--beam', '16384', '--max-depth', '26', '--parent-batch', '4',
        '--inference-batch', '128', '--bank-capacity', '8192', '--resident-shards', '2',
        '--scoring-precision', 'fp16_precise', '--experimental-ring-slots', '4',
        '--experimental-live-schedule', '--experimental-tiled-transport', '--experimental-async-history',
        '--experimental-pipeline-tiles', '--experimental-independent-s2',
        '--experimental-prefetch-score-groups', '--experimental-scatter-histogram',
        '--zobrist-scheme', 'numpy', '--seed', '20261115', '--output', str(search_output)]
    runpy.run_module('tpu_beam_search.cli', run_name='__main__')
    jax.device_get = original_get
    actual = json.loads(search_output.read_text())
    reference = json.loads((results / 'hist-trained.json').read_text())
    assert actual == reference and actual['depth'] == 20
    assert len(report['controls']) == 20
    assert all(not any(counts) for counts in report['controls'][:-1])
    assert any(report['controls'][-1])
    assert report['solved_readbacks'] == [{'arrays': 1,
        'latest_attempted_counts': report['controls'][-1]}]
    report.update(result_identical_to_reference=True, search_sha256=sha256(search_output.read_bytes()).hexdigest(),
                  reference_sha256=sha256((results / 'hist-trained.json').read_bytes()).hexdigest())
    report['status'] = 'passed'
except BaseException:
    report['status'] = 'failed'
    report['traceback'] = traceback.format_exc()
    raise
finally:
    jax.device_get = original_get
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
