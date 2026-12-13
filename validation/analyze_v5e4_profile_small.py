"""Summarize the TPU rows in a JAX Chrome trace without inferring critical path.

Summed durations are inclusive and may include nested events; the raw trace is
needed for overlap/critical-path analysis.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path

ROOT = Path('/opt/tpu-beam-run')
profile = ROOT / 'fixed-depth-profile-small-d3845e29'
paths = list(profile.rglob('*.trace.json.gz'))
if len(paths) != 1:
    raise RuntimeError(f'expected one trace JSON, found {len(paths)}')
path = paths[0]
with gzip.open(path, 'rt', encoding='utf-8') as f:
    trace = json.load(f)
events = trace['traceEvents']
processes, threads = {}, {}
for e in events:
    if e.get('ph') != 'M':
        continue
    if e.get('name') == 'process_name':
        processes[e['pid']] = e.get('args', {}).get('name', '')
    elif e.get('name') == 'thread_name':
        threads[(e['pid'], e['tid'])] = e.get('args', {}).get('name', '')
results = defaultdict(lambda: {'count': Counter(), 'duration_us': Counter(), 'span_start_us': None,
                                'span_end_us': None})
for e in events:
    pid = e.get('pid')
    name = processes.get(pid, '')
    if not name.startswith('/device:TPU:') or e.get('ph') != 'X':
        continue
    row = threads.get((pid, e.get('tid')), str(e.get('tid')))
    result = results[(name, row)]
    operation = e.get('name', '')
    dur = max(float(e.get('dur', 0)), 0)
    ts = float(e.get('ts', 0))
    result['count'][operation] += 1
    result['duration_us'][operation] += dur
    result['span_start_us'] = min(result['span_start_us'], ts) if result['span_start_us'] is not None else ts
    result['span_end_us'] = max(result['span_end_us'], ts + dur) if result['span_end_us'] is not None else ts + dur
rows = []
for (device, row), values in sorted(results.items()):
    ranked = values['duration_us'].most_common(30)
    rows.append({'device': device, 'row': row, 'event_count': sum(values['count'].values()),
                 'span_us': values['span_end_us'] - values['span_start_us'],
                 'sum_inclusive_duration_us': sum(values['duration_us'].values()),
                 'top': [{'name': name, 'duration_us': duration, 'count': values['count'][name]}
                         for name, duration in ranked]})
result = {'status': 'parsed', 'trace_sha256': sha256(path.read_bytes()).hexdigest(),
          'analyzer_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
          'scope': 'inclusive trace event durations; rows may contain nested events', 'rows': rows}
output = ROOT / 'results/pipeline-profile-small-analysis.json'
output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': result['status'], 'rows': len(rows),
                  'devices': sorted({row['device'] for row in rows})}, indent=2), flush=True)
