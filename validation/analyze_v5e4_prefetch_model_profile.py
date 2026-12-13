"""Inspect model-dot and S2 XLA intervals; not a hardware pipeline proof."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path

ROOT = Path('/opt/tpu-beam-run')
report = {'status': 'parsed', 'scope': 'XLA Ops event names and intervals; dot events are a heuristic '
          'for model work and may be nested or fused, not a hardware overlap proof',
          'analyzer_sha256': sha256(Path(__file__).read_bytes()).hexdigest(), 'traces': {}}
for label in ('serial', 'prefetch'):
    profile = ROOT / ('prefetch-model-profile-' + label + '-d3845e29')
    paths = list(profile.rglob('*.trace.json.gz'))
    if len(paths) != 1:
        raise RuntimeError(f'expected one trace for {label}')
    path = paths[0]
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        events = json.load(stream)['traceEvents']
    processes, threads = {}, {}
    for event in events:
        if event.get('ph') != 'M':
            continue
        if event.get('name') == 'process_name':
            processes[event['pid']] = event.get('args', {}).get('name', '')
        elif event.get('name') == 'thread_name':
            threads[(event['pid'], event['tid'])] = event.get('args', {}).get('name', '')
    rows = defaultdict(lambda: {'total': 0, 'names': Counter(), 'dots': [], 's2': []})
    for event in events:
        pid = event.get('pid')
        rank = processes.get(pid, '')
        if (event.get('ph') != 'X' or not rank.startswith('/device:TPU:')
                or threads.get((pid, event.get('tid'))) != 'XLA Ops'):
            continue
        name = event.get('name', '')
        row = rows[rank]
        row['total'] += 1
        if 'dot' in name.lower() or 'matmul' in name.lower():
            row['names'][name] += 1
            row['dots'].append((float(event['ts']), float(event['ts']) + float(event.get('dur', 0))))
        elif name.startswith('beam_stream2_immediate_hash_goal_tile128.'):
            row['names'][name] += 1
            row['s2'].append((float(event['ts']), float(event['ts']) + float(event.get('dur', 0))))
    result = []
    for rank, row in sorted(rows.items()):
        overlap = sum(1 for a, b in row['dots'] for c, d in row['s2'] if min(b, d) > max(a, c))
        result.append({'rank': rank, 'xla_ops_events': row['total'],
            'dot_event_count': len(row['dots']), 's2_event_count': len(row['s2']),
            'dot_s2_overlapping_pairs': overlap, 'names': dict(row['names'].most_common(40))})
    if len(result) != 4:
        raise RuntimeError('expected four traced TPU devices')
    report['traces'][label] = {'trace_sha256': sha256(path.read_bytes()).hexdigest(), 'ranks': result}
    del events
output = ROOT / 'results/prefetch-model-profile-analysis.json'
output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2), flush=True)
