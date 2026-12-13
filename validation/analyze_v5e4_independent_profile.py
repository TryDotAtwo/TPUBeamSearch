"""Compare XLA-op time intervals; these are not a hardware-concurrency proof."""
from collections import defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path

ROOT = Path('/opt/tpu-beam-run')
report = {'status': 'parsing', 'analyzer_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
          'scope': 'rank 0 XLA Ops intervals; events can be nested or represent fused work, '
                   'so matching/overlapping intervals do not by themselves prove hardware concurrency',
          'traces': {}}
for label, folder in [('serial', 'fixed-depth-profile-small-d3845e29'),
                      ('independent', 'independent-profile-small-d3845e29')]:
    paths = list((ROOT / folder).rglob('*.trace.json.gz'))
    if len(paths) != 1:
        raise RuntimeError(f'expected one {label} trace, found {len(paths)}')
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
    selected = defaultdict(list)
    for event in events:
        pid = event.get('pid')
        name = event.get('name', '')
        if (event.get('ph') == 'X' and processes.get(pid) == '/device:TPU:0'
                and threads.get((pid, event.get('tid'))) == 'XLA Ops'
                and name.startswith('beam_stream2_immediate_hash_goal_tile128.')):
            ts = float(event['ts'])
            selected[name].append((ts, float(event.get('dur', 0))))
    entries = []
    for name, times in sorted(selected.items()):
        times.sort()
        entries.append({'name': name, 'count': len(times),
                        'first_three': [{'ts_us': t, 'dur_us': d} for t, d in times[:3]]})
    report['traces'][label] = {'trace_sha256': sha256(path.read_bytes()).hexdigest(), 's2_ops': entries}
    del events
    if not entries:
        raise RuntimeError(f'no S2 op intervals in {label} trace')
report['status'] = 'parsed'
output = ROOT / 'results/independent-profile-analysis.json'
output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2), flush=True)
