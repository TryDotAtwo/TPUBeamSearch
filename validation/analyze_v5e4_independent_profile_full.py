"""Count overlaps of S2 XLA-op intervals in the complete small traces.

XLA event intervals do not alone prove or disprove overlap inside a fused TPU
kernel. This measures only the named XLA Ops timestamps exposed by XProf.
"""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-d3845e29'
summary = {'status': 'parsed', 'scope': 'named S2 XLA Ops intervals, not inner-kernel hardware activity',
           'analyzer_sha256': sha256(Path(__file__).read_bytes()).hexdigest(), 'traces': {}}
for label, name in [('serial', 'pipeline-profile-small.tar.gz'),
                    ('independent', 'independent-profile-small.tar.gz')]:
    path = results / name
    with tarfile.open(path, 'r:gz') as archive:
        members = [m for m in archive.getmembers() if m.isfile() and m.name.endswith('.trace.json.gz')]
        if len(members) != 1:
            raise RuntimeError(f'expected one trace in {name}')
        data = archive.extractfile(members[0]).read()
    with gzip.GzipFile(fileobj=BytesIO(data)) as stream:
        events = json.load(stream)['traceEvents']
    processes, threads = {}, {}
    for event in events:
        if event.get('ph') != 'M':
            continue
        if event.get('name') == 'process_name':
            processes[event['pid']] = event.get('args', {}).get('name', '')
        elif event.get('name') == 'thread_name':
            threads[(event['pid'], event['tid'])] = event.get('args', {}).get('name', '')
    by_rank = defaultdict(list)
    by_name = defaultdict(lambda: defaultdict(int))
    for event in events:
        pid = event.get('pid')
        rank = processes.get(pid, '')
        op = event.get('name', '')
        if (event.get('ph') == 'X' and rank.startswith('/device:TPU:')
                and threads.get((pid, event.get('tid'))) == 'XLA Ops'
                and op.startswith('beam_stream2_immediate_hash_goal_tile128.')):
            start, duration = float(event['ts']), float(event.get('dur', 0))
            by_rank[rank].append((start, start + duration, op))
            by_name[rank][op] += 1
    ranks = []
    for rank, intervals in sorted(by_rank.items()):
        intervals.sort()
        overlaps, max_active, active, min_gap = 0, 0, [], None
        for start, end, name in intervals:
            active = [(other_end, other_name) for other_end, other_name in active if other_end > start]
            overlaps += len(active)
            active.append((end, name))
            max_active = max(max_active, len(active))
        for first, second in zip(intervals, intervals[1:]):
            gap = second[0] - first[1]
            min_gap = gap if min_gap is None else min(min_gap, gap)
        ranks.append({'rank': rank, 'total_s2_intervals': len(intervals),
                      'events_by_name': dict(sorted(by_name[rank].items())),
                      'overlapping_interval_pairs': overlaps, 'max_simultaneous_intervals': max_active,
                      'minimum_gap_us': min_gap})
    summary['traces'][label] = {'archive_sha256': sha256(path.read_bytes()).hexdigest(),
        'trace_sha256': sha256(data).hexdigest(), 'ranks': ranks}
    del events
    if len(ranks) != 4:
        raise RuntimeError(f'expected four rank traces in {name}')
output = results / 'independent-profile-full-analysis.json'
output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=2), flush=True)
