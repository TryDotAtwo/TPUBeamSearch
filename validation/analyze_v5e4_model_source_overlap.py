"""Compare source-identified model matrix and S2 XLA intervals, per TPU."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-flex-d3845e29'
report = {'status': 'parsed', 'scope': 'XLA Ops intervals only: model matrix operations identified '
          'by source stream1_fp16_bitround.py:44 and convolution fusion category; '
          'not a hardware engine timeline or full pipeline proof',
          'analyzer_sha256': sha256(Path(__file__).read_bytes()).hexdigest(), 'traces': {}}
for label in ('serial', 'prefetch'):
    archive_path = RESULTS / f'prefetch-model-profile-{label}.tar.gz'
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = [x for x in archive.getmembers() if x.isfile() and x.name.endswith('.trace.json.gz')]
        assert len(members) == 1
        raw = archive.extractfile(members[0]).read()
    with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
        events = json.load(stream)['traceEvents']
    processes, threads = {}, {}
    for event in events:
        if event.get('ph') != 'M':
            continue
        if event.get('name') == 'process_name':
            processes[event['pid']] = event.get('args', {}).get('name', '')
        elif event.get('name') == 'thread_name':
            threads[(event['pid'], event['tid'])] = event.get('args', {}).get('name', '')
    ranks = defaultdict(lambda: {'model': [], 's2': []})
    for event in events:
        pid = event.get('pid')
        rank = processes.get(pid, '')
        if (event.get('ph') != 'X' or not rank.startswith('/device:TPU:')
                or threads.get((pid, event.get('tid'))) != 'XLA Ops'):
            continue
        args = event.get('args', {})
        if (args.get('source', '').endswith('/stream1_fp16_bitround.py:44')
                and args.get('hlo_category') == 'convolution fusion'):
            kind = 'model'
        elif event.get('name', '').startswith('beam_stream2_immediate_hash_goal_tile128.'):
            kind = 's2'
        else:
            continue
        start = float(event['ts'])
        ranks[rank][kind].append((start, start + float(event.get('dur', 0))))
    result = []
    for rank, row in sorted(ranks.items()):
        pairs = sum(1 for a, b in row['model'] for c, d in row['s2'] if min(b, d) > max(a, c))
        result.append({'rank': rank, 'model_matrix_intervals': len(row['model']),
                       's2_intervals': len(row['s2']), 'overlapping_pairs': pairs})
    assert len(result) == 4 and all(x['model_matrix_intervals'] and x['s2_intervals'] for x in result)
    report['traces'][label] = {'archive_sha256': sha256(archive_path.read_bytes()).hexdigest(),
                               'trace_sha256': sha256(raw).hexdigest(), 'ranks': result}
    del events
output = RESULTS / 'prefetch-model-source-overlap.json'
output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
