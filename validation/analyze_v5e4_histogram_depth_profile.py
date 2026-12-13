"""Stream large XProf traces and rank XLA-op durations on each physical chip."""
from collections import defaultdict
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
import re
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
profile_log = (results / 'histogram-depth-profile.log').read_text()
profile = json.loads(profile_log[profile_log.index('{\n  "status"'):])
assert profile['status'] == 'passed' and profile['results_identical_all_returned_arrays']
manifest = json.loads((results / 'direct-download-manifest.json').read_text())


def events(stream):
    marker = '"traceEvents":['
    decoder = json.JSONDecoder()
    buffer = stream.read(1 << 20)
    start = buffer.find(marker)
    if start < 0:
        raise ValueError('traceEvents header not found')
    position = start + len(marker)
    while True:
        while position < len(buffer) and buffer[position] in ' \t\r\n,':
            position += 1
        if position < len(buffer) and buffer[position] == ']':
            return
        try:
            event, position = decoder.raw_decode(buffer, position)
        except json.JSONDecodeError:
            remainder = buffer[position:]
            block = stream.read(1 << 20)
            if not block:
                raise ValueError('truncated trace')
            buffer, position = remainder + block, 0
            continue
        yield event
        if position > (1 << 20):
            buffer, position = buffer[position:], 0


result = {'status': 'parsed', 'scope': 'summed XLA Ops event durations by device; events can overlap '
          'or nest and are not an end-to-end critical path or hardware-engine timeline', 'traces': {}}
for label in ('baseline', 'scatter'):
    name = f'histogram-depth-profile-{label}.tar.gz'
    path = results / name
    digest = sha256(path.read_bytes()).hexdigest()
    assert digest == profile['profiles'][label]['sha256']
    assert manifest[name]['status'] == 'downloaded' and manifest[name]['sha256'] == digest
    processes, threads = {}, {}
    ranks = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    total_events = 0
    with tarfile.open(path, 'r:gz') as archive:
        members = [m for m in archive.getmembers() if m.isfile() and m.name.endswith('.trace.json.gz')]
        assert len(members) == 1
        with gzip.GzipFile(fileobj=archive.extractfile(members[0])) as compressed:
            with io.TextIOWrapper(compressed, encoding='utf-8') as stream:
                for event in events(stream):
                    if event.get('ph') == 'M':
                        if event.get('name') == 'process_name':
                            processes[event['pid']] = event.get('args', {}).get('name', '')
                        elif event.get('name') == 'thread_name':
                            threads[(event['pid'], event['tid'])] = event.get('args', {}).get('name', '')
                        continue
                    pid = event.get('pid')
                    rank = processes.get(pid, '')
                    if (event.get('ph') != 'X' or not rank.startswith('/device:TPU:')
                            or threads.get((pid, event.get('tid'))) != 'XLA Ops'):
                        continue
                    total_events += 1
                    op = re.sub(r'\.\d+$', '', event.get('name', ''))
                    data = ranks[rank][op]
                    data[0] += 1
                    data[1] += float(event.get('dur', 0))
    assert len(ranks) == 4 and total_events > 0
    rows = []
    for rank, operations in sorted(ranks.items()):
        ordered = sorted(operations.items(), key=lambda x: x[1][1], reverse=True)
        rows.append({'rank': rank, 'top_operations': [
            {'name': name, 'events': int(value[0]), 'summed_seconds': value[1] / 1e6}
            for name, value in ordered[:30]]})
    result['traces'][label] = {'archive_sha256': digest, 'xla_events': total_events, 'ranks': rows}
result['analyzer_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
out = results / 'histogram-depth-profile-analysis.json'
out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
for label, trace in result['traces'].items():
    print(label, trace['xla_events'])
    for row in trace['ranks']:
        print(row['rank'], row['top_operations'][:8])
