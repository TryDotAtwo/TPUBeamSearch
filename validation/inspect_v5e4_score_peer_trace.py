"""Inspect a bounded, possibly truncated physical S1/S3 trace."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / '.local/ijson'))
import ijson

results = root / 'test_results/v5e4-flex-74ac03d1'
report = json.loads((results / 'score-peer-safe-trace.json').read_text())
archive_path = results / 'score-peer-safe-profile-score-peer-safe-trace.tar.gz'
digest = sha256()
with archive_path.open('rb') as stream:
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
assert digest.hexdigest() == report['runs']['scatter']['profile']['sha256']
assert report['status'] == 'passed' and report['split_peer_score_overlap']

events, event_count = [], 0
with tarfile.open(archive_path, 'r:gz') as archive:
    for member in archive:
        if not member.name.endswith('.trace.json.gz'):
            continue
        with gzip.GzipFile(fileobj=archive.extractfile(member)) as stream:
            for event in ijson.items(stream, 'traceEvents.item', use_float=True):
                event_count += 1
                name = event.get('name', '')
                source = str(event.get('args', {}).get('source', ''))
                if (name in ('process_name', 'thread_name') or
                    name.startswith(('beam_split_peer_start', 'beam_split_peer_done')) or
                    source.endswith('/stream1_fp16_bitround.py:44')):
                    events.append(event)
        break
    else:
        raise AssertionError('profile has no Chrome trace')

processes = {e['pid']: e.get('args', {}).get('name') for e in events if e.get('name') == 'process_name'}
threads = {(e['pid'], e['tid']): e.get('args', {}).get('name')
           for e in events if e.get('name') == 'thread_name'}
chips = {}
for pid, name in processes.items():
    if not str(name).startswith('/device:TPU:'):
        continue
    ops = [e for e in events if e.get('pid') == pid and e.get('ph') == 'X'
           and threads.get((pid, e.get('tid'))) == 'XLA Ops']
    starts = sorted((e for e in ops if e.get('name', '').startswith('beam_split_peer_start')), key=lambda e: e['ts'])
    dones = sorted((e for e in ops if e.get('name', '').startswith('beam_split_peer_done')), key=lambda e: e['ts'])
    matrix = [e for e in ops if str(e.get('args', {}).get('source', '')).endswith('/stream1_fp16_bitround.py:44')
              and e.get('args', {}).get('hlo_category') == 'convolution fusion']
    suffixes = {e['name'].removeprefix('beam_split_peer_start') for e in starts}
    assert suffixes == {e['name'].removeprefix('beam_split_peer_done') for e in dones}
    between = []
    for suffix in suffixes:
        a = [e for e in starts if e['name'] == 'beam_split_peer_start' + suffix]
        b = [e for e in dones if e['name'] == 'beam_split_peer_done' + suffix]
        for start, done in zip(a, b, strict=True):
            between.append(sum(start['ts'] + start['dur'] <= event['ts'] and
                               event['ts'] + event['dur'] <= done['ts'] for event in matrix))
    chips[name] = {'starts': len(starts), 'waits': len(dones), 'matrix_ops': len(matrix),
                   'max_matrix_ops_between_paired_start_and_wait': max(between, default=0)}
assert set(chips) == {f'/device:TPU:{i}' for i in range(4)}
assert all(chip['starts'] < 3 * report['rings_per_score_group'] for chip in chips.values())
result = {'status': 'inconclusive', 'reason': 'capture shows fewer ring epochs than a score group requires',
          'trace_event_count': event_count, 'rings_per_score_group': report['rings_per_score_group'],
          'chips': chips, 'profile_sha256': digest.hexdigest(),
          'interpretation': 'no conclusion about physical DMA activity or S1/S3 overlap',
          'analyzer_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'score-peer-safe-trace-analysis.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
