"""Inspect XLA intervals between the split-peer start and completion calls."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile


root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / '.local/ijson'))
import ijson

results = root / 'test_results/v5e4-flex-c17ea904'
report = json.loads((results / 'split-local-trace.json').read_text())
archive_path = results / 's2-prefetch-profile-split-local-trace.tar.gz'
digest = sha256()
with archive_path.open('rb') as stream:
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
assert digest.hexdigest() == report['runs']['scatter']['profile']['sha256']
assert report['status'] == 'passed' and report['split_local_overlap']
assert report['rings_per_score_group'] == 1 and report['parent_capacity_per_rank'] == 64
events, event_count = [], 0
prefixes = ('beam_split_peer_start', 'beam_split_peer_done',
            'beam_stream2_immediate_hash_goal', 'beam_collector_partition_scatter')
with tarfile.open(archive_path, 'r:gz') as archive:
    for member in archive:
        if not member.name.endswith('.trace.json.gz'):
            continue
        with gzip.GzipFile(fileobj=archive.extractfile(member)) as stream:
            for event in ijson.items(stream, 'traceEvents.item', use_float=True):
                event_count += 1
                name = event.get('name', '')
                if name in ('process_name', 'thread_name') or name.startswith(prefixes):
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
    starts = sorted((e for e in ops if e['name'].startswith('beam_split_peer_start')), key=lambda e: e['ts'])
    dones = sorted((e for e in ops if e['name'].startswith('beam_split_peer_done')), key=lambda e: e['ts'])
    hashes = [e for e in ops if e['name'].startswith('beam_stream2_immediate_hash_goal')]
    scatters = [e for e in ops if e['name'].startswith('beam_collector_partition_scatter')]
    suffixes = {e['name'].removeprefix('beam_split_peer_start') for e in starts}
    intervals = []
    for suffix in suffixes:
        begin = [e for e in starts if e['name'] == 'beam_split_peer_start' + suffix]
        finish = [e for e in dones if e['name'] == 'beam_split_peer_done' + suffix]
        for start, done in zip(begin, finish):
            assert start['ts'] + start['dur'] <= done['ts']
            count = lambda values: sum(start['ts'] + start['dur'] <= e['ts'] and
                                       e['ts'] + e['dur'] <= done['ts'] for e in values)
            intervals.append({'hash_goal': count(hashes), 'collector_scatter': count(scatters)})
    chips[name] = {'starts': len(starts), 'waits': len(dones), 'paired_epochs': len(intervals),
        'hash_goal_ops': len(hashes), 'collector_scatter_ops': len(scatters),
        'max_hash_goal_between_start_wait': max((x['hash_goal'] for x in intervals), default=0),
        'max_collector_scatter_between_start_wait': max((x['collector_scatter'] for x in intervals), default=0)}
assert set(chips) == {f'/device:TPU:{i}' for i in range(4)}
if all(c['max_hash_goal_between_start_wait'] and c['max_collector_scatter_between_start_wait']
       for c in chips.values()):
    status = 's2_and_local_scatter_between_start_and_wait_on_every_chip'
elif all(c['paired_epochs'] >= 6 for c in chips.values()):
    status = 'one_or_more_operations_not_observed_between_pairs_on_some_chips'
else:
    status = 'inconclusive_insufficient_complete_pairs'
result = {'status': status, 'trace_event_count': event_count, 'chips': chips,
          'profile_sha256': digest.hexdigest(),
          'interpretation': 'XLA operation intervals; physical ICI DMA-engine occupancy is not measured',
          'analyzer_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'split-local-trace-analysis.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
