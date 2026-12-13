"""Summarize TPU XLA trace names and metadata without assuming HLO names."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
with gzip.open(path, 'rt', encoding='utf-8') as stream:
    events = json.load(stream)['traceEvents']
processes, threads = {}, {}
for event in events:
    if event.get('ph') == 'M' and event.get('name') == 'process_name':
        processes[event['pid']] = event.get('args', {}).get('name', '')
    if event.get('ph') == 'M' and event.get('name') == 'thread_name':
        threads[(event['pid'], event['tid'])] = event.get('args', {}).get('name', '')

rows = [e for e in events if e.get('ph') == 'X'
        and processes.get(e.get('pid')) == '/device:TPU:0'
        and threads.get((e.get('pid'), e.get('tid'))) == 'XLA Ops']
counts = Counter(e.get('name', '') for e in rows)
durations = Counter()
for event in rows:
    durations[event.get('name', '')] += float(event.get('dur', 0))
model_rows = [e for e in rows if 'stream1_' in e.get('args', {}).get('source_stack', '')]
source_counts = Counter(e.get('args', {}).get('source', '') for e in model_rows)
model_names = Counter((e.get('name', ''), e.get('args', {}).get('hlo_category', ''),
                       e.get('args', {}).get('source', '')) for e in model_rows)
print(json.dumps({'rows': len(rows), 'top_by_count': counts.most_common(35),
                  'top_by_total_duration': durations.most_common(35),
                  'thread_names': sorted(set(threads.values())),
                  'model_source_stack_matches': len(model_rows),
                  'model_source_counts': source_counts.most_common(25),
                  'model_event_names': model_names.most_common(35),
                  'model_samples': [{'name': e.get('name'), 'dur': e.get('dur'),
                                     'source': e.get('args', {}).get('source'),
                                     'tf_op': e.get('args', {}).get('tf_op'),
                                     'category': e.get('args', {}).get('hlo_category')}
                                    for e in model_rows[:15]]}, indent=2))
