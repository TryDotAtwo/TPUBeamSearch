"""Summarize measured host overlap without claiming device DMA overlap."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for name in ('async-medium', 'async-large'):
    report = json.loads((root / 'test_results/v5e4-flex-d3845e29' / (name + '.json')).read_text())
    print(name, report['status'])
    for run in report['runs']:
        if not run['async_history']:
            continue
        active = {}
        workers, waits = [], []
        for event in run['host_events']:
            thread, kind, now = event['thread'], event['name'], event['ns']
            if kind in ('history_commit_start', 'depth_control_wait_start'):
                active[(thread, kind)] = now
            elif kind == 'history_commit_end':
                workers.append((active.pop((thread, 'history_commit_start')), now, thread))
            elif kind == 'depth_control_wait_end':
                waits.append((active.pop((thread, 'depth_control_wait_start')), now))
        overlap = sum(max(0, min(b, d) - max(a, c))
                      for a, b, thread in workers if thread != 'MainThread' for c, d in waits)
        print(run['case'], 'worker_seconds', sum(b-a for a, b, _ in workers)/1e9,
              'worker_overlaps_main_control_wait_seconds', overlap/1e9)
