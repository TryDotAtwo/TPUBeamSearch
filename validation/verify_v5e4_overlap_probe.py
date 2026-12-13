"""Check the four-chip local-append/peer-transport experiment and trace scope."""
from collections import defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
base = json.loads((root / 'test_results/v5e4-flex-package-74ac03d1.json').read_text())
package = json.loads((root / 'test_results/v5e4-overlap-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
names = ['overlap-local-transport.json', 'overlap-local-transport.exit',
         'overlap-local-transport-source-check.log',
         'overlap-local-transport-profile-separate.tar.gz', 'overlap-local-transport-profile-fused.tar.gz']
for name in names:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation']
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256']
assert (results / 'overlap-local-transport.exit').read_text().strip() == '0'
archive_path = root / '.local/tpubeam-overlap-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / 'overlap-local-transport-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest
report = json.loads((results / names[0]).read_text())
assert report['status'] == 'passed' and report['capacity'] == 4096 and report['epochs'] == 3
devices = report['runtime']['devices']
assert len(devices) == 4 and {d['id'] for d in devices} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
assert [case['case'] for case in report['cases']] == ['balanced', 'asymmetric_empty', 'overflow']
assert all(all(value is True for key, value in case.items() if key != 'case') for case in report['cases'])
sources = {Path(name).name: digest for name, digest in (base['files'] | package['files']).items()}
for name, digest in report['source_sha256'].items():
    assert sources[name] == digest, name
trace_summaries = {}
for label in ('separate', 'fused'):
    run = report['runs'][label]
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 7
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    path = results / f'overlap-local-transport-profile-{label}.tar.gz'
    assert run['profile']['status'] == 'captured'
    assert sha256(path.read_bytes()).hexdigest() == run['profile']['sha256']
    with tarfile.open(path, 'r:gz') as archive:
        members = [x for x in archive.getmembers() if x.isfile() and x.name.endswith('.trace.json.gz')]
        assert len(members) == 1
        events = json.loads(gzip.decompress(archive.extractfile(members[0]).read()))['traceEvents']
    processes = {x['pid']: x.get('args', {}).get('name', '') for x in events
                 if x.get('ph') == 'M' and x.get('name') == 'process_name'}
    threads = {(x['pid'], x['tid']): x.get('args', {}).get('name', '') for x in events
               if x.get('ph') == 'M' and x.get('name') == 'thread_name'}
    ranks = defaultdict(lambda: {'append': [], 'exchange': [], 'fused': []})
    for event in events:
        pid = event.get('pid')
        rank = processes.get(pid, '')
        if (event.get('ph') != 'X' or not rank.startswith('/device:TPU:')
                or threads.get((pid, event.get('tid'))) != 'XLA Ops'):
            continue
        name = event.get('name', '')
        prefixes = {'append': 'beam_collector_resident_append.',
                    'exchange': 'beam_stream3_tiled_variable_count_exchange.',
                    'fused': 'beam_overlap_local_append_with_peer_dma.'}
        for kind, prefix in prefixes.items():
            if name.startswith(prefix):
                start = float(event['ts'])
                ranks[rank][kind].append((start, start + float(event.get('dur', 0))))
    assert len(ranks) == 4
    rows = []
    for rank, row in sorted(ranks.items()):
        pairs = sum(min(b, d) > max(a, c) for a, b in row['append'] for c, d in row['exchange'])
        if label == 'separate':
            assert len(row['append']) == len(row['exchange']) == 3
        else:
            assert len(row['fused']) == 3
        rows.append({'rank': rank, 'append_intervals': len(row['append']),
                     'exchange_intervals': len(row['exchange']), 'fused_intervals': len(row['fused']),
                     'separate_xla_overlapping_pairs': pairs})
    trace_summaries[label] = rows
receipt = {'status': 'verified', 'scope': report['scope'], 'physical_chips': 4,
           'median_seconds': {name: run['median_seconds'] for name, run in report['runs'].items()},
           'xla_ops_intervals': trace_summaries,
           'trace_limit': 'fused Pallas body is one XLA event; its DMA and compute engine overlap is not visible',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'overlap-local-transport-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
