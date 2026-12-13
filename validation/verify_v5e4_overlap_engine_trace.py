"""Verify source provenance and report what the recorded device trace exposes."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile


root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
base = json.loads((root / 'test_results/v5e4-flex-package-74ac03d1.json').read_text())
integrated = json.loads((root / 'test_results/v5e4-integrated-overlap-package-74ac03d1.json').read_text())
package = json.loads((root / 'test_results/v5e4-overlap-engine-trace-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
names = ['overlap-engine-trace-stage', 'overlap-engine-trace.exit',
         'overlap-engine-trace-source-check.log', 'overlap-engine-trace.json']
names += [f'overlap-engine-trace-profile-{label}.tar.gz' for label in ('separate', 'fused')]
for name in names:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
assert (results / names[0]).read_text().strip() == 'complete'
assert (results / names[1]).read_text().strip() == '0'
archive_path = root / '.local/tpubeam-overlap-engine-trace-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / names[2]).read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name

report = json.loads((results / 'overlap-engine-trace.json').read_text())
assert report['status'] == 'passed' and report['capacity'] == 4096 and report['epochs'] == 3
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
assert [case['case'] for case in report['cases']] == ['balanced', 'asymmetric_empty', 'overflow']
assert all(case['source_and_destination_arrays_match'] and case['wire_matches_numpy']
           and case['banks_match_numpy'] for case in report['cases'])
sources = base['files'] | integrated['files'] | package['files']
by_name = {Path(name).name: digest for name, digest in sources.items()}
for name, digest in report['source_sha256'].items():
    assert by_name[name] == digest, name

summaries = {}
for label in ('separate', 'fused'):
    run = report['runs'][label]
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 7
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert run['profile']['status'] == 'captured'
    path = results / f'overlap-engine-trace-profile-{label}.tar.gz'
    assert sha256(path.read_bytes()).hexdigest() == run['profile']['sha256']
    with tarfile.open(path, 'r:gz') as archive:
        trace_members = [m for m in archive.getmembers() if m.name.endswith('.trace.json.gz')]
        xplane_members = [m for m in archive.getmembers() if m.name.endswith('.xplane.pb')]
        assert len(trace_members) == len(xplane_members) == 1
        events = json.loads(gzip.decompress(archive.extractfile(trace_members[0]).read()))['traceEvents']
    processes = {event['pid']: event.get('args', {}).get('name') for event in events
                 if event.get('name') == 'process_name'}
    threads = {(event['pid'], event['tid']): event.get('args', {}).get('name') for event in events
               if event.get('name') == 'thread_name'}
    device_pids = {pid: name for pid, name in processes.items() if str(name).startswith('/device:TPU:')}
    assert set(device_pids.values()) == {f'/device:TPU:{rank}' for rank in range(4)}
    counts = Counter((event.get('pid'), event.get('tid')) for event in events if event.get('ph') == 'X')
    chips = {}
    for pid, device in device_pids.items():
        lanes = {name: counts[pid, tid] for (owner, tid), name in threads.items() if owner == pid}
        assert lanes['Tensor Core Sync Flag'] > 0 and lanes['XLA Ops'] > 0
        chips[device] = lanes
    summaries[label] = {'median_seconds': run['median_seconds'], 'lanes_by_chip': chips}

receipt = {'status': 'verified', 'physical_chips': 4,
           'scope': 'profile of an isolated local append plus peer transfer component',
           'profiles': summaries,
           'interpretation': 'synchronization events exist, but these traces do not identify independent '
                             'VPU and DMA engine activity lanes; physical engine overlap is unproven',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'overlap-engine-trace-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
