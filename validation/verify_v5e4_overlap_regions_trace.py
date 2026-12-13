"""Check the instrumented four-v5e trace and its narrowly scoped conclusions."""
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
package = json.loads((root / 'test_results/v5e4-overlap-regions-trace-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
names = ['overlap-regions-trace-stage', 'overlap-regions-trace.exit',
         'overlap-regions-trace-source-check.log', 'overlap-regions-trace.json']
names += [f'overlap-regions-trace-profile-{label}.tar.gz' for label in ('separate', 'fused')]
for name in names:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
assert (results / names[0]).read_text().strip() == 'complete'
assert (results / names[1]).read_text().strip() == '0'
archive_path = root / '.local/tpubeam-overlap-regions-trace-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert package['unannotated_source_sha256'] == integrated['files'][
    'src/tpu_beam_search/beam_overlap_local_transport.py']
assert set((results / names[2]).read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name
report = json.loads((results / 'overlap-regions-trace.json').read_text())
assert report['status'] == 'passed' and report['capacity'] == 4096 and report['epochs'] == 3
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
assert [c['case'] for c in report['cases']] == ['balanced', 'asymmetric_empty', 'overflow']
assert all(c['source_and_destination_arrays_match'] and c['wire_matches_numpy']
           and c['banks_match_numpy'] for c in report['cases'])
sources = base['files'] | integrated['files'] | package['files']
by_name = {Path(name).name: digest for name, digest in sources.items()}
for name, digest in report['source_sha256'].items():
    assert by_name[name] == digest, name

details = {}
for label in ('separate', 'fused'):
    run = report['runs'][label]
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 7
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert run['profile']['status'] == 'captured'
    path = results / f'overlap-regions-trace-profile-{label}.tar.gz'
    assert sha256(path.read_bytes()).hexdigest() == run['profile']['sha256']
    with tarfile.open(path, 'r:gz') as archive:
        traces = [m for m in archive.getmembers() if m.name.endswith('.trace.json.gz')]
        assert len(traces) == 1
        assert len([m for m in archive.getmembers() if m.name.endswith('.xplane.pb')]) == 1
        events = json.loads(gzip.decompress(archive.extractfile(traces[0]).read()))['traceEvents']
    processes = {e['pid']: e.get('args', {}).get('name') for e in events if e.get('name') == 'process_name'}
    threads = {(e['pid'], e['tid']): e.get('args', {}).get('name') for e in events if e.get('name') == 'thread_name'}
    pids = {pid: name for pid, name in processes.items() if str(name).startswith('/device:TPU:')}
    assert set(pids.values()) == {f'/device:TPU:{i}' for i in range(4)}
    chips = {}
    for pid, chip in pids.items():
        relevant = [e for e in events if e.get('pid') == pid and e.get('ph') == 'X']
        lanes = Counter(threads.get((pid, e.get('tid'))) for e in relevant)
        assert lanes['Tensor Core'] > 0 and lanes['Tensor Core Sync Flag'] > 0
        data = {'tensor_core_marker_events': lanes['Tensor Core'],
                'sync_events': lanes['Tensor Core Sync Flag'], 'counter_events': lanes['_counters_']}
        if label == 'fused':
            tags = ('beam_peer_start', 'beam_local_append', 'beam_peer_wait')
            scopes = sorted((e for e in relevant if e.get('name') in tags), key=lambda e: e['ts'])
            assert len(scopes) == 27 and tuple(e['name'] for e in scopes) == tags * 9
            for start, local, wait in zip(scopes[::3], scopes[1::3], scopes[2::3], strict=True):
                assert start['ts'] + start['dur'] <= local['ts'] + 1e-5
                assert local['ts'] + local['dur'] <= wait['ts'] + 1e-5
            local_durations = [e['dur'] for e in scopes if e['name'] == 'beam_local_append']
            assert sum(d > 1 for d in local_durations) == 3
            data.update(scope_triplets=len(scopes) // 3,
                        active_local_scope_microseconds=[d for d in local_durations if d > 1])
        chips[chip] = data
    details[label] = {'median_seconds': run['median_seconds'], 'chips': chips}

receipt = {'status': 'verified', 'physical_chips': 4,
           'scope': 'instrumented isolated 4096-record local append/peer transfer component',
           'profiles': details,
           'interpretation': 'the marked peer-start, local-append and peer-wait regions execute in '
                             'that order; the trace does not time the ICI DMA engine itself and '
                             'does not establish concurrent physical engine activity',
           'timing_limit': 'profiling instrumentation changes the executable and timings',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'overlap-regions-trace-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
