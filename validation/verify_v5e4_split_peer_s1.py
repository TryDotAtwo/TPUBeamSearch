"""Verify source-pinned physical peer exchange with a trained S1 group."""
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
package = json.loads((root / 'test_results/v5e4-split-peer-s1-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
reference = json.loads((results / 'split-dma-s1.json').read_text())
labels = ('existing_tiled', 'split_peer_s1')
names = ['split-peer-s1-stage', 'split-peer-s1.exit', 'split-peer-s1-source-check.log',
         'split-peer-s1.json'] + [f'split-peer-s1-profile-{label}.tar.gz' for label in labels]
for name in names:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
assert (results / names[0]).read_text().strip() == 'complete'
assert (results / names[1]).read_text().strip() == '0'
archive_path = root / '.local/tpubeam-split-peer-s1-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / names[2]).read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name

report = json.loads((results / 'split-peer-s1.json').read_text())
assert report['status'] == 'passed'
assert (report['ranks'], report['epochs'], report['capacity']) == (4, 3, 4096)
assert report['parent_count_per_rank'] == 128 and report['moves'] == 24
for key in ('graph_sha256', 'weights_sha256', 'parents_sha256'):
    assert report[key] == reference[key], key
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
sources = base['files'] | integrated['files'] | package['files']
for name, digest in report['source_sha256'].items():
    assert sources[name] == digest, name
cases = report['cases']
assert [case['name'] for case in cases] == ['all_empty', 'all_full', 'asymmetric_boundaries'] + [
    f'random_{i:02d}' for i in range(12)]
assert all(case['wire_matches_numpy'] and case['all_arrays_match_existing'] for case in cases)
assert len({case['scores_sha256'] for case in cases}) == 1
assert cases[0]['scores_sha256'] == reference['runs']['serialized']['scores_sha256']
assert all(value == 0 for row in cases[0]['counts'] for value in row)
assert all(value == 4096 for row in cases[1]['counts'] for value in row)
assert {0, 1, 127, 128, 129, 4095, 4096}.issubset(
    {value for row in cases[2]['counts'] for value in row})

profiles = {}
for label in labels:
    run = report['runs'][label]
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 7
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    path = results / f'split-peer-s1-profile-{label}.tar.gz'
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
        ops = [e for e in events if e.get('pid') == pid and e.get('ph') == 'X'
               and threads.get((pid, e.get('tid'))) == 'XLA Ops']
        matrix = [e for e in ops if e.get('args', {}).get('source', '').endswith('/stream1_fp16_bitround.py:44')
                  and e.get('args', {}).get('hlo_category') == 'convolution fusion']
        assert len(matrix) == 24
        if label == 'split_peer_s1':
            start = sorted((e for e in ops if e.get('name', '').startswith('beam_split_peer_start')), key=lambda e: e['ts'])
            done = sorted((e for e in ops if e.get('name', '').startswith('beam_split_peer_done')), key=lambda e: e['ts'])
            assert len(start) == len(done) == 9
            counts = []
            for i in range(3):
                a, b = start[3*i], done[3*i]
                assert a['ts'] + a['dur'] <= b['ts'] + 1e-5
                count = sum(a['ts'] + a['dur'] <= e['ts'] and
                            e['ts'] + e['dur'] <= b['ts'] for e in matrix)
                assert count == 8
                counts.append(count)
            chips[chip] = {'peer_epochs': 9, 's1_matrix_events_between_first_peer_start_done': counts}
        else:
            exchanges = [e for e in ops if e.get('name', '').startswith('beam_stream3_tiled_variable_count_exchange')]
            assert len(exchanges) == 3
            chips[chip] = {'exchanges': len(exchanges), 'model_matrix_events': len(matrix)}
    profiles[label] = {'median_seconds': run['median_seconds'], 'chips': chips}

receipt = {'status': 'verified', 'physical_chips': 4, 'scope': report['scope'],
           'cases': len(cases), 'peer_epochs': 3, 'capacity_records': 4096,
           'numpy_wire_and_existing_tiled_match': True, 'trained_scores_identical': True,
           'profiles': profiles,
           'interpretation': 'model matrix XLA events were scheduled between the first peer start and wait; '
                             'physical DMA-engine activity was not independently timed',
           'limits': 'isolated exchange and score group; not S3 admission or a beam depth',
           'timing_limit': 'seven measurements of one fixed model group with profiling flags enabled',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'split-peer-s1-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
