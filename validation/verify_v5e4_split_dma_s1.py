"""Verify trained-S1 / split-DMA execution and per-chip XLA scheduling."""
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
package = json.loads((root / 'test_results/v5e4-split-dma-s1-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
reference = json.loads((results / 'integrated-overlap-after.json').read_text())
labels = ('serialized', 'between_start_wait')
names = ['split-dma-s1-stage', 'split-dma-s1.exit', 'split-dma-s1-source-check.log',
         'split-dma-s1.json'] + [f'split-dma-s1-profile-{label}.tar.gz' for label in labels]
for name in names:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
assert (results / names[0]).read_text().strip() == 'complete'
assert (results / names[1]).read_text().strip() == '0'
archive_path = root / '.local/tpubeam-split-dma-s1-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / names[2]).read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name
report = json.loads((results / 'split-dma-s1.json').read_text())
assert report['status'] == 'passed' and report['scores_identical']
assert report['wire_bytes_per_rank'] == 131072 and report['parent_count_per_rank'] == 128
assert report['moves'] == 24
assert report['graph_sha256'] == reference['graph_sha256']
assert report['weights_sha256'] == reference['weights_sha256']
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
sources = base['files'] | integrated['files'] | package['files']
for name, digest in report['source_sha256'].items():
    assert sources[name] == digest, name
assert report['runs'][labels[0]]['wire_sha256'] == report['runs'][labels[1]]['wire_sha256']
assert report['runs'][labels[0]]['scores_sha256'] == report['runs'][labels[1]]['scores_sha256']

profiles = {}
for label in labels:
    run = report['runs'][label]
    assert run['wire_matches_numpy'] and run['score_shape'] == [4, 32, 1, 128]
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 7
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    path = results / f'split-dma-s1-profile-{label}.tar.gz'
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
        start = sorted((e for e in ops if e.get('name', '').startswith('split_s1_dma_start')), key=lambda e: e['ts'])
        done = sorted((e for e in ops if e.get('name', '').startswith('split_s1_dma_done')), key=lambda e: e['ts'])
        matrix = [e for e in ops if e.get('args', {}).get('source', '').endswith('/stream1_fp16_bitround.py:44')
                  and e.get('args', {}).get('hlo_category') == 'convolution fusion']
        assert len(start) == len(done) == 3 and len(matrix) == 24
        group_counts = []
        for i, (a, b) in enumerate(zip(start, done, strict=True)):
            assert a['ts'] + a['dur'] <= b['ts'] + 1e-5
            if label == 'serialized':
                lower = b['ts'] + b['dur']
                upper = start[i + 1]['ts'] if i + 1 < len(start) else float('inf')
            else:
                lower, upper = a['ts'] + a['dur'], b['ts']
            count = sum(lower <= e['ts'] and e['ts'] + e['dur'] <= upper for e in matrix)
            assert count == 8
            group_counts.append(count)
        chips[chip] = {'transactions': 3, 'model_matrix_events_per_transaction': group_counts,
                       'dma_done_us': [e['dur'] for e in done]}
    profiles[label] = {'median_seconds': run['median_seconds'], 'chips': chips}

receipt = {'status': 'verified', 'physical_chips': 4, 'scope': report['scope'],
           'wire_bytes_per_rank': report['wire_bytes_per_rank'], 'parent_count_per_rank': 128,
           'wire_matches_numpy': True, 'trained_scores_equal_between_tpu_schedules': True,
           'profiles': profiles,
           'interpretation': 'source-attributed model matrix XLA operations occur between the '
                             'remote-DMA start and wait in this isolated case. Physical DMA-engine '
                             'activity is not independently timed, and this is not an S1/S3 beam pipeline.',
           'timing_limit': 'seven measurements of one fixed model group with profiling flags enabled',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'split-dma-s1-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
