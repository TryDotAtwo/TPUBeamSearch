"""Verify split DMA/MXU probe provenance, output checks and TPU trace order."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
package = json.loads((root / 'test_results/v5e4-split-dma-mxu-donate-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
labels = ('serialized', 'between_start_wait')
names = ['split-dma-mxu-donate-stage', 'split-dma-mxu-donate.exit', 'split-dma-mxu-donate-source-check.log',
         'split-dma-mxu-donate.json'] + [f'split-dma-mxu-donate-profile-{label}.tar.gz' for label in labels]
for name in names:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
assert (results / names[0]).read_text().strip() == 'complete'
assert (results / names[1]).read_text().strip() == '0'
archive_path = root / '.local/tpubeam-split-dma-mxu-donate-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / names[2]).read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name
report = json.loads((results / 'split-dma-mxu-donate.json').read_text())
assert report['status'] == 'passed' and not report['interpret']
assert report['source_sha256'] == package['files']['validation/tpu_v5e4_split_dma_mxu_donate_probe.py']
assert report['cases'] == list(labels)
assert report['wire_bytes_per_rank'] == 4194304 and report['matrix_n'] == 512
assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
assert report['runs'][labels[0]]['wire_sha256'] == report['runs'][labels[1]]['wire_sha256']
assert report['runs'][labels[0]]['matrix_sha256'] == report['runs'][labels[1]]['matrix_sha256']

profiles = {}
for label in labels:
    run = report['runs'][label]
    assert run['wire_matches_numpy'] and run['matrix_matches_numpy']
    assert run['compiler_memory_analysis']['alias_size_in_bytes'] == 4194304
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 7
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    path = results / f'split-dma-mxu-donate-profile-{label}.tar.gz'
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
        start = sorted((e for e in ops if e.get('name', '').startswith('split_dma_start')), key=lambda e: e['ts'])
        done = sorted((e for e in ops if e.get('name', '').startswith('split_dma_done')), key=lambda e: e['ts'])
        matrix = sorted((e for e in ops if e.get('args', {}).get('hlo_category') == 'convolution fusion'
                         and '512,512' in e.get('args', {}).get('long_name', '')), key=lambda e: e['ts'])
        assert len(start) == len(done) == len(matrix) == 3
        for a, b, c in zip(start, done, matrix, strict=True):
            assert a['ts'] + a['dur'] <= b['ts'] + 1e-5
            if label == 'serialized':
                assert b['ts'] + b['dur'] <= c['ts'] + 1e-5
            else:
                assert a['ts'] + a['dur'] <= c['ts'] + 1e-5
                assert c['ts'] + c['dur'] <= b['ts'] + 1e-5
        copies = [e for e in ops if e.get('name', '').startswith('copy.')
                  and 'u32[1,8,131072]' in e.get('args', {}).get('long_name', '')]
        assert len(copies) >= 6
        # Include the explicit HBM layout copy which donation turns into a
        # copy-start/copy-done pair; it is not eliminated by input aliasing.
        payload_copy_starts = [e for e in ops if e.get('name', '').startswith('copy-start')
                               and 'u32[1,8,131072]' in e.get('args', {}).get('long_name', '')]
        payload_copy_dones = [e for e in ops if e.get('name', '').startswith('copy-done')
                              and 'u32[1,8,131072]' in e.get('args', {}).get('long_name', '')]
        assert len(payload_copy_starts) == len(payload_copy_dones) == 3
        chips[chip] = {'transactions': 3,
                       'dma_done_us': [e['dur'] for e in done],
                       'matrix_us': [e['dur'] for e in matrix],
                       'full_payload_formatting_copies': len(copies),
                       'full_payload_copy_start_done_pairs': len(payload_copy_starts)}
    profiles[label] = {'median_seconds': run['median_seconds'], 'chips': chips}

receipt = {'status': 'verified', 'physical_chips': 4, 'scope': report['scope'],
           'wire_bytes_per_rank': report['wire_bytes_per_rank'], 'matrix_n': report['matrix_n'],
           'numpy_verified': True, 'profiles': profiles,
           'interpretation': 'the separate matrix XLA op runs between DMA start and completion wait '
                             'on all four chips in this isolated probe; physical DMA-engine activity '
                             'is not independently timed and full beam pipeline overlap is unproven',
           'copy_limit': 'the trace records full-payload layout copies before and after the DMA',
           'timing_limit': 'seven measurements of one synthetic case with tracing flags enabled',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'split-dma-mxu-donate-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
