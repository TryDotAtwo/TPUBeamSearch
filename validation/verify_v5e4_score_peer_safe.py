"""Verify source-pinned physical S1/peer scheduling, pressure, and search."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys
import tarfile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / '.local/ijson'))
import ijson
results = root / 'test_results/v5e4-flex-74ac03d1'
packages = [json.loads((root / f'test_results/{name}').read_text()) for name in (
    'v5e4-flex-package-74ac03d1.json', 'v5e4-integrated-overlap-package-74ac03d1.json',
    'v5e4-split-integration-package-74ac03d1.json', 'v5e4-score-peer-safe-package-74ac03d1.json')]
package = packages[-1]
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
profile_name = 'score-peer-safe-profile-score-peer-safe-trace.tar.gz'
required = ['score-peer-safe-stage', 'score-peer-safe-source-check.log',
            'score-peer-safe-comparison.json', 'histogram-reuse-trained.json', profile_name]
for label in ('before', 'after', 'trace', 'pressure', 'trained'):
    required.extend((f'score-peer-safe-{label}.json', f'score-peer-safe-{label}.exit'))
required.append('score-peer-safe-compare.exit')
def file_sha256(path):
    digest = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


for name in required:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    assert file_sha256(results / name) == item['sha256'], name
    if name.endswith('.exit'):
        assert (results / name).read_text().strip() == '0', name
assert (results / 'score-peer-safe-stage').read_text().strip() == 'complete'
archive_path = root / '.local/tpubeam-score-peer-safe-74ac03d1.tar.gz'
assert sha256(archive_path.read_bytes()).hexdigest() == package['archive_sha256']
assert set((results / 'score-peer-safe-source-check.log').read_text().splitlines()) == {
    name + ': OK' for name in package['files']}
with tarfile.open(archive_path, 'r:gz') as archive:
    for name, digest in package['files'].items():
        assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name
sources = {}
for p in packages:
    sources.update(p['files'])
reports = [json.loads((results / f'score-peer-safe-{label}.json').read_text())
           for label in ('before', 'after')]
for index, report in enumerate(reports):
    assert report['status'] == 'passed' and report['candidate_slots'] == 393216
    assert report['split_peer_score_overlap'] is bool(index)
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    assert all(d['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for d in report['runtime']['devices'])
    for name, digest in report['source_sha256'].items():
        assert sources[name] == digest, name
    run = report['runs']['scatter']
    assert run['warmup_runs'] == 1 and len(run['timed_seconds']) == 3
    assert run['median_seconds'] == statistics.median(run['timed_seconds'])
    assert run['parent_history_replay_winners'] == 16384
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256', 'source_sha256'):
    assert reports[0][key] == reports[1][key], key
old, new = (report['runs']['scatter'] for report in reports)
assert len(old['all_array_fingerprints']) == 27
assert old['all_array_fingerprints'] == new['all_array_fingerprints']
pressure = json.loads((results / 'score-peer-safe-pressure.json').read_text())
assert pressure['status'] == 'passed' and pressure['ranks'] == 4
assert {d['id'] for d in pressure['runtime']['devices']} == {0, 1, 2, 3}
assert pressure['parent_capacity_per_rank'] == 65536 and pressure['candidate_batch'] == 32
assert pressure['saturated_scores'] and pressure['tied_winner_scores']
assert [event['case'] for event in pressure['events']] == [
    'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
assert min(pressure['events'][0]['pressure_updates_per_rank']) >= 1
assert pressure['events'][0]['tie_boundary']['equal_kept'] > 0
for name, digest in pressure['source_sha256'].items():
    assert sources[name] == digest, name
trained = json.loads((results / 'score-peer-safe-trained.json').read_text())
reference = json.loads((results / 'histogram-reuse-trained.json').read_text())
assert trained.pop('experimental_overlap_local_transport') is False
assert trained.pop('experimental_split_peer_transport') is True
assert trained.pop('experimental_split_peer_score_overlap') is True
assert trained == reference
assert json.loads((results / 'histogram-suite-verified.json').read_text())['independent_solution_replay']
comparison = json.loads((results / 'score-peer-safe-comparison.json').read_text())
assert comparison['status'] == 'passed' and comparison['returned_array_count'] == 27
assert comparison['all_returned_array_fingerprints_equal'] and comparison['trained_search_identical_except_option']
assert comparison['median_seconds_before'] == old['median_seconds']
assert comparison['median_seconds_after'] == new['median_seconds']

trace_report = json.loads((results / 'score-peer-safe-trace.json').read_text())
assert trace_report['status'] == 'passed' and trace_report['candidate_slots'] == 24576
assert trace_report['split_peer_score_overlap']
assert trace_report['runs']['scatter']['parent_history_replay_winners'] == 1024
assert trace_report['graph_sha256'] == reports[0]['graph_sha256']
assert trace_report['weights_sha256'] == reports[0]['weights_sha256']
assert trace_report['source_sha256'] == reports[0]['source_sha256']
profile_path = results / profile_name
assert file_sha256(profile_path) == trace_report['runs']['scatter']['profile']['sha256']
with tarfile.open(profile_path, 'r:gz') as archive:
    trace_count = xplane_count = 0
    events = []
    for member in archive:
        xplane_count += int(member.name.endswith('.xplane.pb'))
        if not member.name.endswith('.trace.json.gz'):
            continue
        trace_count += 1
        with gzip.GzipFile(fileobj=archive.extractfile(member)) as stream:
            for event in ijson.items(stream, 'traceEvents.item', use_float=True):
                name = event.get('name', '')
                source = str(event.get('args', {}).get('source', ''))
                if (name in ('process_name', 'thread_name') or
                    name.startswith(('beam_split_peer_start', 'beam_split_peer_done')) or
                    source.endswith('/stream1_fp16_bitround.py:44')):
                    events.append(event)
    assert trace_count == xplane_count == 1
processes = {e['pid']: e.get('args', {}).get('name') for e in events if e.get('name') == 'process_name'}
threads = {(e['pid'], e['tid']): e.get('args', {}).get('name') for e in events if e.get('name') == 'thread_name'}
pids = {pid: name for pid, name in processes.items() if str(name).startswith('/device:TPU:')}
assert set(pids.values()) == {f'/device:TPU:{i}' for i in range(4)}
chips = {}
for pid, chip in pids.items():
    ops = [e for e in events if e.get('pid') == pid and e.get('ph') == 'X'
           and threads.get((pid, e.get('tid'))) == 'XLA Ops']
    starts = sorted((e for e in ops if e.get('name', '').startswith('beam_split_peer_start')), key=lambda e: e['ts'])
    dones = sorted((e for e in ops if e.get('name', '').startswith('beam_split_peer_done')), key=lambda e: e['ts'])
    matrix = [e for e in ops if e.get('args', {}).get('source', '').endswith('/stream1_fp16_bitround.py:44')
              and e.get('args', {}).get('hlo_category') == 'convolution fusion']
    assert starts and len(starts) == len(dones) and matrix
    # XLA may interleave distinct peer epochs, so pair the compiled operation
    # suffix rather than zipping all starts and waits by global timestamp.
    groups = []
    suffixes = {e['name'].removeprefix('beam_split_peer_start') for e in starts}
    assert suffixes == {e['name'].removeprefix('beam_split_peer_done') for e in dones}
    for suffix in suffixes:
        first = [e for e in starts if e['name'] == 'beam_split_peer_start' + suffix]
        last = [e for e in dones if e['name'] == 'beam_split_peer_done' + suffix]
        for start, done in zip(first, last, strict=True):
            groups.append(sum(start['ts'] + start['dur'] <= event['ts'] and
                              event['ts'] + event['dur'] <= done['ts'] for event in matrix))
    assert max(groups) >= 8, (chip, max(groups))
    chips[chip] = {'peer_epochs': len(starts), 'matrix_operations_between_start_and_done': max(groups)}

receipt = {'status': 'verified', 'scope': 'one-prefetched-group S1 scheduling during S3 peer exchange',
           'physical_chips': 4, 'pressure_candidate_slots': 524288,
           'depth_candidate_slots': 393216, 'trace_candidate_slots': 24576,
           'equal_array_fingerprints': 27, 'winner_histories_replayed_each': 16384,
           'search_depth': 20, 'trace_chips': chips,
           'median_seconds_before': old['median_seconds'], 'median_seconds_after': new['median_seconds'],
           'timing_limit': 'one warmed depth, three timings, profiling flags enabled',
           'architecture_limit': 'first-peer S1 prefetch only; not full CUDA stage concurrency; '
                                 'physical DMA-engine occupancy is not independently timed',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'score-peer-safe-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
