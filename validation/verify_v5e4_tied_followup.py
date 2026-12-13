"""Verify frozen four-chip pressure and bounded-loop results against their receipts."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-f29b7e01'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())


def verified_file(name):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    data = (results / name).read_bytes()
    assert sha256(data).hexdigest() == item['sha256'], name
    return data


def verify_package(package_name, archive_name, source_check):
    package = json.loads((root / 'test_results' / package_name).read_text())
    archive = root / '.local' / archive_name
    assert sha256(archive.read_bytes()).hexdigest() == package['archive_sha256']
    with tarfile.open(archive, 'r:gz') as source:
        for name, digest in package['files'].items():
            assert sha256(source.extractfile(name).read()).hexdigest() == digest, name
    checked = verified_file(source_check).decode().splitlines()
    assert set(checked) == {name + ': OK' for name in package['files']}
    return package


v1 = verify_package('v5e4-flex-package-f29b7e01.json', 'tpubeam-flex-f29b7e01.tar.gz',
                    'overlay-source-check.log')
v2 = verify_package('v5e4-tied-v2-package-f29b7e01.json', 'tpubeam-tied-v2-f29b7e01.tar.gz',
                    'tied-v2-source-check.log')
v3 = verify_package('v5e4-bounded-live-package-f29b7e01.json', 'tpubeam-bounded-live-f29b7e01.tar.gz',
                    'bounded-live-source-check.log')


def physical(report):
    devices = report['runtime']['devices']
    assert report['runtime']['backend'] == 'tpu' and {d['id'] for d in devices} == {0, 1, 2, 3}
    assert len(devices) == 4 and all(d['kind'].lower() in ('tpu v5 lite', 'tpu v5e') for d in devices)


def pressure(label, package, tied_total):
    assert verified_file(label + '.exit').decode().strip() == '0', label
    report = json.loads(verified_file(label + '.json'))
    assert report['status'] == 'passed', label
    physical(report)
    assert report['parent_capacity_per_rank'] == 65536 and report['beam_width'] == 1024
    assert report['prepared_tie_boundary']['equal_total'] == tied_total
    assert report['prepared_tie_boundary']['equal_kept'] == 1024
    events = report['events']
    assert [x['case'] for x in events] == ['all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
    assert min(events[0]['pressure_updates_per_rank']) >= 1
    assert events[0]['winners'] == events[1]['winners'] == events[2]['winners'] == 1024
    for name, digest in report['source_sha256'].items():
        assert package['files'][name] == digest, name
    return report


def compare(a, b):
    assert a['initial_input_sha256'] == b['initial_input_sha256']
    assert a['prepared_tie_boundary'] == b['prepared_tie_boundary']
    for x, y in zip(a['events'], b['events'], strict=True):
        assert {k: v for k, v in x.items() if k != 'seconds'} == {k: v for k, v in y.items() if k != 'seconds'}


wide_old = [pressure(f'tied-wide-{i}', v1, 18975) for i in (0, 1)]
fit_new = [pressure(f'tied-v2-fit-{i}', v2, 2185) for i in (0, 1)]
wide_new = [pressure(f'tied-v2-wide-{i}', v2, 18975) for i in (0, 1)]
bounded_pressure = [pressure(f'bounded-live-pressure-{i}', v3, 2185) for i in (0, 1)]
for a, b in (wide_old, fit_new, wide_new, bounded_pressure):
    compare(a, b)

trained = []
for bounded in (0, 1):
    name = f'bounded-live-trained-{bounded}'
    assert verified_file(name + '.exit').decode().strip() == '0'
    report = json.loads(verified_file(name + '.json'))
    assert report['status'] == 'passed' and report['bounded_live_loop'] is bool(bounded)
    assert report['candidate_slots'] == 393216 and report['live_candidate_slots'] == 9600
    assert report['parent_counts'] == [128, 256, 16, 0]
    physical(report)
    run = report['runs']['scatter']
    assert run['parent_history_replay_winners'] == 1024 and run['warmup_runs'] == 1
    assert len(run['timed_seconds']) == 3 and run['median_seconds'] == statistics.median(run['timed_seconds'])
    for path, digest in report['source_sha256'].items():
        assert v3['files'][path] == digest, path
    trained.append(report)
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256', 'source_sha256'):
    assert trained[0][key] == trained[1][key], key
old, new = (r['runs']['scatter'] for r in trained)
assert len(old['all_array_fingerprints']) == 27 and old['all_array_fingerprints'] == new['all_array_fingerprints']

receipt = {'status': 'passed', 'physical_chips': 4, 'pressure_candidate_slots': 524288,
    'equal_cutoff_candidates_tested': [2185, 18975],
    'pressure_cases': ['all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow'],
    'trained_allocated_candidate_slots': 393216, 'trained_live_candidate_slots': 9600,
    'trained_winner_histories_replayed_each': 1024, 'trained_array_fingerprints_equal': 27,
    'trained_median_seconds_static_scan': old['median_seconds'],
    'trained_median_seconds_bounded_loop': new['median_seconds'],
    'scope': 'these physical fixtures, not full CUDA dispatcher or whole-search parity',
    'package_sha256': [p['archive_sha256'] for p in (v1, v2, v3)],
    'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'tied-and-bounded-live-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
