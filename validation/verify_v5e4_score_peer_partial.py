"""Verify the completed part of a failed physical S1/S3 test suite."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-74ac03d1'
package = json.loads((root / 'test_results/v5e4-score-peer-safe-package-74ac03d1.json').read_text())
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
names = ('score-peer-safe-source-check.log', 'score-peer-safe-before.json', 'score-peer-safe-before.exit',
         'score-peer-safe-after.json', 'score-peer-safe-after.exit', 'score-peer-safe-pressure.json',
         'score-peer-safe-pressure.exit', 'score-peer-diagnostic-raw-control.json',
         'score-peer-diagnostic-raw-control.exit', 'score-peer-diagnostic-raw-control.log',
         'score-peer-diagnostic-source-check.log', 'score-peer-diagnostic-script.sha256')
for name in names:
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation']
    assert sha256((results / name).read_bytes()).hexdigest() == item['sha256'], name
archive = root / '.local/tpubeam-score-peer-safe-74ac03d1.tar.gz'
assert sha256(archive.read_bytes()).hexdigest() == package['archive_sha256']
with tarfile.open(archive, 'r:gz') as source:
    for name, digest in package['files'].items():
        assert sha256(source.extractfile(name).read()).hexdigest() == digest, name
for name in ('score-peer-safe-source-check.log', 'score-peer-diagnostic-source-check.log'):
    assert set((results / name).read_text().splitlines()) == {n + ': OK' for n in package['files']}
assert (results / 'score-peer-safe-before.exit').read_text().strip() == '0'
assert (results / 'score-peer-safe-after.exit').read_text().strip() == '0'
before, after = (json.loads((results / f'score-peer-safe-{label}.json').read_text())
                 for label in ('before', 'after'))
for index, report in enumerate((before, after)):
    assert report['status'] == 'passed' and report['candidate_slots'] == 393216
    assert report['split_peer_score_overlap'] is bool(index)
    assert {d['id'] for d in report['runtime']['devices']} == {0, 1, 2, 3}
    score = report['runs']['scatter']
    assert score['parent_history_replay_winners'] == 16384 and score['warmup_runs'] == 1
    assert score['median_seconds'] == statistics.median(score['timed_seconds'])
for key in ('input_parents_sha256', 'graph_sha256', 'weights_sha256', 'source_sha256'):
    assert before[key] == after[key], key
old, new = (x['runs']['scatter'] for x in (before, after))
assert len(old['all_array_fingerprints']) == 27 and old['all_array_fingerprints'] == new['all_array_fingerprints']
bad, control = (json.loads((results / name).read_text()) for name in
                ('score-peer-safe-pressure.json', 'score-peer-diagnostic-raw-control.json'))
assert bad['status'] == control['status'] == 'failed'
assert bad['initial_input_sha256'] == control['initial_input_sha256']
assert bad['prepared_tie_boundary'] == control['prepared_tie_boundary']
assert bad['prepared_tie_boundary']['equal_total'] == 18975
assert (results / 'score-peer-safe-pressure.exit').read_text().strip() != '0'
assert (results / 'score-peer-diagnostic-raw-control.exit').read_text().strip() != '0'
log = (results / 'score-peer-diagnostic-raw-control.log').read_text()
assert 'DIAGNOSTIC candidate_error [1, 1, 1, 1]' in log
diagnostic_hash = sha256((root / 'validation/tpu_v5e4_score_peer_pressure_diagnostic.py').read_bytes()).hexdigest()
assert (results / 'score-peer-diagnostic-script.sha256').read_text().split()[0] == diagnostic_hash
trace = json.loads((results / 'score-peer-safe-trace-analysis.json').read_text())
assert trace['status'] == 'inconclusive' and trace['rings_per_score_group'] == 8
receipt = {'status': 'partial', 'depth_candidate_slots': 393216, 'depth_return_arrays_equal': 27,
           'winner_histories_replayed_each': 16384,
           'median_seconds_before': old['median_seconds'], 'median_seconds_after': new['median_seconds'],
           'pressure_fixture': 'failed in both overlap and control',
           'equal_cutoff_candidates': 18975, 'trace': 'inconclusive',
           'package_sha256': package['archive_sha256'],
           'verifier_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
(results / 'score-peer-safe-partial-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
