"""Verify source-bound physical results from the a1b3129f v5e-4 session."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'test_results/v5e4-many-a1b3129f'
package = json.loads((ROOT / 'test_results/v5e4-many-package-a1b3129f.json').read_text())
large = json.loads((FOLDER / 'tied-halfmillion.json').read_text())
cases = [(129, 'many-moves-4rank-20261115a'), (255, 'many-moves-255-4rank-20261115a')]
digests = {}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def devices_checked(devices):
    assert [d['id'] for d in devices] == [0, 1, 2, 3]
    assert all(d['kind'] == 'TPU v5 lite' for d in devices)


assert large['status'] == 'passed' and large['ranks'] == 4
devices_checked(large['runtime']['devices'])
assert large['parent_capacity_per_rank'] * 4 * 2 == 524288
assert large['beam_width'] == 1024 and large['tied_winner_scores']
events = {event['case']: event for event in large['events']}
assert set(events) == {'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow'}
assert events['all_ranks']['pressure_updates_per_rank'] == [1] * 4
assert events['all_ranks']['tie_boundary'] == {'cutoff': 2, 'less_total': 992,
                                                'equal_total': 498, 'equal_kept': 32}
assert all(package['files'][name] == digest for name, digest in large['source_sha256'].items())
digests['tied-halfmillion.json'] = sha(FOLDER / 'tied-halfmillion.json')
for count, directory in cases:
    result_path = FOLDER / f'cuda-{count}-move-replay.json'
    result = json.loads(result_path.read_text())
    fixture_dir = ROOT / 'test_results' / directory
    capture_path = fixture_dir / 'cuda-capture.json'
    capture = json.loads(capture_path.read_text())
    assert result['status'] == 'passed' and result['candidate_positions'] == 3 * count
    devices_checked(result['devices'])
    assert result['pressure_updates_per_rank'] == [2] * 4
    assert result['counts'] == [16] * 4 and result['cutoff'] == 82 and result['selected'] == 64
    assert result['fixture_sha256'] == sha(fixture_dir / 'fixture.npz')
    assert result['cuda_capture_sha256'] == sha(capture_path)
    assert result['cuda_union_sha256'] == sha(fixture_dir / 'cuda-union-four-owners.json')
    for name, digest in result['source_sha256'].items():
        assert package['files'][name] == digest, name
        if name in capture['source_sha256']:
            assert capture['source_sha256'][name] == digest, name
    if count == 255:
        assert result['driver_sha256'] == sha(ROOT / 'validation/tpu_v5e4_255_moves.py')
        assert result['selected_high_moves'] == [128, 254]
    digests[result_path.name] = sha(result_path)
output = {'status': 'passed', 'scope': 'four physical TPU v5e devices; '
          'CUDA references were run serially on one GPU, not four GPUs or NCCL',
          'large_candidate_positions': 524288, 'many_move_counts': [129, 255],
          'package_sha256': package['archive_sha256'], 'result_sha256': digests,
          'verifier_sha256': sha(Path(__file__))}
path = FOLDER / 'verified-source-bound-results.json'
if path.exists():
    raise FileExistsError(path)
path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
print(json.dumps(output, indent=2))
