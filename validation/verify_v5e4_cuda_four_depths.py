"""Check source, reference binding and physical four-v5e multidepth result."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test_results/v5e4-four-7d74bf55'
FIXTURE = ROOT / 'test_results/cuda-multidepth-four-ranks-20261115'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


package = json.loads((ROOT / 'test_results/v5e4-four-depths-package-7d74bf55.json').read_text())
capture_path = FIXTURE / 'cuda-capture.json'
capture = json.loads(capture_path.read_text())
depths = json.loads((FIXTURE / 'depths.json').read_text())
assert digest(ROOT / '.local/tpubeam-four-depths-7d74bf55.tar.gz') == package['archive_sha256']
for name, expected in capture['files_sha256'].items():
    assert digest(FIXTURE / name) == expected, name
for name, expected in capture['source_sha256'].items():
    assert digest(ROOT / name) == expected, name
path = RESULTS / 'cuda-four-rank-three-depths.json'
result = json.loads(path.read_text())
assert (RESULTS / 'cuda-four-rank-three-depths.exit').read_text().strip() == '0'
assert result['status'] == 'passed' and result['beam'] == 192
assert result['fixture_sha256'] == digest(FIXTURE / 'fixture.npz')
assert result['cuda_depths_sha256'] == digest(FIXTURE / 'depths.json')
assert result['cuda_capture_sha256'] == digest(capture_path)
assert [d['id'] for d in result['devices']] == [0, 1, 2, 3]
assert all(d['kind'] == 'TPU v5 lite' for d in result['devices'])
assert len(result['events']) == len(depths) == 3 and result['replayed_final_histories'] == 192
for event, expected in zip(result['events'], depths, strict=True):
    assert event['depth'] == expected['depth'] and event['cutoff'] == expected['cutoff']
    assert event['tie_boundary'] == {key: expected[key] for key in ('less', 'equal', 'equal_kept')}
    assert event['counts'] == [48, 48, 48, 48]
    assert event['pressure_updates_per_rank'] == [16, 16, 16, 16]
    assert event['matched_history_entries'] == 192
for name, expected in result['source_sha256'].items():
    assert package['files'][name] == expected, name
lines = (RESULTS / 'source-check.log').read_text().splitlines()
assert len(lines) == len(package['files']) and all(line.endswith(': OK') for line in lines)
receipt = {'status': 'passed',
           'scope': 'Three consecutive fixed-score depths, four physical v5e; '
                    'pinned CUDA kernels were run serially on one GPU with virtual ranks '
                    'and host global selection, not full CUDA dispatcher or NCCL.',
           'package_sha256': package['archive_sha256'], 'result_sha256': digest(path),
           'cuda_capture_sha256': digest(capture_path), 'verifier_sha256': digest(Path(__file__))}
target = RESULTS / 'verified-cuda-four-rank-three-depths.json'
with target.open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt, indent=2))
