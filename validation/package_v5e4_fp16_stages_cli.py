"""Package source and fixtures for one multi-experiment v5e-4 session."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
LABEL = '61af9d2c'
base_receipt = json.loads((ROOT / 'test_results/v5e4-fp16-package-03b9e6a7.json').read_text())
base_stage = json.loads((ROOT / 'test_results/v5e4-fp16-stage-03b9e6a7.json').read_text())
prior = json.loads((ROOT / 'test_results/v5e4-fp16-03b9e6a7/cloud-cleanup.json').read_text())
cpu = ROOT / 'test_results/fp16-stage-cpu-20261115'
cuda = ROOT / 'test_results/native-cuda-stages-20261115'
tpu = ROOT / 'test_results/v5e4-fp16-03b9e6a7'
cpu_report = json.loads((cpu / 'report.json').read_text())
cuda_report = json.loads((cuda / 'stage-comparison.json').read_text())
tpu_report = json.loads((tpu / 'bitround-scoring.json').read_text())
digest = lambda path: sha256(path.read_bytes()).hexdigest()
assert prior['status'] == 'resources_confirmed_absent' and prior['approved_series_usd'] == 30
assert cpu_report['result_sha256'] == digest(cpu / 'stages.npz')
assert tpu_report['result_sha256'] == digest(tpu / 'bitround-scoring.npz')
assert cuda_report['input_sha256']['parents'] == digest(cuda / 'parents-512.bin')
assert cpu_report['input_hashes']['cuda_fixture_report'] == digest(cuda / 'stage-comparison.json')
assert cpu_report['input_hashes']['bundle'] == cuda_report['input_sha256']['model']
assert tpu_report['input_hashes']['bundle_sha256'] == cuda_report['input_sha256']['model']
names = ('input', 'hidden', 'residual0', 'residual1', 'residual2')
for name in names:
    assert cuda_report['cuda_output_sha256'][name] == digest(cuda / 'stages' / (name + '.bin'))
paths = [ROOT / 'src/tpu_beam_search/stream1_fp16_precise.py',
         ROOT / 'src/tpu_beam_search/stream1_fp16_bitround.py',
         ROOT / 'src/tpu_beam_search/fp16_rounding.py',
         ROOT / 'validation/compare_fp16_stages.py',
         cuda / 'parents-512.bin', cuda / 'stage-comparison.json',
         *(cuda / 'stages' / (name + '.bin') for name in names),
         cpu / 'stages.npz', cpu / 'report.json',
         tpu / 'bitround-scoring.npz', tpu / 'bitround-scoring.json']
assert all(path.is_file() for path in paths) and len(set(paths)) == len(paths)
runner = ROOT / 'validation/tpu_v5e4_fp16_stages_cli_runner.sh'
archive = ROOT / f'.local/tpubeam-stages-{LABEL}.tar.gz'
receipt = ROOT / f'test_results/v5e4-stages-package-{LABEL}.json'
if archive.exists() or receipt.exists():
    raise FileExistsError('use a fresh package label')
hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}
assert hashes['src/tpu_beam_search/stream1_fp16_bitround.py'] == tpu_report['source_hashes']['candidate_sha256']
assert hashes['src/tpu_beam_search/fp16_rounding.py'] == tpu_report['source_hashes']['rounding_sha256']
checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(hashes.items())).encode()
with tarfile.open(archive, 'x:gz', compresslevel=1) as bundle:
    for path in paths:
        bundle.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    info = tarfile.TarInfo('STAGES-SHA256SUMS')
    info.size = len(checksums)
    bundle.addfile(info, BytesIO(checksums))
base_info = base_stage['files']['tpubeam-fp16-precise.tar.gz']
assert base_info['sha256'] == base_receipt['archive_sha256']
document = {'status': 'packaged', 'label': LABEL, 'archive_sha256': digest(archive),
            'archive_bytes': archive.stat().st_size, 'runner_sha256': digest(runner),
            'files': hashes, 'base_bucket': base_stage['bucket'],
            'base_object': base_stage['prefix'] + 'tpubeam-fp16-precise.tar.gz',
            'base_generation': base_info['generation'], 'base_sha256': base_info['sha256'],
            'prior_cleanup': 'test_results/v5e4-fp16-03b9e6a7/cloud-cleanup.json',
            'prior_tpu_only_estimate_usd': prior['series_tpu_spot_usd_upper_estimate']}
with receipt.open('x', encoding='utf-8') as stream:
    json.dump(document, stream, indent=2)
    stream.write('\n')
print(json.dumps({k: value for k, value in document.items() if k != 'files'}, indent=2))
