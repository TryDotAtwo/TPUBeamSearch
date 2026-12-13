"""Verify frozen inputs, downloaded reports and four-v5e S4 comparisons."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import shutil
import sys
import tarfile


root = Path(__file__).resolve().parents[1]
results = root / 'test_results/v5e4-flex-b4126c90'
manifest = json.loads((results / 'direct-download-manifest.json').read_text())
package = json.loads((root / 'test_results/v5e4-flex-package-b4126c90.json').read_text())
archive = root / '.local/tpubeam-flex-b4126c90.tar.gz'
digest = lambda data: sha256(data).hexdigest()


def read(name):
    item = manifest[name]
    assert item['status'] == 'downloaded' and item['generation'], name
    data = (results / name).read_bytes()
    assert digest(data) == item['sha256'], name
    return data


assert digest(archive.read_bytes()) == package['archive_sha256']
with tarfile.open(archive, 'r:gz') as tar:
    for name, expected in package['files'].items():
        assert digest(tar.extractfile(name).read()) == expected, name
assert set(read('overlay-source-check.log').decode().splitlines()) == {
    name + ': OK' for name in package['files']}
assert read('stage').decode().strip() == 'complete'
assert read('bootstrap-exit-code').decode().strip() == '0'
assert read('independent-s4-compare.exit').decode().strip() == '0'
for kind in ('collect', 'pressure', 'denied', 'benchmark'):
    for flag in (0, 1):
        label = f'independent-s4-{kind}-{flag}'
        assert read(label + '.exit').decode().strip() == '0', label
        report = json.loads(read(label + '.json'))
        assert report['independent_s4_wrapper_sha256'] == package['files']['validation/tpu_v5e4_independent_s4_probe.py']
        for name, expected in report['source_sha256'].items():
            assert package['files'][name] == expected, name

# Run the frozen comparator against locally checksum-verified reports, not the
# separate remote receipt. Its wrapper hash must still match the frozen input.
comparator = root / 'validation/compare_v5e4_independent_s4.py'
wrapper = root / 'validation/tpu_v5e4_independent_s4_probe.py'
assert digest(comparator.read_bytes()) == package['files']['validation/compare_v5e4_independent_s4.py']
assert digest(wrapper.read_bytes()) == package['files']['validation/tpu_v5e4_independent_s4_probe.py']
old_argv = sys.argv
scratch = root / '.local/independent-s4-local-recheck-b4126c90'
assert scratch.resolve().is_relative_to((root / '.local').resolve())
scratch.mkdir(parents=True, exist_ok=True)
for kind in ('collect', 'pressure', 'denied', 'benchmark'):
    for flag in (0, 1):
        label = f'independent-s4-{kind}-{flag}'
        for suffix in ('.exit', '.json'):
            shutil.copyfile(results / (label + suffix), scratch / (label + suffix))
try:
    sys.argv = [str(comparator), str(scratch)]
    runpy.run_path(str(comparator), run_name='__main__')
finally:
    sys.argv = old_argv
report = json.loads((scratch / 'independent-s4-comparison.json').read_text(encoding='utf-8'))
report['source_archive_sha256'] = package['archive_sha256']
report['local_verifier_sha256'] = digest(Path(__file__).read_bytes())
(results / 'independent-s4-verified.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print('Verified four-chip S4 report and source archive')
