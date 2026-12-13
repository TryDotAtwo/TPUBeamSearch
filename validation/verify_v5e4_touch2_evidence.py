"""Verify frozen inputs and object integrity of the partially completed touch run."""
import base64
from hashlib import md5, sha256
import json
from pathlib import Path
import re
import tarfile


def main():
    root = Path('test_results/v5e4-touch2-20261114')
    bundle = root / 'input-bundle.tar.gz'
    report_path = root / 'cloud-results/touch.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    with tarfile.open(bundle, 'r:gz') as archive:
        manifest = archive.extractfile('SHA256SUMS').read().decode('utf-8')
        entries = dict(line.split('  ', 1)[::-1] for line in manifest.splitlines())
        assert len(entries) == 117
        for name, digest in entries.items():
            assert sha256(archive.extractfile(name).read()).hexdigest() == digest, name
    assert report['source_sha256'] == entries

    metadata = (root / 'cloud-object-metadata.txt').read_text(encoding='utf-8-sig')
    blocks = re.findall(r'(?ms)^gs://[^/]+/results/([^:\r\n]+):\s*\n(.*?)(?=^gs://|\Z)', metadata)
    assert len(blocks) == 8
    for name, block in blocks:
        digest = re.search(r'Hash \(MD5\):\s*(\S+)', block)
        length = re.search(r'Content-Length:\s*(\d+)', block)
        assert digest and length, name
        data = (root / 'cloud-results' / name).read_bytes()
        assert int(length.group(1)) == len(data), name
        assert digest.group(1) == base64.b64encode(md5(data).digest()).decode('ascii'), name

    assert report['status'] == 'running'
    assert len(report['runtime']['devices']) == 4
    k1, both, k2 = report['events']
    assert (k1['case'], k1['status'], k1['moves'], k1['replay_verified']) == ('k1', 'passed', [1, 1], True)
    assert (both['case'], both['status']) == ('k1_k2', 'prepared')
    assert (k2['case'], k2['status']) == ('k2_only', 'prepared')
    log = (root / 'cloud-results/touch.log').read_text(encoding='utf-8')
    assert 'layout_rank(implicit_dim)' in log and 'VectorLayout::join' in log
    assert (root / 'cloud-results/touch.exit').read_text().strip() == '137'
    result = {
        'status': 'verified_partial_with_native_compiler_abort',
        'source_entries_verified': len(entries),
        'cloud_objects_md5_verified': len(blocks),
        'bundle_sha256': sha256(bundle.read_bytes()).hexdigest(),
        'report_sha256': sha256(report_path.read_bytes()).hexdigest(),
        'physical_outcome': 'K1 passed and replayed; native compiler aborted while moving to K1+K2; K2-only not executed',
        'exit_explanation': '137 from timeout kill after native compiler SIGABRT; report remained running',
    }
    (root / 'integrity-check.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
