"""Check archived source and downloaded object integrity for the touch run."""
import argparse
import base64
from hashlib import md5, sha256
import io
import json
from pathlib import Path
import re
import tarfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    root = args.folder
    bundle = root / 'input-bundle.tar.gz'
    report = json.loads((root / 'cloud-results/touch.json').read_text(encoding='utf-8'))
    with tarfile.open(bundle, 'r:gz') as archive:
        manifest = archive.extractfile('SHA256SUMS').read().decode('utf-8')
        entries = dict(line.split('  ', 1)[::-1] for line in manifest.splitlines())
        assert len(entries) == 117
        for name, digest in entries.items():
            assert sha256(archive.extractfile(name).read()).hexdigest() == digest
    assert report['source_sha256'] == entries
    metadata = (root / 'cloud-object-metadata.txt').read_text(encoding='utf-8-sig')
    blocks = re.findall(r'(?ms)^gs://[^/]+/results/([^:\r\n]+):\s*\n(.*?)(?=^gs://|\Z)', metadata)
    assert len(blocks) == 8
    for name, block in blocks:
        found = re.search(r'Hash \(MD5\):\s*(\S+)', block)
        length = re.search(r'Content-Length:\s*(\d+)', block)
        assert found and length
        data = (root / 'cloud-results' / name).read_bytes()
        assert int(length.group(1)) == len(data)
        assert found.group(1) == base64.b64encode(md5(data).digest()).decode('ascii')
    assert report['status'] == 'failed'
    assert len(report['runtime']['devices']) == 4
    assert 'Offsets along tiled dimensions must be aligned' in report['traceback']
    result = {'status': 'verified_failure', 'source_entries_verified': len(entries),
              'cloud_objects_md5_verified': len(blocks),
              'bundle_sha256': sha256(bundle.read_bytes()).hexdigest(),
              'report_sha256': sha256((root / 'cloud-results/touch.json').read_bytes()).hexdigest(),
              'physical_outcome': 'K1 compilation failed before K1 or K2 execution'}
    (root / 'integrity-check.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
