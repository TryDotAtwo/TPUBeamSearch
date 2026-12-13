"""Verify the S2-ready package, manifest, runner and current worktree."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return sha256(data).hexdigest()


def verify(archive_path, manifest_path):
    archive_path, manifest_path = map(Path, (archive_path, manifest_path))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if digest(archive_path.read_bytes()) != manifest['archive_sha256']:
        raise ValueError('archive SHA256 mismatch')
    hashes = manifest['source_sha256']
    if len(hashes) != manifest['source_file_count']:
        raise ValueError('source count mismatch')
    sums = ''.join(f'{value}  {name}\n' for name, value in sorted(hashes.items())).encode('ascii')
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or set(names) != set(hashes) | {'SHA256SUMS'}:
            raise ValueError('archive member set mismatch')
        for member in members:
            if not member.isfile():
                raise ValueError('non-file archive member')
            content = archive.extractfile(member).read()
            expected = digest(sums) if member.name == 'SHA256SUMS' else hashes[member.name]
            if digest(content) != expected:
                raise ValueError('archive member SHA256 mismatch: ' + member.name)
    for name, expected in hashes.items():
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError('worktree source changed: ' + name)
    if digest((ROOT / 'validation/tpu_v5e4_s2_ready_runner.sh').read_bytes()) != manifest['runner_sha256']:
        raise ValueError('runner SHA256 mismatch')
    if digest((ROOT / 'validation/tpu_v5e4_s2_ready_compare.py').read_bytes()) != manifest['compare_sha256']:
        raise ValueError('comparison SHA256 mismatch')
    if digest((ROOT / 'validation/package_v5e4_s2_ready.py').read_bytes()) != manifest['packager_sha256']:
        raise ValueError('packager SHA256 mismatch')
    return {'status': 'verified', 'scope': 'archive and worktree integrity only; no TPU execution',
            'archive_sha256': manifest['archive_sha256'], 'archive_bytes': manifest['archive_bytes'],
            'source_file_count': len(hashes), 'runner_sha256': manifest['runner_sha256'],
            'worktree_matches': True, 'verifier_sha256': digest(Path(__file__).read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh verification receipt')
    result = verify(args.archive, args.manifest)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
