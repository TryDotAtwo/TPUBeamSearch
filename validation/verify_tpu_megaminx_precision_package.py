"""Independently verify the frozen TPU precision package and optionally unpack it."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import tarfile


def file_digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--source-only', action='store_true')
    args = parser.parse_args()
    if args.source_only and args.extract is None:
        raise ValueError('source-only extraction requires --extract')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if file_digest(args.archive) != manifest['archive_sha256']:
        raise ValueError('archive digest mismatch')
    expected = manifest['members_sha256']
    if len(expected) != manifest['file_count']:
        raise ValueError('manifest count mismatch')
    expected_checksums = ''.join(f'{value}  {name}\n' for name, value in expected.items()).encode('ascii')
    if args.report.exists() or (args.extract is not None and args.extract.exists()):
        raise FileExistsError('choose fresh report and extraction paths')
    with tarfile.open(args.archive, 'r:gz') as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if (len(names) != len(set(names)) or set(names) != set(expected) | {'SHA256SUMS'}
                or any(not m.isfile() for m in members)):
            raise ValueError('archive members mismatch')
        for member in members:
            name = PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts:
                raise ValueError('unsafe archive path')
            stream = archive.extractfile(member)
            h = sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                h.update(chunk)
            wanted = sha256(expected_checksums).hexdigest() if member.name == 'SHA256SUMS' else expected[member.name]
            if h.hexdigest() != wanted:
                raise ValueError('member digest mismatch: ' + member.name)
        if args.extract is not None:
            args.extract.mkdir(parents=True, exist_ok=False)
            for member in members:
                if args.source_only and not member.name.startswith(('src/', 'validation/')):
                    continue
                dest = args.extract.joinpath(*PurePosixPath(member.name).parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, dest.open('xb') as target:
                    for chunk in iter(lambda: source.read(1 << 20), b''):
                        target.write(chunk)
    report = {'status': 'verified', 'scope': 'archive integrity only; no TPU execution',
              'archive_sha256': file_digest(args.archive), 'verified_members': len(expected),
              'verifier_sha256': file_digest(Path(__file__)), 'extracted': args.extract is not None,
              'source_only': args.source_only}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
