"""Create and verify an immutable source package for the four-v5e suite."""
import argparse
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--runner', type=Path,
                        default=ROOT / 'validation/tpu_v5e4_correctness_runner.sh')
    args = parser.parse_args()
    archive_path, receipt_path = args.archive, args.receipt
    if archive_path.exists() or receipt_path.exists():
        raise FileExistsError('use fresh source archive and receipt names')
    files = sorted((ROOT / 'src/tpu_beam_search').glob('*.py')) + [
        ROOT / 'tests/test_beam_hash.py',
        ROOT / 'validation/tpu_v5e4_first_stop.py',
        ROOT / 'validation/tpu_v5e4_solved_capacity.py',
        ROOT / 'validation/tpu_v5e4_first_stop_suite.py',
        ROOT / 'validation/tpu_v5e4_fixed_depth.py',
    ]
    payloads = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in files}
    digests = {name: sha256(data).hexdigest() for name, data in payloads.items()}
    payloads['SHA256SUMS'] = ''.join(
        f'{digest}  {name}\n' for name, digest in sorted(digests.items())).encode()
    with archive_path.open('xb') as raw:
        with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for name, data in sorted(payloads.items()):
                    info = tarfile.TarInfo(name)
                    info.size, info.mode, info.mtime = len(data), 0o644, 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ''
                    archive.addfile(info, io.BytesIO(data))
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = archive.getmembers()
        if len(members) != len(payloads) or {m.name for m in members} != set(payloads):
            raise ValueError('archive membership mismatch')
        for member in members:
            if not member.isfile() or archive.extractfile(member).read() != payloads[member.name]:
                raise ValueError('archive source mismatch: ' + member.name)
    runner = args.runner if args.runner.is_absolute() else ROOT / args.runner
    receipt = {'status': 'verified', 'scope': 'package only, not a TPU run',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'reference_commit': 'df696b736099330a83e5c2802a7e9bb959cdf3ff',
        'archive': str(archive_path), 'archive_sha256': sha256(archive_path.read_bytes()).hexdigest(),
        'runner': str(runner.relative_to(ROOT)), 'runner_sha256': sha256(runner.read_bytes()).hexdigest(),
        'sources': digests}
    with receipt_path.open('x', encoding='utf-8') as output:
        json.dump(receipt, output, indent=2)
        output.write('\n')
    print(json.dumps({key: value for key, value in receipt.items() if key != 'sources'}, indent=2))


if __name__ == '__main__':
    main()
