"""Create a source-digested, reproducible package for the prepared TPU suite."""
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / '.local/tpubeam-first-stop-20261115.tar.gz'
RECEIPT = ROOT / 'test_results/v5e4-first-stop-package-20261115.json'


def main():
    if ARCHIVE.exists() or RECEIPT.exists():
        raise FileExistsError('use fresh source archive and receipt names')
    files = sorted((ROOT / 'src/tpu_beam_search').glob('*.py')) + [
        ROOT / 'validation/tpu_v5e4_first_stop.py',
        ROOT / 'validation/tpu_v5e4_solved_capacity.py',
        ROOT / 'validation/tpu_v5e4_first_stop_suite.py',
    ]
    payloads = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in files}
    digests = {name: sha256(data).hexdigest() for name, data in payloads.items()}
    manifest = ''.join(f'{digest}  {name}\n' for name, digest in sorted(digests.items())).encode()
    payloads['SHA256SUMS'] = manifest
    with ARCHIVE.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for name, data in sorted(payloads.items()):
                    info = tarfile.TarInfo(name)
                    info.size, info.mode, info.mtime = len(data), 0o644, 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ''
                    archive.addfile(info, io.BytesIO(data))
    # Read the actual archive back, and compare every member with its source.
    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        members = archive.getmembers()
        if len(members) != len(payloads) or {m.name for m in members} != set(payloads):
            raise ValueError('archive membership mismatch')
        for member in members:
            if not member.isfile() or archive.extractfile(member).read() != payloads[member.name]:
                raise ValueError('archive source mismatch: ' + member.name)
    runner = ROOT / 'validation/tpu_v5e4_first_stop_runner.sh'
    receipt = {'status': 'verified', 'scope': 'package only, not a TPU run',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'reference_commit': 'df696b736099330a83e5c2802a7e9bb959cdf3ff',
        'archive': str(ARCHIVE.relative_to(ROOT)), 'archive_sha256': sha256(ARCHIVE.read_bytes()).hexdigest(),
        'runner': str(runner.relative_to(ROOT)), 'runner_sha256': sha256(runner.read_bytes()).hexdigest(),
        'sources': digests}
    RECEIPT.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in receipt.items() if key != 'sources'}, indent=2))


if __name__ == '__main__':
    main()
