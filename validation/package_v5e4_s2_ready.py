"""Freeze the current four-chip S2-ready queue pressure comparison."""
import argparse
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    'tests/test_beam_hash.py',
    'tests/test_beam_score_prefetch.py',
    'tests/test_beam_collect_s2_prefetch.py',
    'tests/test_beam_fixed_ring_depth.py',
    'tests/test_beam_search_api.py',
    'tests/test_beam_cli_ring.py',
)
VALIDATION = (
    'validation/tpu_v5e4_fixed_depth.py',
    'validation/tpu_v5e4_s2_prefetch_pressure.py',
    'validation/tpu_v5e4_s2_ready_compare.py',
    'validation/tpu_v5e4_s2_ready_runner.sh',
    'validation/package_v5e4_s2_ready.py',
)


def digest(data):
    return sha256(data).hexdigest()


def build(archive_path, manifest_path):
    archive_path, manifest_path = map(Path, (archive_path, manifest_path))
    if archive_path.exists() or manifest_path.exists():
        raise FileExistsError('refusing to overwrite an existing S2-ready package')
    paths = sorted((ROOT / 'src').rglob('*.py'))
    paths += [ROOT / name for name in (*TESTS, *VALIDATION)]
    paths = sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix())
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(', '.join(map(str, missing)))
    hashes = {path.relative_to(ROOT).as_posix(): digest(path.read_bytes()) for path in paths}
    checksums = ''.join(f'{value}  {name}\n' for name, value in sorted(hashes.items())).encode('ascii')
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with archive_path.open('xb') as raw:
        with GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=1, mtime=0) as packed:
            with tarfile.open(fileobj=packed, mode='w') as archive:
                for path in paths:
                    name = path.relative_to(ROOT).as_posix()
                    data = path.read_bytes()
                    info = tarfile.TarInfo(name)
                    info.size, info.mode, info.mtime = len(data), 0o644, 0
                    archive.addfile(info, BytesIO(data))
                info = tarfile.TarInfo('SHA256SUMS')
                info.size, info.mode, info.mtime = len(checksums), 0o644, 0
                archive.addfile(info, BytesIO(checksums))
    result = {
        'status': 'packaged',
        'archive_sha256': digest(archive_path.read_bytes()),
        'archive_bytes': archive_path.stat().st_size,
        'source_file_count': len(hashes),
        'source_sha256': hashes,
        'runner_sha256': digest((ROOT / 'validation/tpu_v5e4_s2_ready_runner.sh').read_bytes()),
        'compare_sha256': digest((ROOT / 'validation/tpu_v5e4_s2_ready_compare.py').read_bytes()),
        'packager_sha256': digest(Path(__file__).read_bytes()),
        'scope': 'source and validation for fixed-score v5e4 S2-ready queue pressure comparison',
    }
    manifest_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.archive, args.manifest)
    print(json.dumps({key: result[key] for key in (
        'archive_sha256', 'archive_bytes', 'source_file_count', 'runner_sha256')}, indent=2))


if __name__ == '__main__':
    main()
