"""Freeze exactly the source needed by the prepared single-node TPU suite."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ('tpu_v5e4_suite.py', 'tpu_v5e4_scalar_search.py',
              'tpu_v5e4_wide_search.py', 'tpu_v5e4_collect_search.py',
              'tpu_v5e4_k2_probe.py', 'tpu_v5e4_k2_projection_tiled.py',
              'tpu_v5e4_touch_search.py', 'tpu_v5e4_reflection_search.py',
              'tpu_v5e4_native_layernorm.py', 'tpu_v5e4_hamming_search.py',
              'tpu_v5e4_wide_state_search.py', 'tpu_v5e4_cube555_mlp_search.py',
              'tpu_v5e4_cube555_ensemble_search.py',
              'cube555_stress_model.py', 'fixtures/cube555_native_stress/manifest.json',
              'fixtures/cube555_native_stress/parameters.npz',
              'fixtures/cube555_native_transformer_stress/manifest.json',
              'fixtures/cube555_native_transformer_stress/parameters.npz',
              'fixtures/cube555_native_transformer_stress/layout.json')


def build(archive_path, manifest_path):
    archive_path, manifest_path = map(Path, (archive_path, manifest_path))
    files = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / 'validation' / name for name in VALIDATION]
    entries = [(path, path.relative_to(ROOT).as_posix()) for path in files]
    hashes = {name: sha256(path.read_bytes()).hexdigest() for path, name in entries}
    checksums = ''.join(f'{hashes[name]}  {name}\n' for _, name in entries).encode('ascii')
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with archive_path.open('wb') as raw:
        with gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=1, mtime=0) as packed:
            with tarfile.open(fileobj=packed, mode='w') as archive:
                for path, name in entries:
                    data = path.read_bytes()
                    info = tarfile.TarInfo(name)
                    info.size, info.mode, info.mtime = len(data), 0o644, 0
                    archive.addfile(info, BytesIO(data))
                info = tarfile.TarInfo('SHA256SUMS')
                info.size, info.mode, info.mtime = len(checksums), 0o644, 0
                archive.addfile(info, BytesIO(checksums))
    runner = ROOT / 'validation' / 'tpu_v5e4_suite_runner.sh'
    result = {'archive_sha256': sha256(archive_path.read_bytes()).hexdigest(),
              'source_sha256': hashes, 'source_file_count': len(entries),
              'runner_sha256': sha256(runner.read_bytes()).hexdigest(),
              'packager_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.archive, args.manifest)
    print(json.dumps({key: result[key] for key in ('archive_sha256', 'source_file_count', 'runner_sha256')}))


if __name__ == '__main__':
    main()
