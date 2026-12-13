"""Freeze the trained-model, 98k-candidate TPU precision comparison fixture."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build(archive_path, manifest_path):
    archive_path, manifest_path = Path(archive_path), Path(manifest_path)
    if archive_path.exists() or manifest_path.exists():
        raise FileExistsError('choose fresh archive and manifest paths')
    score_dir = ROOT / 'test_results/native-cuda-megaminx-wide-20261114'
    parent_report = json.loads((score_dir / 'parents.json').read_text(encoding='utf-8'))
    wide_report = json.loads((score_dir / 'report.json').read_text(encoding='utf-8'))
    model = ROOT / '.local/megaminx-native-20261114.tar.gz'
    model_manifest = ROOT / '.local/megaminx-native-20261114.tar.manifest.json'
    base_report = ROOT / 'test_results/native-cuda-megaminx-20261114/report.json'
    if (digest(model) != parent_report['source_bundle_sha256']
            or digest(model_manifest) != parent_report['source_manifest_sha256']
            or digest(score_dir / 'parents.bin') != parent_report['parents_bin_sha256']
            or digest(score_dir / 'parents.npz') != parent_report['parents_npz_sha256']
            or digest(score_dir / 'scores.npz') != wide_report['score_arrays_sha256']
            or digest(score_dir / 'parents.json') != wide_report['parent_report_sha256']
            or digest(base_report) != wide_report['baseline_cuda_report_sha256']):
        raise ValueError('fixture digest mismatch')
    sources = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / 'validation' / name for name in (
        'tpu_v5e4_megaminx_wide_precision.py', 'compare_native_megaminx_scores.py',
        'cpu_native_precision_drift.py', 'native_megaminx_score_probe.cu',
        'build_native_megaminx_score_probe.cmd')]
    entries = [(p, p.relative_to(ROOT).as_posix()) for p in sources]
    entries += [(model, 'inputs/model.tar.gz'), (model_manifest, 'inputs/model.tar.manifest.json'),
                (base_report, 'inputs/parents/baseline-256.json')]
    entries += [(score_dir / name, 'inputs/parents/' + name) for name in
                ('parents.bin', 'parents.npz', 'parents.json', 'scores.npz', 'report.json')]
    hashes = {name: digest(path) for path, name in entries}
    checksums = ''.join(f'{hashes[name]}  {name}\n' for _, name in entries).encode('ascii')
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with archive_path.open('xb') as raw:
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
    report = {'status': 'packaged', 'archive_sha256': digest(archive_path),
              'archive_bytes': archive_path.stat().st_size, 'file_count': len(entries),
              'members_sha256': hashes, 'packager_sha256': digest(Path(__file__)),
              'scope': 'prepared 98,304-score TPU comparison fixture; no TPU execution',
              'command_after_unpack': 'python -m validation.tpu_v5e4_megaminx_wide_precision '
                  '--bundle inputs/model.tar.gz --bundle-manifest inputs/model.tar.manifest.json '
                  '--parents-dir inputs/parents --output RESULTS/megaminx-wide-precision.json'}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status', 'archive_sha256', 'archive_bytes', 'file_count')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    build(args.archive, args.manifest)


if __name__ == '__main__':
    main()
