"""Capture actual latest-pinned CUDA union/final results on one local GPU.

The tar's embedded Git commit and every extracted source byte are checked
before running the already-built adapter. This is one rank: NCCL is uncalled.
"""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tarfile

from capture import format_fixture, inputs, native_case, output, row

ROOT = Path(__file__).resolve().parents[2]
PIN = 'df696b736099330a83e5c2802a7e9bb959cdf3ff'
ARCHIVE = ROOT / '.local/multigpu-df696b7-source.tar'
SOURCE = ROOT / '.local/multigpu-df696b7-source'
BINARY = ROOT / '.local/cuda_union_df696b7/oracle.exe'
FIXTURE = ROOT / 'tests/fixtures/cuda_logical_union/df696b7_one_rank.json'


def checked_source():
    with ARCHIVE.open('rb') as source:
        commit = subprocess.check_output(['git', 'get-tar-commit-id'], stdin=source, text=True).strip()
    if commit != PIN:
        raise RuntimeError(f'unexpected archived donor commit: {commit}')
    checksums = {}
    with tarfile.open(ARCHIVE, 'r:') as archive:
        for member in archive.getmembers():
            if member.isdir():
                continue
            if not member.isfile() or Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                raise RuntimeError(f'unsafe or unsupported archive entry: {member.name}')
            expected = archive.extractfile(member).read()
            actual = (SOURCE / member.name).read_bytes()
            if actual != expected:
                raise RuntimeError(f'staged donor differs from archive: {member.name}')
            checksums[member.name] = hashlib.sha256(actual).hexdigest()
    return checksums


def extra_inputs():
    rng = random.Random(20261115)
    keys = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(170)]

    def record(key):
        lo, hi = key
        return row(lo, rng.randrange(8), rng.getrandbits(48), rng.getrandbits(24), hi)

    # Each physical bank is full, with many equal-score keys and 86 keys
    # common across banks. The beam cuts through the tied score boundary.
    a = [record(key) for key in keys[:128]]
    b = [record(key) for key in keys[42:170]]
    return [('full_banks_cross_duplicates_tied_cutoff', 97, a, b)]


def main():
    if FIXTURE.exists():
        raise FileExistsError('refusing to replace an existing CUDA receipt')
    checksums = checked_source()
    cases = [native_case(BINARY, *case) for case in inputs() + extra_inputs()]
    receipt = {
        'donor': 'https://github.com/TryDotAtwo/MultiGPUBeamSearch',
        'donor_commit': PIN,
        'scope': 'single GPU; Stream4 and threshold/final CUDA; no NCCL or complete beam depth',
        'source_archive_sha256': hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        'source_sha256': checksums,
        'adapter_sha256': hashlib.sha256((ROOT / 'validation/cuda_logical_union/oracle.cu').read_bytes()).hexdigest(),
        'capacity_per_physical_bank': 128,
        'score_bin_count': 307201,
        'candidate_words': ['hash.lo.low', 'hash.lo.high', 'hash.hi.low', 'hash.hi.high',
                            'parent.low', 'parent.high', 'score_key', 'route_packed'],
        'runtime': {
            'gpu_driver_sm': output(['nvidia-smi', '--id=0', '--query-gpu=name,driver_version,compute_cap',
                                     '--format=csv,noheader']),
            'nvcc': output(['nvcc', '--version']).splitlines()[-2],
            'binary_sha256': hashlib.sha256(BINARY.read_bytes()).hexdigest(),
            'collectives': 'uncalled',
        },
        'cases': cases,
    }
    with FIXTURE.open('x', encoding='utf-8') as out:
        out.write(format_fixture(receipt))
    for case in cases:
        result = case['cuda']
        print(f"{case['name']}: union={len(result['union'])}, "
              f"threshold={result['threshold']}, selected={len(result['selected'])}")


if __name__ == '__main__':
    main()
