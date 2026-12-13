"""Replay the prior corpus against the new pinned default CUDA kernels.

All comparisons are on one local GPU. The earlier Pallas CPU results are
reused only after checking their input, interpreter-source and output hashes.
The new experimental dirty-merge option is explicitly disabled at build time.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'validation/cuda_logical_union'))
from capture import native_case  # noqa: E402

PIN = '4fad51d7a9dfccb5938ca1a1249f3d6e2b95f494'
ARCHIVE = ROOT / '.local/multigpu-4fad51-source.tar'
SOURCE = ROOT / '.local/multigpu-4fad51-source'
BUILD = ROOT / '.local/cuda_multidepth_4fad51'
OLD = ROOT / '.local/cuda_multidepth_df696b7'
RUN = ROOT / 'test_results/cuda-multidepth-20261115'
OUT = RUN / 'latest-4fad51'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source():
    with ARCHIVE.open('rb') as f:
        commit = subprocess.check_output(['git', 'get-tar-commit-id'], stdin=f, text=True).strip()
    if commit != PIN:
        raise ValueError('wrong donor archive commit')
    hashes = {}
    with tarfile.open(ARCHIVE) as archive:
        for item in archive.getmembers():
            if item.isdir():
                continue
            if not item.isfile() or Path(item.name).is_absolute() or '..' in Path(item.name).parts:
                raise ValueError('unsafe archive member')
            expected = archive.extractfile(item).read()
            actual = (SOURCE / item.name).read_bytes()
            if expected != actual:
                raise ValueError(f'changed donor source: {item.name}')
            hashes[item.name] = hashlib.sha256(actual).hexdigest()
    return hashes


def main():
    checksums = check_source()
    fixture_path = RUN / 'fixture.json'
    old = json.loads(fixture_path.read_text(encoding='utf-8'))
    pallas = json.loads((RUN / 'pallas-replay-resident.json').read_text(encoding='utf-8'))
    routes = json.loads((RUN / 'cuda-pallas-routing.json').read_text(encoding='utf-8'))
    if pallas['fixture_sha256'] != sha(fixture_path) or routes['fixture_sha256'] != sha(fixture_path):
        raise ValueError('earlier Pallas evidence references another fixture')
    if pallas['replay_source_sha256'] != sha(ROOT / 'validation/cuda_multidepth/replay_pallas.py'):
        raise ValueError('Pallas replay source has changed')
    for name, digest in pallas['tpu_source_sha256'].items():
        if sha(ROOT / 'src/tpu_beam_search' / name) != digest:
            raise ValueError(f'Pallas source changed: {name}')
    if (routes['cuda_binary_sha256'] != sha(OLD / 's2s3_route_oracle.exe') or
            routes['comparison_source_sha256'] != sha(ROOT / 'validation/cuda_multidepth/compare_routing.py')):
        raise ValueError('earlier CUDA routing evidence changed')
    for depth in old['depths']:
        for name, digest in depth['files_sha256'].items():
            if sha(RUN / name) != digest:
                raise ValueError(f'earlier fixture input/response changed: {name}')
    OUT.mkdir(exist_ok=False)
    results = []
    for depth in old['depths']:
        number = depth['depth']
        native_input = RUN / f'depth-{number}-s2s3.bin'
        batch_result = subprocess.check_output([str(BUILD / 's2s3_oracle.exe'), str(native_input)], text=True)
        if json.loads(batch_result)['batches'] != depth['batches']:
            raise AssertionError(f'new native S2/S3 differs at depth {number}')
        union = native_case(BUILD / 'union_oracle.exe', f'depth-{number}', old['beam'],
                            depth['batches'][0]['records'], depth['batches'][1]['records'])['cuda']
        if union != depth['cuda']:
            raise AssertionError(f'new native S4/final selection differs at depth {number}')
        response = OUT / f'depth-{number}-responses.bin'
        subprocess.run([str(BUILD / 'final_oracle.exe'), str(RUN / f'depth-{number}-final.bin'),
                        str(response), '--local-slots'], check=True, capture_output=True, text=True)
        if response.read_bytes() != (RUN / f'depth-{number}-responses.bin').read_bytes():
            raise AssertionError(f'new native materialization differs at depth {number}')
        for rank in range(4):
            args = [str(native_input), str(rank)]
            before = json.loads(subprocess.check_output([str(OLD / 's2s3_route_oracle.exe'), *args], text=True))
            after = json.loads(subprocess.check_output([str(BUILD / 's2s3_route_oracle.exe'), *args], text=True))
            if before != after:
                raise AssertionError(f'new native routing differs at depth {number}, rank {rank}')
        results.append({'depth': number, 'candidate_hashes': sum(len(b['hashes']) for b in depth['batches']),
                        'union': len(union['union']), 'cutoff': union['threshold'],
                        'selected': len(union['selected']), 'virtual_rank_routing_cases': 4,
                        'response_sha256': sha(response)})
        print(f'depth={number}: latest default CUDA kernels and four virtual routing cases match', flush=True)
    receipt = {
        'donor_commit': PIN, 'previous_commit': old['donor_commit'],
        'scope': 'one-GPU latest default CUDA kernel replay compared with previous CUDA capture and '
                 'source-bound Pallas CPU results; no NCCL, remote DMA or physical TPU execution',
        'experimental_dirty_merge': 'disabled', 'source_archive_sha256': sha(ARCHIVE),
        'donor_source_sha256': checksums, 'fixture_sha256': sha(fixture_path),
        'pallas_receipt_sha256': sha(RUN / 'pallas-replay-resident.json'),
        'pallas_routing_receipt_sha256': sha(RUN / 'cuda-pallas-routing.json'),
        'binary_sha256': {p.name: sha(p) for p in sorted(BUILD.glob('*.exe'))},
        'build_source_sha256': sha(ROOT / 'validation/cuda_multidepth/build_latest.cmd'),
        'comparison_source_sha256': sha(Path(__file__)), 'depths': results,
    }
    with (OUT / 'latest-head-parity.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
