"""Capture three fixed-score depths using the pinned donor's CUDA kernels.

This is a one-rank, host-orchestrated adapter, not the donor dispatcher or an
NCCL test. It also checks the GPU hashes and response bytes independently.
The output can be replayed by the TPU/Pallas implementation on identical data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'validation/cuda_logical_union'))
from capture import native_case, output  # noqa: E402
from capture_main import ARCHIVE, PIN, checked_source  # noqa: E402

RUN = ROOT / 'test_results/cuda-multidepth-20261115'
BUILD = ROOT / '.local/cuda_multidepth_df696b7'
S2S3 = BUILD / 's2s3_oracle.exe'
FINAL = BUILD / 'final_oracle.exe'
UNION = ROOT / '.local/cuda_union_df696b7/oracle.exe'
CAPACITY, BATCH, BEAM = 8, 4, 6


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures():
    rng = np.random.default_rng(20261115)
    moves = np.tile(np.arange(128, dtype=np.uint8), (2, 1))
    moves[0, :8] = np.roll(np.arange(8, dtype=np.uint8), -1)
    moves[1, :8] = np.roll(np.arange(8, dtype=np.uint8), 1)
    base = rng.integers(0, 4, (5, 128), dtype=np.uint8)
    base[:, 120:] = 0
    parents = np.stack([*base[:4], base[0], base[1, moves[0]],
                        base[2, moves[1]], base[4]])
    central = np.full(128, 4, dtype=np.uint8)
    central[120:] = 0
    compact = rng.integers(0, 1 << 32, (4, 128, 5), dtype=np.uint32)
    compact[:, 120:, :] = 0
    full = np.zeros((128, 128, 4), dtype='<u4')
    full[:, :5, :] = compact.transpose(1, 2, 0)
    return parents, moves, central, compact, full


def scores_for(depth):
    p = np.arange(CAPACITY, dtype=np.uint32)[:, None]
    m = np.arange(2, dtype=np.uint32)[None, :]
    return ((p * 3 + m * 2 + depth) % 5).astype('<u4')


def expected_hashes(parents, moves, table, base, count):
    result = []
    for parent in range(base, base + count):
        for move in moves:
            child = parents[parent, move]
            words = table[:, np.arange(128), child]
            result.append(np.bitwise_xor.reduce(words, axis=1).tolist())
    return result


def expected_batch_records(hashes, scores, base):
    # S3 wins equal hashes by score then the candidate's input order.
    groups = {}
    for i, h in enumerate(hashes):
        key = tuple(h)
        parent, move = divmod(i, 2)
        score = int(scores[base + parent, move])
        entry = (score, i, base + parent, move)
        if key not in groups or entry[:2] < groups[key][:2]:
            groups[key] = entry
    rows = []
    for h, (score, _, parent, move) in groups.items():
        rows.append([*h, parent, 0, score, move])
    return sorted(rows, key=lambda r: (r[3], r[2], r[1], r[0]))


def capture_depth(depth, parents, count, moves, central, compact, full):
    scores = scores_for(depth)
    input_path = RUN / f'depth-{depth}-s2s3.bin'
    payload = (b'TBSDEP01' + struct.pack('<4I', CAPACITY, count, BATCH, depth)
               + parents.tobytes() + moves.tobytes() + central.tobytes()
               + full.tobytes() + scores.tobytes())
    with input_path.open('xb') as f:
        f.write(payload)
    run = subprocess.run([str(S2S3), str(input_path)], capture_output=True, text=True, check=True)
    batches = json.loads(run.stdout)['batches']
    assert len(batches) == CAPACITY // BATCH
    for batch in batches:
        base, current = batch['base'], batch['count']
        assert (batch['solved_count'], batch['solved_overflow']) == (0, 0)
        assert batch['hashes'] == expected_hashes(parents, moves, compact, base, current)
        expected = expected_batch_records(batch['hashes'], scores, base)
        assert batch['records'] == expected, (batch['records'], expected)
    case = native_case(UNION, f'depth-{depth}', BEAM,
                       batches[0]['records'], batches[1]['records'])
    result = case['cuda']
    selected = result['selected']
    assert len(selected) == min(BEAM, len(result['union']))
    request_bytes = bytearray()
    for target, row in enumerate(selected):
        parent = row[4] | (row[5] << 32)
        assert parent < count and row[7] < 2
        request_bytes.extend(struct.pack('<QIHBx', parent, target, 0, row[7]))
    final_input = RUN / f'depth-{depth}-final.bin'
    final_output = RUN / f'depth-{depth}-responses.bin'
    with final_input.open('xb') as f:
        f.write(b'TFIN0001' + struct.pack('<6I', CAPACITY, len(selected), 2, 120, 128, len(selected))
                + parents.tobytes() + request_bytes + moves.tobytes())
    subprocess.run([str(FINAL), str(final_input), str(final_output), '--local-slots'],
                   capture_output=True, text=True, check=True)
    responses = np.frombuffer(final_output.read_bytes(), dtype=np.uint8).reshape(-1, 128)
    frontier = np.zeros((CAPACITY, 128), np.uint8)
    for target, (row, response) in enumerate(zip(selected, responses, strict=True)):
        expected = parents[row[4], moves[row[7]]]
        assert np.array_equal(response[:120], expected[:120])
        assert int.from_bytes(response[120:124], 'little') == target
        frontier[target, :120] = response[:120]
    return {
        'depth': depth, 'count': count, 'parents': parents.tolist(),
        'scores': scores.tolist(), 'batches': batches,
        'cuda': result, 'frontier': frontier.tolist(),
        'files_sha256': {p.name: sha(p) for p in (input_path, final_input, final_output)},
    }, frontier, len(selected)


def main():
    checksums = checked_source()
    RUN.mkdir(exist_ok=False)
    parents, moves, central, compact, full = fixtures()
    depths = []
    count = CAPACITY
    for depth in range(1, 4):
        data, parents, count = capture_depth(depth, parents, count, moves, central, compact, full)
        depths.append(data)
        print(f"depth={depth} count={data['count']} union={len(data['cuda']['union'])} "
              f"cutoff={data['cuda']['threshold']} selected={count}", flush=True)
    report = {
        'donor_commit': PIN,
        'scope': 'one GPU; unchanged S2/S3, S4/final-selection, final-materialization kernels; '
                 'host orchestrated; no NCCL, dispatcher, inference, or physical TPU',
        'source_archive_sha256': sha(ARCHIVE),
        'source_sha256': {k: v for k, v in checksums.items()
                          if k in ('cuda/stream2.cu', 'cuda/stream3.cu',
                                   'cuda/final_materialize.cu', 'src/types.hpp')},
        'adapters_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                            (ROOT / 'validation/cuda_multidepth/s2s3_oracle.cu',
                             ROOT / 'validation/cuda_logical_union/oracle.cu',
                             ROOT / 'validation/cuda_final_oracle.cu', S2S3, UNION, FINAL)},
        'gpu_driver_sm': output(['nvidia-smi', '--id=0', '--query-gpu=name,driver_version,compute_cap',
                                 '--format=csv,noheader']),
        'capacity': CAPACITY, 'batch': BATCH, 'beam': BEAM,
        'moves': moves.tolist(), 'central': central.tolist(),
        'zobrist': compact.reshape(4, -1).tolist(), 'depths': depths,
    }
    with (RUN / 'fixture.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
