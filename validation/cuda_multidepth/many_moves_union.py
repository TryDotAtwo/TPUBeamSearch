"""Check the 129-move fixture's four owner unions using real CUDA Stream4.

The four owner partitions execute serially on one GPU. The input batches are
the raw 128-lane and one-lane segments, before cross-segment deduplication.
This is not the CUDA dispatcher or NCCL, and does not execute a TPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'validation'), str(ROOT / 'validation/cuda_logical_union')]
from compare_many_moves_four_ranks import BEAM, MOVES, RANKS, owner_for, sha  # noqa: E402
from capture import native_case  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    capture = json.loads((directory / 'cuda-capture.json').read_text(encoding='utf-8'))
    for name, digest in capture['files_sha256'].items():
        if sha(directory / name) != digest:
            raise ValueError(f'captured input or CUDA response changed: {name}')
    with np.load(directory / 'fixture.npz', allow_pickle=False) as loaded:
        data = {name: loaded[name] for name in loaded.files}
    banks = [[[], []] for _ in range(RANKS)]
    for source in range(RANKS):
        hashes = json.loads((directory / f'rank-{source}-cuda.json').read_text())['batches'][0]['hashes']
        for move, values in enumerate(hashes):
            key = tuple(map(int, values))
            owner = owner_for(key)
            route = (source << 16) | (owner << 8) | move
            banks[owner][int(move >= 128)].append([*key, 0, 0, int(data['scores'][source, move]), route])
    binary = ROOT / '.local/cuda_multidepth_4fad51/union_oracle.exe'
    observed = {}
    cases = []
    for owner, (bank_a, bank_b) in enumerate(banks):
        if len(bank_a) > 128 or len(bank_b) > 128:
            raise ValueError(f'owner {owner} exceeds CUDA adapter physical-bank capacity')
        case = native_case(binary, f'owner-{owner}', BEAM, bank_a, bank_b)
        expected = {}
        for row in bank_a + bank_b:
            key = tuple(row[:4])
            order = (row[6], row[4] | row[5] << 32, row[7])
            if key not in expected or order < expected[key][0]:
                expected[key] = (order, row)
        native = {tuple(row[:4]): row for row in case['cuda']['union']}
        assert native == {key: row for key, (_, row) in expected.items()}
        assert not (set(observed) & set(native))
        observed.update(native)
        cases.append(case)
        print(f'owner {owner}: banks {len(bank_a)}+{len(bank_b)}, CUDA union {len(native)}', flush=True)
    ranked = sorted(observed.values(), key=lambda row: (row[6], row[4] | row[5] << 32, row[7]))
    assert len({row[6] for row in ranked[:BEAM + 1]}) == BEAM + 1
    assert ranked[BEAM - 1][6] == 82
    document = {'scope': 'native CUDA Stream4 and exact A/B union, four owners executed '
                         'serially on one GPU; no NCCL or full CUDA dispatcher',
                'cuda_commit': capture['cuda_commit'], 'cuda_capture_sha256': sha(directory / 'cuda-capture.json'),
                'fixture_sha256': sha(directory / 'fixture.npz'), 'binary_sha256': sha(binary),
                'source_sha256': sha(Path(__file__)), 'global_cutoff': 82,
                'global_selected': ranked[:BEAM], 'cases': cases}
    path = directory / 'cuda-union-four-owners.json'
    with path.open('x', encoding='utf-8') as output:
        json.dump(document, output, indent=2)
        output.write('\n')
    print('All CUDA owner unions and unique-score global cutoff match the scalar oracle', flush=True)


if __name__ == '__main__':
    main()
