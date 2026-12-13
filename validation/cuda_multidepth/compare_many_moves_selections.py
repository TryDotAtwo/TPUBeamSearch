"""Cross-check captured CUDA S3 winners against independently run CUDA S4.

All CUDA calls execute serially on one physical GPU. The global top-k is
selected on the host; this does not exercise NCCL or the CUDA dispatcher.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    directory = parser.parse_args().directory
    capture_path = directory / 'cuda-capture.json'
    union_path = directory / 'cuda-union-four-owners.json'
    capture = json.loads(capture_path.read_text(encoding='utf-8'))
    union = json.loads(union_path.read_text(encoding='utf-8'))
    assert union['cuda_capture_sha256'] == digest(capture_path)
    winners = {}
    for rank in range(4):
        filename = f'rank-{rank}-cuda.json'
        path = directory / filename
        assert digest(path) == capture['files_sha256'][filename]
        batch = json.loads(path.read_text(encoding='utf-8'))['batches'][0]
        for raw in batch['records'] + batch['remote']:
            row = tuple(map(int, raw))
            key = row[:4]
            order = (row[6], row[4] | (row[5] << 32), row[7])
            if key not in winners or order < winners[key][0]:
                winners[key] = (order, row)
    selected_s3 = [list(item[1]) for item in sorted(winners.values())[:64]]
    assert selected_s3 == union['global_selected']
    assert selected_s3[-1][6] == union['global_cutoff'] == 82
    output = {'status': 'passed', 'scope': __doc__, 'selected': len(selected_s3),
              'cutoff': 82, 'cuda_capture_sha256': digest(capture_path),
              'cuda_union_sha256': digest(union_path), 'source_sha256': digest(Path(__file__))}
    with (directory / 'cuda-selection-crosscheck.json').open('x', encoding='utf-8') as file:
        json.dump(output, file, indent=2)
        file.write('\n')
    print('Identical 64 selected records from CUDA S3 and CUDA S4, cutoff 82')


if __name__ == '__main__':
    main()
