"""Stage the paired TPU Cube555 frontier for the CUDA donor's native runner."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.beam_cube555_model_search_physical_gate import _read_padded_cube555_frontier


def stage_native_frontier(frontier, output, *, beam_count, ranks, tpu_report=None):
    """Write the native runner's rank-local files without changing rank or row order."""
    if ranks <= 0 or beam_count <= 0 or beam_count % ranks:
        raise ValueError('the paired full frontier must have an equal positive count per rank')
    packed = _read_padded_cube555_frontier(frontier, beam_count, require_live_parents=True)
    if np.any(packed[:, :150] >= 150):
        raise ValueError('paired frontier contains a label outside the Cube555 range')
    digest = hashlib.sha256(packed).hexdigest()
    if tpu_report is not None:
        task = tpu_report['task']
        if (task['input_kind'] != 'paired_frontier' or task['frontier_sha256'] != digest
                or tpu_report['configuration']['beam_count'] != beam_count
                or len(tpu_report['devices']) != ranks):
            raise ValueError('frontier bytes or rank geometry differ from the TPU report')

    parents = beam_count // ranks
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = []
    for rank, rows in enumerate(packed.reshape(ranks, parents, 160)):
        path = output / f'frontier-rank-{rank}.bin'
        rows.tofile(path)
        files.append(path.name)
    return {'frontier_sha256': digest, 'beam_count': beam_count, 'ranks': ranks,
            'parents_per_rank': parents, 'storage_state_bytes': 160, 'rank_files': files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frontier', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--beam-count', type=int, default=1_048_576)
    parser.add_argument('--ranks', type=int, default=4)
    parser.add_argument('--tpu-report', type=Path)
    args = parser.parse_args(argv)
    reference = (json.loads(args.tpu_report.read_text(encoding='utf-8-sig'))
                 if args.tpu_report is not None else None)
    report = stage_native_frontier(args.frontier, args.output, beam_count=args.beam_count,
                                  ranks=args.ranks, tpu_report=reference)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
