"""Run the 255-move CUDA replay on the already allocated four-v5e VM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

import tpu_v5e4_many_moves as reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reference.MOVES = 255
    try:
        _, selected, _ = reference.checked_fixture(args.directory)
        moves = {row[7] & 255 for row in selected.values()}
        assert {128, 254} <= moves
        capture = json.loads((args.directory / 'cuda-capture.json').read_text(encoding='utf-8'))
        for name, expected in capture['source_sha256'].items():
            if name.startswith('src/tpu_beam_search/'):
                assert reference.sha(reference.ROOT / name) == expected, name
        result = reference.run(args.directory)
        result['scope'] = __doc__ + '\n' + result['scope']
        result['driver_sha256'] = reference.sha(Path(__file__))
        result['cross_tile_duplicates'] = [[0, 128], [1, 254]]
        result['selected_high_moves'] = [128, 254]
    except Exception:
        result = {'status': 'failed', 'scope': __doc__, 'traceback': traceback.format_exc()}
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
