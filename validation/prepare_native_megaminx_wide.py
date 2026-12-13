"""Prepare thousands of independently replayable Megaminx parents."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from cpu_native_precision_drift import read_bundle, reachable_states


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=20261126)
    args = parser.parse_args()
    model, central, generators, _ = read_bundle(args.bundle, args.bundle_manifest)
    if tuple(model[k] for k in ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim')) != (120, 120, 2048, 1024, 3, 24):
        raise ValueError('unexpected model')
    if not 1 <= args.count <= 65536:
        raise ValueError('invalid parent count')
    states, paths, lengths = reachable_states(central, generators, args.count, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    parent_file, array_file = args.output / 'parents.bin', args.output / 'parents.npz'
    parent_file.write_bytes(np.pad(states, ((0, 0), (0, 8))).tobytes())
    np.savez_compressed(array_file, states=states, scramble_moves=paths, scramble_lengths=lengths)
    report = {
        'status': 'prepared', 'parents': args.count, 'candidates': args.count * 24,
        'seed': args.seed, 'scramble_lengths': [8, 16, 24, 32],
        'source_bundle_sha256': digest(args.bundle), 'source_manifest_sha256': digest(args.bundle_manifest),
        'parents_bin_sha256': digest(parent_file), 'parents_npz_sha256': digest(array_file),
        'validator_sha256': digest(Path(__file__)),
        'scope': 'replayed unique reachable states; no inference executed by preparation',
    }
    (args.output / 'parents.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
