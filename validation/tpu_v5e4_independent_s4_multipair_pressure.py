"""Four-shard pressure oracle for the already-running independent S4 suite.

The original pressure fixture uses one logical A/B pair per chip.  This
wrapper expands its initial state to four pairs and orders the CPU oracle by
the same independent shard hash used by the production collector.  The
underlying runner still validates the full beam, histories, pressure updates,
an empty rank, and a bad parent count.  No result here proves GPU equivalence
or physical S3/S4 overlap.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from validation import tpu_v5e4_independent_s4_probe as probe
from validation import tpu_v5e4_s2_prefetch_pressure as pressure


SHARDS = 4
SHARD_SALT = 0x13198a2e03707344
baseline = pressure.baseline
original_build = baseline.build_args


def build_args(*args, **kwargs):
    values = list(original_build(*args, **kwargs))
    streams = values[0].streams
    if streams.a.shape[1] != 1 or streams.hist_a.shape[1] != 2:
        raise ValueError('expected the original single-shard fixture')
    hist_shape = streams.hist_a.shape
    hist_a = np.repeat(streams.hist_a.reshape(hist_shape[0], 1, 2, hist_shape[2]),
                       SHARDS, axis=1).reshape(hist_shape[0], 2 * SHARDS, hist_shape[2])
    hist_b = np.repeat(streams.hist_b.reshape(hist_shape[0], 1, 2, hist_shape[2]),
                       SHARDS, axis=1).reshape(hist_shape[0], 2 * SHARDS, hist_shape[2])
    active = streams.hist_active.copy()
    active[:, 0, :2 * SHARDS] = np.tile([1, 0], SHARDS)
    streams = streams._replace(
        a=np.repeat(streams.a, SHARDS, axis=1),
        b=np.repeat(streams.b, SHARDS, axis=1),
        controls=np.repeat(streams.controls, SHARDS, axis=1),
        hist_a=hist_a, hist_b=hist_b, hist_active=active)
    values[0] = values[0]._replace(streams=streams)
    return tuple(values)


def select_expected(best, width, *, allow_ties=False):
    if not allow_ties or len(best) < width:
        return original_select(best, width, allow_ties=allow_ties)
    cutoff = sorted(candidate[0] for candidate in best.values())[width - 1]

    def rank_shard_hash(item):
        key, candidate = item
        lo = key[0] | key[1] << 32
        hi = key[2] | key[3] << 32
        shard = baseline.route_hash(lo, hi, SHARD_SALT) % SHARDS
        return ((candidate[2] >> 8) & 255, shard, key[3], key[2], key[1], key[0])

    less = sorted((item for item in best.items() if item[1][0] < cutoff), key=rank_shard_hash)
    equal = sorted((item for item in best.items() if item[1][0] == cutoff), key=rank_shard_hash)
    return [candidate for _, candidate in (less + equal)[:width]]


original_select = baseline.select_expected_winners
original_check = baseline.check_success


def check_success(attempt, *args, **kwargs):
    checked = original_check(attempt, *args, **kwargs)
    checked['result_fingerprints'] = {}
    for name, value in (('frontier', attempt.final.frontier),
                        ('history', attempt.final.history),
                        ('target_counts', attempt.target_counts),
                        ('cutoff', attempt.cutoff)):
        array = np.ascontiguousarray(value)
        checked['result_fingerprints'][name] = {
            'shape': list(array.shape), 'dtype': str(array.dtype),
            'sha256': sha256(array.tobytes()).hexdigest()}
    return checked


baseline.build_args = build_args
baseline.select_expected_winners = select_expected
baseline.check_success = check_success


def main():
    if len(sys.argv) < 2 or sys.argv[1] != 'pressure':
        raise ValueError('this wrapper supports the pressure case only')
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    probe.main()
    report = json.loads(output.read_text(encoding='utf-8'))
    report['resident_shards'] = SHARDS
    report['multipair_wrapper_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    report['multipair_oracle_order'] = 'owner, independent shard hash, Hash128'
    temp = output.with_name(output.name + '.multipair-tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, output)


if __name__ == '__main__':
    main()
