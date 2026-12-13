"""Compare FP16 and BF16 CPU score simulations on legal native puzzle states.

This is a precision diagnostic, not a CUDA/TPU execution comparison. The CPU
matrix multiplication and input reduction need not match either device's
accumulation order. Candidate identities are compared before search dedup,
inverse-move filtering, routing and any solution-quality measurement.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import ml_dtypes
import numpy as np


def _digest(data):
    return sha256(data).hexdigest()


def read_bundle(archive_path, manifest_path):
    expected = json.loads(manifest_path.read_text(encoding='utf-8'))
    bundle_hash = expected.pop('bundle_sha256', None)
    if not isinstance(bundle_hash, str) or _digest(archive_path.read_bytes()) != bundle_hash:
        raise ValueError('bundle digest mismatch')
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = archive.getmembers()
        if (len({item.name for item in members}) != len(members)
                or any(not item.isfile() for item in members)
                or {item.name for item in members} != set(expected)):
            raise ValueError('unexpected bundle members')
        contents = {}
        for member in members:
            data = archive.extractfile(member).read()
            if len(data) != expected[member.name]['bytes'] or _digest(data) != expected[member.name]['sha256']:
                raise ValueError(f'bundle content mismatch: {member.name}')
            contents[member.name] = data
    model = json.loads(contents['weights/manifest.json'])
    graph = json.loads(contents['puzzle_info.json'])
    if model['dtype'] != 'fp16' or model['batchnorm'] != 'folded into preceding linear weights':
        raise ValueError('expected FP16 folded-BN model')
    n, classes, h1, h2, blocks, moves = (model[k] for k in
        ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim'))
    central = np.asarray(graph['central_state'], dtype=np.uint8)
    generators = np.asarray(list(graph['generators'].values()), dtype=np.int32)
    if (central.shape != (n,) or generators.shape != (moves, n)
            or np.any(central >= classes)
            or any(not np.array_equal(np.sort(g), np.arange(n)) for g in generators)):
        raise ValueError('model and puzzle geometry do not match')

    def array(name, shape):
        data = contents['weights/' + name + '.fp16']
        result = np.frombuffer(data, dtype='<f2')
        if result.size != int(np.prod(shape)) or not np.all(np.isfinite(result)):
            raise ValueError(f'invalid FP16 array: {name}')
        return result.reshape(shape)

    def dense(name, rows, cols):
        return (array(name + '_weight_hxk', (rows, cols)), array(name + '_bias', (cols,)))

    weights = (dense('input', n * classes, h1), dense('hidden', h1, h2),
               tuple((dense(f'residual{i}_fc1', h2, h2), dense(f'residual{i}_fc2', h2, h2))
                     for i in range(blocks)), dense('output', h2, moves))
    return model, central, generators, weights


def reachable_states(central, generators, count, seed, lengths=(8, 16, 24, 32)):
    if count <= 0:
        raise ValueError('count must be positive')
    rng = np.random.default_rng(seed)
    n = len(central)
    identity = np.arange(n)
    inverse = []
    for move in generators:
        matches = [i for i, candidate in enumerate(generators)
                   if np.array_equal(move[candidate], identity)]
        if len(matches) != 1:
            raise ValueError('each generator must have one inverse')
        inverse.append(matches[0])
    states, paths, seen = [], [], set()
    while len(states) < count:
        length = lengths[len(states) % len(lengths)]
        state, path = central.copy(), []
        for _ in range(length):
            choices = np.arange(len(generators))
            if path:
                choices = choices[choices != inverse[path[-1]]]
            move = int(rng.choice(choices))
            state = state[generators[move]]
            path.append(move)
        key = state.tobytes()
        if key in seen:
            continue
        replay = central.copy()
        for move in path:
            replay = replay[generators[move]]
        if not np.array_equal(replay, state):
            raise AssertionError('generated state does not replay')
        seen.add(key)
        states.append(state)
        paths.append(path)
    padded_paths = np.full((count, max(lengths)), -1, dtype=np.int16)
    for i, path in enumerate(paths):
        padded_paths[i, :len(path)] = path
    return np.stack(states), padded_paths, np.asarray(list(map(len, paths)), np.int16)


def simulated_scores(states, weights, *, classes, precision, chunk=32):
    """CPU float32 accumulation with target-rounded operands/stage outputs."""
    target = {'fp16': np.float16, 'bf16': ml_dtypes.bfloat16}[precision]
    rounded = lambda value: np.asarray(value, dtype=target).astype(np.float32)
    convert_dense = lambda layer: tuple(rounded(value) for value in layer)
    inp, hidden, blocks, output = weights
    inp, hidden, output = map(convert_dense, (inp, hidden, output))
    blocks = tuple((convert_dense(first), convert_dense(second)) for first, second in blocks)
    pos = np.arange(states.shape[1], dtype=np.int32) * classes
    first = []
    for start in range(0, len(states), chunk):
        rows = pos[None, :] + states[start:start + chunk].astype(np.int32)
        sums = inp[0][rows].sum(axis=1, dtype=np.float32) + inp[1]
        first.append(rounded(np.maximum(sums, 0)))
    value = np.concatenate(first)

    def matrix(x, layer):
        return rounded(x @ layer[0])

    value = rounded(np.maximum(matrix(value, hidden) + hidden[1], 0))
    for first, second in blocks:
        branch = rounded(np.maximum(matrix(value, first) + first[1], 0))
        value = rounded(np.maximum((matrix(branch, second) + value) + second[1], 0))
    return matrix(value, output) + output[1]


def summarize(fp16, bf16, widths):
    if fp16.shape != bf16.shape or not (np.isfinite(fp16).all() and np.isfinite(bf16).all()):
        raise ValueError('score arrays must be finite and equally shaped')
    keys_a = np.rint(np.clip(fp16, 0, 300) * 1024).astype(np.uint32)
    keys_b = np.rint(np.clip(bf16, 0, 300) * 1024).astype(np.uint32)
    a, b = keys_a.ravel(), keys_b.ravel()
    ids = np.arange(len(a))
    order_a, order_b = np.lexsort((ids, a)), np.lexsort((ids, b))
    comparisons = []
    for width in widths:
        if not 1 <= width <= len(a):
            raise ValueError('invalid comparison width')
        cutoff_a, cutoff_b = int(a[order_a[width - 1]]), int(b[order_b[width - 1]])
        comparisons.append({
            'k': width, 'stable_index_top_k_overlap': int(np.intersect1d(order_a[:width], order_b[:width]).size),
            'fp16_cutoff': cutoff_a, 'bf16_cutoff': cutoff_b,
            'fp16_strictly_below': int(np.count_nonzero(a < cutoff_a)),
            'bf16_strictly_below': int(np.count_nonzero(b < cutoff_b)),
            'fp16_equal_cutoff': int(np.count_nonzero(a == cutoff_a)),
            'bf16_equal_cutoff': int(np.count_nonzero(b == cutoff_b)),
        })
    delta = np.abs(fp16.astype(np.float64) - bf16.astype(np.float64))
    return keys_a, keys_b, {
        'score_count': int(a.size), 'key_mismatches': int(np.count_nonzero(a != b)),
        'row_argmin_mismatches': int(np.count_nonzero(np.argmin(keys_a, axis=1) != np.argmin(keys_b, axis=1))),
        'max_abs_score_difference': float(delta.max()), 'mean_abs_score_difference': float(delta.mean()),
        'rmse': float(np.sqrt(np.mean(delta * delta))), 'global_top_k': comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--bundle-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--states', type=int, default=256)
    parser.add_argument('--seed', type=int, default=20261124)
    args = parser.parse_args()
    model, center, generators, weights = read_bundle(args.bundle, args.bundle_manifest)
    states, paths, lengths = reachable_states(center, generators, args.states, args.seed)
    fp16 = simulated_scores(states, weights, classes=model['num_classes'], precision='fp16')
    bf16 = simulated_scores(states, weights, classes=model['num_classes'], precision='bf16')
    widths = [k for k in (80, 256, 1024) if k <= fp16.size]
    keys_a, keys_b, metrics = summarize(fp16, bf16, widths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = args.output.with_suffix('.npz')
    np.savez_compressed(arrays, states=states, scramble_moves=paths, scramble_lengths=lengths,
                        fp16_scores=fp16, bf16_scores=bf16, fp16_keys=keys_a, bf16_keys=keys_b)
    report = {
        'status': 'measured',
        'scope': 'CPU simulations with FP16 versus BF16 weights and stage rounding; not GPU or TPU execution',
        'limitations': ['CPU reduction order can differ from GPU and TPU',
                        'no search deduplication, move filtering, distributed routing, or solution-quality measurement',
                        'top-k ties use stable flattened candidate index only for this diagnostic'],
        'input_bundle_sha256': _digest(args.bundle.read_bytes()),
        'input_manifest_sha256': _digest(args.bundle_manifest.read_bytes()),
        'validator_sha256': _digest(Path(__file__).read_bytes()),
        'arrays_sha256': _digest(arrays.read_bytes()),
        'seed': args.seed, 'reachable_unique_parents': args.states,
        'scramble_lengths': [8, 16, 24, 32], 'model': {k: model[k] for k in
            ('state_len', 'num_classes', 'hd1', 'hd2', 'nrd', 'output_dim')},
        'metrics': metrics,
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
