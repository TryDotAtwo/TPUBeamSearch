"""Independently compile and check one K2 stage on four physical v5e chips.

The companion bundle runs each mode in a fresh process so a native compiler
abort cannot hide the other outcomes. This is not a whole-search benchmark.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
from tpu_beam_search.beam_stream2_k2 import pallas_compose_immediate_suffix, pallas_hash_k2_goal
from tpu_beam_search.beam_stream2_k2_loop import pallas_hash_k2_goal_loop
from tpu_beam_search.beam_suffix_hit import pallas_merge_suffix_hit
from tpu_beam_search.beam_suffix_projection import pallas_suffix_projection
from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table
from tpu_beam_search.native_artifacts import make_zobrist_words
from validation.tpu_v5e4_k2_projection_tiled import pallas_tiled_suffix_projection

MODES = ('projection', 'projection_tiled', 'compose', 'merge', 'k2_only', 'k1_k2',
         'k2_loop_tiled_r3', 'k1_k2_loop_tiled_r3')


def fixture(mode):
    if mode not in MODES:
        raise ValueError('unknown K2 probe')
    goal = np.zeros(128, np.uint8)
    goal[:16] = np.arange(16, dtype=np.uint8)
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (2, 128)).copy()
    generators[0, :2] = [1, 0]
    generators[1, :16] = np.roll(np.arange(16, dtype=np.int32), -1)
    radius = 3 if mode.endswith('_r3') else 1
    suffixes = prepare_k2_suffix_table(move_count=2, radius=radius, max_count=15)
    projection = np.zeros((128, 128), np.int32)
    for index, chain in enumerate(((), (0,), (1,))):
        state = np.arange(128, dtype=np.int32)
        for move in chain:
            state = state[generators[move]]
        projection[:, index] = state

    if mode in ('projection', 'projection_tiled'):
        return (generators, suffixes.words), (projection,)
    if mode == 'compose':
        return (generators, projection), (generators[:, projection[:, 1]],)
    if mode == 'merge':
        old_hash = np.arange(4 * 128, dtype=np.uint32).reshape(4, 128)
        old_hit = np.zeros((1, 128), np.uint32)
        old_hit[0, 0] = 1
        ids = np.zeros((1, 128), np.uint32)
        new_hash = old_hash + np.uint32(1234)
        new_hit = np.ones((1, 128), np.uint32)
        valid = np.zeros((1, 128), np.uint32)
        valid[0, :32] = 1
        take = (valid != 0) & (old_hit == 0) & (new_hit != 0)
        return ((old_hash, old_hit, ids, new_hash, new_hit, valid),
                (np.where(take, new_hash, old_hash),
                 np.where(take, np.uint32(1), old_hit),
                 np.where(take, np.uint32(1), ids)))

    rng = np.random.default_rng(20261120)
    parents = np.zeros((16, 128), np.uint8)
    for row in parents:
        row[:16] = rng.permutation(16)
    inverse = np.argsort(generators[1])
    special = goal.copy()
    use_k1 = mode.startswith('k1_k2')
    for _ in range(3 if use_k1 else 2):
        special = special[inverse]
    parents[0] = special
    zobrist = make_zobrist_words(16, 16, seed=20261119)
    k1 = prepare_k1_neighborhood(goal, generators, zobrist, state_len=16,
                                 radius=1, max_entries=16, bucket_count=128)
    near = {bytes(goal)}
    if use_k1:
        near.update(bytes(goal[np.argsort(g)]) for g in generators)
    hashes = np.zeros((4, 128), np.uint32)
    hit = np.zeros((1, 128), np.uint32)
    valid = np.zeros((1, 128), np.uint32)
    solved_hash = hashes.copy()
    ids = hit.copy()

    def hash_state(state):
        return np.bitwise_xor.reduce(zobrist[:, np.arange(128) * 16 + state], axis=1)

    for parent in range(16):
        for move in range(2):
            i = parent * 2 + move
            child = parents[parent, generators[move]]
            hashes[:, i] = solved_hash[:, i] = hash_state(child)
            valid[0, i] = 1
            chains = (chain for depth in range(radius + 1)
                      for chain in itertools.product(range(2), repeat=depth))
            for suffix, chain in enumerate(chains):
                projected = child.copy()
                for m in chain:
                    projected = projected[generators[m]]
                if bytes(projected) in near:
                    solved_hash[:, i] = hash_state(projected)
                    hit[0, i], ids[0, i] = 1, suffix
                    break
    assert ids[0, 1] == 2 and hit[0, 1] == 1
    return ((parents, generators, goal, zobrist, np.array([16], np.uint32),
             k1.table.words, suffixes.words), (hashes, hit, valid, solved_hash, ids))


def run_mode(mode, inputs, *, interpret=False):
    xs = tuple(jnp.asarray(x) for x in inputs)
    if mode == 'projection':
        return (pallas_suffix_projection(*xs, count=3, interpret=interpret),)
    if mode == 'projection_tiled':
        return (pallas_tiled_suffix_projection(*xs, count=3, interpret=interpret),)
    if mode == 'compose':
        return (pallas_compose_immediate_suffix(*xs, suffix_id=1, interpret=interpret),)
    if mode == 'merge':
        return pallas_merge_suffix_hit(*xs, suffix_id=1, interpret=interpret)
    if mode in ('k2_only', 'k1_k2'):
        parents, generators, central, zobrist, count, table, words = xs
        return pallas_hash_k2_goal(parents, generators, central, zobrist, count,
            table if mode == 'k1_k2' else None, words,
            bucket_count=128 if mode == 'k1_k2' else 0, suffix_count=3, interpret=interpret)
    if mode in ('k2_loop_tiled_r3', 'k1_k2_loop_tiled_r3'):
        parents, generators, central, zobrist, count, table, words = xs
        use_k1 = mode.startswith('k1_k2')
        return pallas_hash_k2_goal_loop(parents, generators, central, zobrist, count,
            table if use_k1 else None, words, bucket_count=128 if use_k1 else 0,
            suffix_count=15, interpret=interpret, projection_fn=pallas_tiled_suffix_projection)
    raise ValueError('unknown K2 probe')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    devices = jax.local_devices(backend='tpu')
    if len(devices) != 4 or len({d.id for d in devices}) != 4 or any(
            d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices):
        raise RuntimeError('requires four distinct physical v5e TPU chips')
    inputs, expected = fixture(args.mode)
    tracked = sorted((ROOT / 'src').rglob('*.py')) + [
        Path(__file__).resolve(), ROOT / 'validation' / 'tpu_v5e4_k2_projection_tiled.py']
    report = {'mode': args.mode, 'status': 'prepared', 'exact': False,
              'scope': 'isolated K2 operation, not complete beam or performance',
              'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                for p in tracked},
              'inputs_sha256': [sha256(x.tobytes()).hexdigest() for x in inputs],
              'expected_sha256': [sha256(x.tobytes()).hexdigest() for x in expected],
              'runtime': {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                          'libtpu': version('libtpu'),
                          'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}}

    def save():
        temporary = args.output / 'probe.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.output / 'probe.json')

    save()
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    shard = jax.sharding.NamedSharding(mesh, part)
    placed = tuple(jax.device_put(np.broadcast_to(x, (4,) + x.shape).copy(), shard) for x in inputs)

    def local(*xs):
        return tuple(y[None] for y in run_mode(args.mode, tuple(x[0] for x in xs)))

    mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * len(inputs),
                                   out_specs=(part,) * len(expected), check_vma=False))
    report['status'] = 'lowering'
    save()
    lowered = mapped.lower(*placed)
    (args.output / 'lowered.mlir').write_text(lowered.as_text(), encoding='utf-8')
    report['status'] = 'compiling'
    save()
    compiled = lowered.compile()
    (args.output / 'compiled.hlo.txt').write_text(compiled.as_text(), encoding='utf-8')
    report['status'] = 'executing'
    save()
    actual = tuple(np.asarray(x) for x in jax.block_until_ready(compiled(*placed)))
    mismatches = [[int(np.count_nonzero(row != want)) for row in got]
                  for got, want in zip(actual, expected, strict=True)]
    report.update(status='executed', mismatches=mismatches,
                  exact=all(n == 0 for output in mismatches for n in output))
    save()
    raise SystemExit(0 if report['exact'] else 1)


if __name__ == '__main__':
    main()
