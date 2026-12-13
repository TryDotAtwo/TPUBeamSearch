"""Compile incremental Stream2 hash probes in separate physical-TPU processes."""
import argparse
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import numpy as np

sys.path.insert(0, '/opt/tpu-beam-run/work/validation')
from tpu_v5e4_fixed_depth import make_inputs
from tpu_beam_search.beam_stream2 import _take_clipped


def build_probe(level):
    def call(parents, generators, central, zobrist, count):
        batch, width = parents.shape
        moves, classes = generators.shape[0], zobrist.shape[1] // width
        def kernel(pr, gr, cr, zr, nr, hashes, goals, validity):
            lane = jnp.arange(128)
            parent, move = lane // moves, lane % moves
            valid = (parent < batch) & (parent.astype(jnp.uint32) < nr[0])
            safe_parent = jnp.minimum(parent, batch - 1)
            if level >= 5:
                elements = jnp.arange(128, dtype=jnp.int32)
                def position(p, acc):
                    h0, h1, h2, h3, goal = acc
                    source = jnp.zeros((128,), jnp.int32)
                    for m in range(moves):
                        chosen = jnp.sum(jnp.where(elements == p, gr[m, :], jnp.int32(0)), dtype=jnp.int32)
                        source = jnp.where(move == m, chosen, source)
                    if level in (5, 9):
                        h0 ^= source.astype(jnp.uint32)
                    if level >= 6:
                        value = jnp.zeros((128,), jnp.uint32)
                        for b in range(batch):
                            row = pr[b, :].astype(jnp.int32)
                            if level >= 9:
                                gathered = jnp.sum(jnp.where(elements[:, None] == source[None, :],
                                    row[:, None], jnp.int32(0)), axis=0, dtype=jnp.int32).astype(jnp.uint32)
                            else:
                                gathered = jnp.take_along_axis(row.astype(jnp.uint32), source,
                                    axis=0, mode='promise_in_bounds')
                            value = jnp.where(parent == b, gathered, value)
                        if level in (6, 9):
                            h0 ^= value
                    if 7 <= level <= 8 or level >= 10:
                        address = p * classes + value.astype(jnp.int32)
                        def lookup(word):
                            result = jnp.zeros((128,), jnp.uint32)
                            for tile in range(zobrist.shape[1] // 128):
                                index = jnp.clip(address - tile*128, 0, 127)
                                row = zr[word, pl.ds(tile*128, 128)]
                                if level >= 9:
                                    selected = jnp.where(elements[:, None] == index[None, :],
                                                         row[:, None], jnp.uint32(0))
                                    found = jnp.sum(selected.astype(jnp.int32), axis=0,
                                                    dtype=jnp.int32).astype(jnp.uint32)
                                else:
                                    found = jnp.take_along_axis(row, index, axis=0, mode='promise_in_bounds')
                                result = jnp.where((address >= tile*128) & (address < (tile+1)*128), found, result)
                            return result
                        h0 ^= lookup(0)
                        h1 ^= lookup(1)
                        h2 ^= lookup(2)
                        h3 ^= lookup(3)
                    if level == 8 or level >= 11:
                        expected = jnp.sum(jnp.where(elements == p, cr[:].astype(jnp.int32), jnp.int32(0)), dtype=jnp.int32)
                        matches = value == expected.astype(jnp.uint32)
                        goal = goal & (matches.astype(jnp.uint32) if level >= 12 else matches)
                    return h0, h1, h2, h3, goal
                zero = jnp.zeros((128,), jnp.uint32)
                h0, h1, h2, h3, goal = jax.lax.fori_loop(
                    0, width, position, (zero, zero, zero, zero,
                                         valid.astype(jnp.uint32) if level >= 12 else valid))
            elif level:
                parent_values = pr[...].reshape(-1)
                permutation = gr[...].reshape(-1)
                table = zr[...]
                central_values = cr[...].astype(jnp.uint32)
                def position(p, acc):
                    h0, h1, h2, h3, goal = acc
                    source = _take_clipped(permutation, move * width + p)
                    if level == 1:
                        h0 = h0 ^ source.astype(jnp.uint32)
                    if level >= 2:
                        value = _take_clipped(parent_values, safe_parent * width + source)
                        if level == 2:
                            h0 = h0 ^ value.astype(jnp.uint32)
                    if level >= 3:
                        address = p * classes + value.astype(jnp.int32)
                        h0 ^= _take_clipped(table[0], address)
                        h1 ^= _take_clipped(table[1], address)
                        h2 ^= _take_clipped(table[2], address)
                        h3 ^= _take_clipped(table[3], address)
                    if level >= 4:
                        goal &= value.astype(jnp.uint32) == _take_clipped(
                            central_values, jnp.full((128,), p, jnp.int32))
                    return h0, h1, h2, h3, goal
                zero = jnp.zeros((128,), jnp.uint32)
                h0, h1, h2, h3, goal = jax.lax.fori_loop(
                    0, width, position, (zero, zero, zero, zero, valid))
            else:
                h0 = h1 = h2 = h3 = jnp.zeros((128,), jnp.uint32)
                goal = valid
            hashes[...] = jnp.where(valid[None, :], jnp.stack((h0, h1, h2, h3)), 0)
            goals[...] = goal[None, :].astype(jnp.uint32)
            validity[...] = valid[None, :].astype(jnp.uint32)
        return pl.pallas_call(kernel,
            out_shape=(jax.ShapeDtypeStruct((4, 128), jnp.uint32),
                       jax.ShapeDtypeStruct((1, 128), jnp.uint32),
                       jax.ShapeDtypeStruct((1, 128), jnp.uint32)),
            in_specs=tuple(pl.BlockSpec(x.shape) for x in (parents, generators, central, zobrist, count)),
            grid=(1,), name='beam_hash_isolation')(parents, generators, central, zobrist, count)
    return call


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('level', type=int, choices=range(13))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    devices = jax.devices()
    if len(devices) != 4 or any(d.platform != 'tpu' for d in devices):
        raise RuntimeError('requires four physical TPU devices')
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    values = make_inputs()
    inputs = (values[1][:, :16], values[2], values[3], values[4], np.full((4,1), 16, np.uint32))
    shard = jax.sharding.PartitionSpec('core')
    fn = build_probe(args.level)
    def local(*xs):
        return jax.tree.map(lambda x: x[None], fn(*jax.tree.map(lambda x: x[0], xs)))
    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(shard,)*5,
                                out_specs=shard, check_vma=False))
    sharding = jax.sharding.NamedSharding(mesh, shard)
    args.output.write_text('lowering\n')
    lowered = call.lower(*jax.device_put(inputs, sharding))
    args.output.write_text('compiling\n')
    executable = lowered.compile()
    args.output.write_text('compiled\n')
    if args.execute:
        if args.level != 12:
            raise ValueError('exact replay is defined for level 12 only')
        actual = jax.device_get(executable(*jax.device_put(inputs, sharding)))
        hashes, goals, valid = (np.asarray(x) for x in actual)
        for rank in range(4):
            expected_hash = np.zeros((4, 128), np.uint32)
            expected_goal = np.zeros((1, 128), np.uint32)
            expected_valid = np.zeros((1, 128), np.uint32)
            for parent in range(16):
                for move in range(inputs[1].shape[1]):
                    i = parent * inputs[1].shape[1] + move
                    child = inputs[0][rank, parent, inputs[1][rank, move]]
                    addresses = np.arange(child.size) * (inputs[3].shape[2] // child.size) + child
                    expected_hash[:, i] = np.bitwise_xor.reduce(inputs[3][rank][:, addresses], axis=1)
                    expected_goal[0, i] = np.array_equal(child, inputs[2][rank])
                    expected_valid[0, i] = 1
            np.testing.assert_array_equal(hashes[rank], expected_hash)
            np.testing.assert_array_equal(goals[rank], expected_goal)
            np.testing.assert_array_equal(valid[rank], expected_valid)
        args.output.write_text('exact four physical TPU ranks\n')
    print('compiled hash probe level', args.level, flush=True)


if __name__ == '__main__':
    main()
