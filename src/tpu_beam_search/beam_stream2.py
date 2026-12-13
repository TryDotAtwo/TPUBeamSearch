"""Immediate-child Stream2 primitive (K1=K2=0), not the solved collector.

The caller prepares valid permutations/state values and a count <= parent
capacity. Zobrist padding rows must be zero for the production contract.
Only hashes and flags leave the kernel; no child-state array is materialized.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .tpu_layout import pad_to_multiple


def _take_clipped(vector, indices):
    # Mosaic rejects GatherScatterMode.CLIP; make the bound explicit first.
    indices = jnp.clip(indices, 0, vector.shape[0] - 1)
    return jnp.take_along_axis(vector, indices, axis=0, mode='promise_in_bounds')


def _hash_goal_tile128(parents, generators, central, zobrist_words, count, *, interpret):
    """Correctness baseline for 128-byte states using aligned TPU tile reads.

    Equality/reduction replaces wide dynamic gathers that abort Mosaic on v5e.
    The temporary square tiles and Python-unrolled source rows are deliberately
    bounded; this is not a throughput-optimized Stream 2 implementation.
    """
    batch, width = parents.shape
    moves = generators.shape[0]
    classes = zobrist_words.shape[1] // width
    capacity = pad_to_multiple(batch * moves, 128)

    def kernel(pr, gr, cr, zr, nr, hashes, goals, validity):
        lane = pl.program_id(0) * 128 + jnp.arange(128)
        parent, move = lane // moves, lane % moves
        valid = (parent < batch) & (parent.astype(jnp.uint32) < nr[0])
        elements = jnp.arange(128, dtype=jnp.int32)

        def position(p, acc):
            h0, h1, h2, h3, goal = acc
            source = jnp.zeros((128,), jnp.int32)
            for m in range(moves):
                selected = jnp.sum(jnp.where(elements == p, gr[m, :], jnp.int32(0)),
                                   dtype=jnp.int32)
                source = jnp.where(move == m, selected, source)
            value = jnp.zeros((128,), jnp.uint32)
            for b in range(batch):
                row = pr[b, :].astype(jnp.int32)
                selected = jnp.where(elements[:, None] == source[None, :],
                                     row[:, None], jnp.int32(0))
                child = jnp.sum(selected, axis=0, dtype=jnp.int32).astype(jnp.uint32)
                value = jnp.where(parent == b, child, value)
            address = p * classes + value.astype(jnp.int32)

            def lookup(word):
                result = jnp.zeros((128,), jnp.uint32)
                if classes <= 8:
                    # The already validated small-table implementation keeps
                    # its static aligned reads.
                    for tile in range(zobrist_words.shape[1] // 128):
                        index = jnp.clip(address - tile * 128, 0, 127)
                        row = zr[word, pl.ds(tile * 128, 128)]
                        selected = jnp.where(elements[:, None] == index[None, :],
                                             row[:, None], jnp.uint32(0))
                        found = jnp.sum(selected.astype(jnp.int32), axis=0,
                                        dtype=jnp.int32).astype(jnp.uint32)
                        result = jnp.where((address >= tile * 128) & (address < (tile + 1) * 128),
                                           found, result)
                else:
                    # For one fixed position, all legal class addresses span
                    # at most ceil((127+classes)/128) aligned tiles. Avoid
                    # unrolling one lookup for every tile of the whole table.
                    first = (p * classes) // 128
                    total = zobrist_words.shape[1] // 128
                    for offset in range((classes + 254) // 128):
                        tile = jnp.minimum(first + offset, total - 1)
                        index = jnp.clip(address - tile * 128, 0, 127)
                        row = zr[word, pl.ds(tile * 128, 128)]
                        selected = jnp.where(elements[:, None] == index[None, :],
                                             row[:, None], jnp.uint32(0))
                        found = jnp.sum(selected.astype(jnp.int32), axis=0,
                                        dtype=jnp.int32).astype(jnp.uint32)
                        result = jnp.where((address >= tile * 128) & (address < (tile + 1) * 128),
                                           found, result)
                return result

            expected = jnp.sum(jnp.where(elements == p, cr[:].astype(jnp.int32), jnp.int32(0)),
                               dtype=jnp.int32).astype(jnp.uint32)
            return (h0 ^ lookup(0), h1 ^ lookup(1), h2 ^ lookup(2), h3 ^ lookup(3),
                    goal & (value == expected).astype(jnp.uint32))

        zero = jnp.zeros((128,), jnp.uint32)
        h0, h1, h2, h3, goal = jax.lax.fori_loop(
            0, 128, position, (zero, zero, zero, zero, valid.astype(jnp.uint32)))
        hashes[...] = jnp.where(valid[None, :], jnp.stack((h0, h1, h2, h3)), jnp.uint32(0))
        goals[...] = goal[None, :]
        validity[...] = valid[None, :].astype(jnp.uint32)

    return pl.pallas_call(kernel,
        out_shape=(jax.ShapeDtypeStruct((4, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32)),
        in_specs=tuple(pl.BlockSpec(x.shape) for x in
                       (parents, generators, central, zobrist_words, count)),
        out_specs=tuple(pl.BlockSpec((rows, 128), lambda i: (0, i)) for rows in (4, 1, 1)),
        grid=(capacity // 128,), interpret=interpret,
        name='beam_stream2_immediate_hash_goal_tile128')(
            parents, generators, central, zobrist_words, count)


def _hash_goal_wide(parents, generators, central, zobrist_words, count, *, interpret):
    """Experimental 256-byte state path with aligned 128-element tile reads.

    Source positions and parent bytes can cross the tile boundary. Unlike the
    generic fallback this does not use rank-one dynamic gathers, but its TPU
    compilation, memory use and performance remain to be measured on hardware.
    """
    batch, width = parents.shape
    moves = generators.shape[0]
    classes = zobrist_words.shape[1] // width
    capacity = pad_to_multiple(batch * moves, 128)

    def kernel(pr, gr, cr, zr, nr, hashes, goals, validity):
        lane = pl.program_id(0) * 128 + jnp.arange(128)
        parent, move = lane // moves, lane % moves
        valid = (parent < batch) & (parent.astype(jnp.uint32) < nr[0])
        elements = jnp.arange(128, dtype=jnp.int32)

        def position(p, acc):
            h0, h1, h2, h3, goal = acc
            source = jnp.zeros((128,), jnp.int32)
            for m in range(moves):
                selected = jnp.int32(0)
                for tile in range(width // 128):
                    row = gr[m, pl.ds(tile * 128, 128)]
                    selected += jnp.sum(jnp.where(elements + tile * 128 == p, row, jnp.int32(0)),
                                        dtype=jnp.int32)
                source = jnp.where(move == m, selected, source)

            value = jnp.zeros((128,), jnp.uint32)
            for b in range(batch):
                child = jnp.zeros((128,), jnp.int32)
                for tile in range(width // 128):
                    row = pr[b, pl.ds(tile * 128, 128)].astype(jnp.int32)
                    selected = jnp.where(elements[:, None] + tile * 128 == source[None, :],
                                         row[:, None], jnp.int32(0))
                    child += jnp.sum(selected, axis=0, dtype=jnp.int32)
                value = jnp.where(parent == b, child.astype(jnp.uint32), value)
            address = p * classes + value.astype(jnp.int32)

            def lookup(word):
                result = jnp.zeros((128,), jnp.uint32)
                total = zobrist_words.shape[1] // 128
                # For <=8 classes, preserve the static aligned-table strategy
                # used by the existing 128-byte implementation.
                count_tiles = total if classes <= 8 else (classes + 254) // 128
                first = jnp.int32(0) if classes <= 8 else (p * classes) // 128
                for offset in range(count_tiles):
                    tile = offset if classes <= 8 else jnp.minimum(first + offset, total - 1)
                    index = jnp.clip(address - tile * 128, 0, 127)
                    row = zr[word, pl.ds(tile * 128, 128)]
                    selected = jnp.where(elements[:, None] == index[None, :],
                                         row[:, None], jnp.uint32(0))
                    found = jnp.sum(selected.astype(jnp.int32), axis=0,
                                    dtype=jnp.int32).astype(jnp.uint32)
                    result = jnp.where((address >= tile * 128) & (address < (tile + 1) * 128),
                                       found, result)
                return result

            expected = jnp.int32(0)
            for tile in range(width // 128):
                row = cr[pl.ds(tile * 128, 128)].astype(jnp.int32)
                expected += jnp.sum(jnp.where(elements + tile * 128 == p, row, jnp.int32(0)),
                                    dtype=jnp.int32)
            return (h0 ^ lookup(0), h1 ^ lookup(1), h2 ^ lookup(2), h3 ^ lookup(3),
                    goal & (value == expected.astype(jnp.uint32)).astype(jnp.uint32))

        zero = jnp.zeros((128,), jnp.uint32)
        h0, h1, h2, h3, goal = jax.lax.fori_loop(
            0, width, position, (zero, zero, zero, zero, valid.astype(jnp.uint32)))
        hashes[...] = jnp.where(valid[None, :], jnp.stack((h0, h1, h2, h3)), jnp.uint32(0))
        goals[...] = goal[None, :]
        validity[...] = valid[None, :].astype(jnp.uint32)

    return pl.pallas_call(kernel,
        out_shape=(jax.ShapeDtypeStruct((4, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32)),
        in_specs=tuple(pl.BlockSpec(x.shape) for x in
                       (parents, generators, central, zobrist_words, count)),
        out_specs=tuple(pl.BlockSpec((rows, 128), lambda i: (0, i)) for rows in (4, 1, 1)),
        grid=(capacity // 128,), interpret=interpret,
        name='beam_stream2_immediate_hash_goal_wide')(
            parents, generators, central, zobrist_words, count)


def pallas_hash_goal(parents, generators, central, zobrist_words, count, *,
                     tile_candidates=128, interpret=False):
    if parents.ndim != 2 or parents.dtype != jnp.uint8 or min(parents.shape) <= 0:
        raise ValueError('parents must be nonempty uint8 [B,S]')
    batch, width = parents.shape
    if (generators.ndim != 2 or generators.shape[1] != width
            or generators.shape[0] <= 0 or generators.dtype != jnp.int32):
        raise ValueError('generators must be int32 [MOVE_COUNT,S]')
    if central.shape != (width,) or central.dtype != jnp.uint8:
        raise ValueError('central must be uint8 [S]')
    if (zobrist_words.ndim != 2 or zobrist_words.shape[0] != 4
            or zobrist_words.shape[1] % width or zobrist_words.shape[1] < width
            or zobrist_words.dtype != jnp.uint32):
        raise ValueError('zobrist_words must be uint32 [4,S*NUM_CLASSES]')
    if count.shape != (1,) or count.dtype != jnp.uint32:
        raise ValueError('count must be uint32 [1]')
    if not isinstance(tile_candidates, int) or tile_candidates <= 0 or tile_candidates % 128:
        raise ValueError('tile_candidates must be a positive multiple of 128')
    moves = generators.shape[0]
    classes = zobrist_words.shape[1] // width
    capacity = pad_to_multiple(batch * moves, tile_candidates)
    if width == 128 and tile_candidates == 128:
        return _hash_goal_tile128(parents, generators, central, zobrist_words, count,
                                  interpret=interpret)
    if width == 256 and tile_candidates == 128:
        return _hash_goal_wide(parents, generators, central, zobrist_words, count,
                               interpret=interpret)

    def kernel(pr, gr, cr, zr, nr, hashes, goals, validity):
        lane = pl.program_id(0) * tile_candidates + jnp.arange(tile_candidates)
        parent = lane // moves
        move = lane % moves
        valid = (parent < batch) & (parent.astype(jnp.uint32) < nr[0])
        safe_parent = jnp.minimum(parent, batch - 1)
        parent_values = pr[...].reshape(-1)
        permutation = gr[...].reshape(-1)
        table = zr[...]
        central_values = cr[...].astype(jnp.uint32)

        def position(p, acc):
            h0, h1, h2, h3, goal = acc
            source = _take_clipped(permutation, move * width + p)
            value = _take_clipped(parent_values, safe_parent * width + source)
            address = p * classes + value.astype(jnp.int32)
            return (h0 ^ _take_clipped(table[0], address),
                    h1 ^ _take_clipped(table[1], address),
                    h2 ^ _take_clipped(table[2], address),
                    h3 ^ _take_clipped(table[3], address),
                    goal & (value.astype(jnp.uint32) == _take_clipped(
                        central_values, jnp.full((tile_candidates,), p, jnp.int32))))

        zero = jnp.zeros((tile_candidates,), jnp.uint32)
        h0, h1, h2, h3, goal = jax.lax.fori_loop(
            0, width, position, (zero, zero, zero, zero, valid))
        hashes[...] = jnp.where(valid[None, :], jnp.stack((h0, h1, h2, h3)), 0)
        goals[...] = goal[None, :].astype(jnp.uint32)
        validity[...] = valid[None, :].astype(jnp.uint32)

    return pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((4, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32)),
        in_specs=tuple(pl.BlockSpec(x.shape)
                       for x in (parents, generators, central, zobrist_words, count)),
        out_specs=tuple(pl.BlockSpec((rows, tile_candidates), lambda i: (0, i))
                        for rows in (4, 1, 1)),
        grid=(capacity // tile_candidates,), interpret=interpret,
        name='beam_stream2_immediate_hash_goal',
    )(parents, generators, central, zobrist_words, count)
