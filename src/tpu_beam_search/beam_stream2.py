"""Immediate-child Stream2 primitive (K1=K2=0), not the solved collector.

The caller prepares valid source-index permutations and a count <= parent
capacity. Storage padding uses identity positions and zero Zobrist rows.
Labels are bytes. Source indices address the whole physical row.
Only hashes and flags leave the kernel; no child-state array is materialized.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .tpu_layout import pad_to_multiple


# One minor-axis gather reads up to 128 packed uint32 words per parent.
PARENT_TILE_BYTES = 128 * 4


def generator_tile_bytes(width, moves):
    """S2 source index operand after grouping by 128 actions."""
    source_width = (width + 3) // 4 if width <= 1 << 8 else width
    return 4 * source_width * ((moves + 127) // 128) * 128


def _pack_zobrist_gather_tiles(zobrist_words, *, width):
    """Store each position's class groups in 128-lane gather order."""
    if (not hasattr(zobrist_words, 'shape') or len(zobrist_words.shape) != 2
            or zobrist_words.shape[0] != 4 or type(width) is not int
            or width <= 0 or zobrist_words.shape[1] % width):
        raise ValueError('Zobrist table must be uint32 [4,width*classes]')
    classes = zobrist_words.shape[1] // width
    if classes <= 0:
        raise ValueError('Zobrist table must contain at least one class')
    class_groups = (classes + 127) // 128
    padded = jnp.pad(
        zobrist_words.reshape((4, width, classes)),
        ((0, 0), (0, 0), (0, class_groups * 128 - classes)),
    )
    # Positions are indexed as rows of the ref, outside the minor tiled axes.
    # Each row supplies one 128-wide class vector per Hash128 word.
    return padded.reshape((4, width, class_groups, 128)).transpose((1, 2, 0, 3))


def _fold_position_rows(values, combine):
    extent = 1 << (values.shape[0] - 1).bit_length()
    values = jnp.pad(values, ((0, extent - values.shape[0]), (0, 0)))
    while extent > 1:
        extent //= 2
        values = combine(values[:extent], values[extent:])
    return values[0]


def _gather_class_keys(table, columns, upper, word):
    lower_keys = jnp.take_along_axis(
        table[:, 0, word, :], columns, axis=1, mode='promise_in_bounds')
    if upper is None:
        # An orbit-checked sparse plan already maps every reachable label
        # into the sole bank. Unmapped inputs retain the upper-lane guard.
        return lower_keys
    upper_keys = jnp.uint32(0)
    if table.shape[1] > 1:
        upper_keys = jnp.take_along_axis(
            table[:, 1, word, :], columns, axis=1, mode='promise_in_bounds')
    return jnp.where(upper, upper_keys, lower_keys)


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
    capacity = pad_to_multiple(batch * moves, tile_candidates)
    packed_width = (width + 3) // 4
    parent_groups = (batch + 127) // 128
    move_groups = (moves + 127) // 128

    # Pack four bytes per uint32 word: TPU dynamic_gather requires the gathered
    # element width to match its i32 indices. Split parent/move IDs into
    # 128-row groups so every dynamic gather reads one vector-register tile.
    byte_padding = packed_width * 4 - width
    parent_padding = parent_groups * 128 - batch
    move_padding = move_groups * 128 - moves
    padded_parents = jnp.pad(
        parents, ((0, parent_padding), (0, byte_padding)))

    def pack_four_bytes(values):
        values = values.astype(jnp.uint32).reshape(
            values.shape[:-1] + (packed_width, 4))
        return (values[..., 0] | (values[..., 1] << jnp.uint32(8))
                | (values[..., 2] << jnp.uint32(16))
                | (values[..., 3] << jnp.uint32(24)))

    packed_parents = pack_four_bytes(padded_parents)
    parent_tiles = packed_parents.reshape(
        (parent_groups, 128, packed_width)).transpose((0, 2, 1))

    # Only a permutation of <= 256 positions has byte-sized sources by
    # construction. For wider rows keep int32 positions, including the
    # supplied identity tail. The move gather still indexes 128 actions.
    byte_sources = width <= 1 << 8
    source_rows = jnp.pad(
        generators, ((0, move_padding), (0, byte_padding if byte_sources else 0)))
    if byte_sources:
        source_rows = pack_four_bytes(source_rows)
    source_width = source_rows.shape[1]
    generator_tiles = source_rows.reshape(
        (move_groups, 128, source_width)).transpose((0, 2, 1))
    central_tile = jnp.broadcast_to(central.astype(jnp.uint32)[:, None],
                                    (width, tile_candidates))
    zobrist_tiles = _pack_zobrist_gather_tiles(
        zobrist_words, width=width)
    tiled_parent = tile_candidates == 128
    if tiled_parent:
        # A group of 128 parents covers exactly MOVE_COUNT candidate tiles.
        parent_spec = pl.BlockSpec((1, packed_width, 128), lambda i: (i // moves, 0, 0))
    else:
        parent_spec = pl.BlockSpec(parent_tiles.shape)

    def kernel(pr, gr, cr, zr, nr, hashes, goals, validity):
        # Mosaic TPU supports take_along_axis when the gather axis is an
        # explicit vector-register dimension. Parent and move IDs choose a
        # 128-row group; gather within each group, then select its owner.
        lane = (pl.program_id(0).astype(jnp.int32) * tile_candidates
                + jnp.arange(tile_candidates, dtype=jnp.int32))[:, None]
        parent = lane // moves
        move = lane % moves
        valid = (parent < batch) & (parent.astype(jnp.uint32) < nr[0])
        safe_parent = jnp.minimum(parent, batch - 1)
        parent_columns = jnp.broadcast_to(
            (safe_parent % 128).T, (packed_width, tile_candidates))
        if tiled_parent:
            parent_by_candidate = jnp.take_along_axis(
                pr[0], parent_columns, axis=1, mode='promise_in_bounds')
        else:
            parent_group = safe_parent // 128
            parent_by_candidate = jnp.zeros(
                (packed_width, tile_candidates), jnp.uint32)
            for group in range(parent_groups):
                local_values = jnp.take_along_axis(
                    pr[group], parent_columns, axis=1, mode='promise_in_bounds')
                parent_by_candidate = jnp.where(
                    parent_group.T == group, local_values, parent_by_candidate)
        parent_values = parent_by_candidate.T

        move_columns = jnp.broadcast_to(
            (move % 128).T, (source_width, tile_candidates))
        if move_groups == 1:
            permutation_by_candidate = jnp.take_along_axis(
                gr[0], move_columns, axis=1, mode='promise_in_bounds')
        else:
            move_group = move // 128
            permutation_by_candidate = jnp.zeros(
                (source_width, tile_candidates), gr.dtype)
            for group in range(move_groups):
                local_permutation = jnp.take_along_axis(
                    gr[group], move_columns, axis=1, mode='promise_in_bounds')
                permutation_by_candidate = jnp.where(
                    move_group.T == group, local_permutation, permutation_by_candidate)
        if byte_sources:
            positions = jnp.arange(width, dtype=jnp.int32)
            position_words = jnp.broadcast_to(positions[None, :] // 4,
                                              (tile_candidates, width))
            source_words = jnp.take_along_axis(
                permutation_by_candidate.T, position_words, axis=1,
                mode='promise_in_bounds')
            source = ((source_words >> ((positions % 4) * 8).astype(jnp.uint32)[None, :])
                      & jnp.uint32(0xff)).astype(jnp.int32)
        else:
            source = permutation_by_candidate.T
        # Four parent labels per word keep a 512-byte row in 128 gather lanes.
        child_words = jnp.take_along_axis(
            parent_values, source // 4, axis=1, mode='promise_in_bounds')
        child = (child_words >> ((source % 4) * 8).astype(jnp.uint32)) & jnp.uint32(0xff)
        mismatches = (child.T != cr[...]).astype(jnp.uint32)
        goal = valid.T & (_fold_position_rows(mismatches, jnp.bitwise_or)[None, :] == 0)

        # The child byte selects one of two banks with the same 7-bit
        # column. A partial bank already has zero keys after the last class.
        columns = (child.T & jnp.uint32(127)).astype(jnp.int32)
        upper = child.T >= jnp.uint32(128)
        hash_planes = []
        for word in range(4):
            keys = _gather_class_keys(zr, columns, upper, word)
            hash_planes.append(_fold_position_rows(keys, jnp.bitwise_xor))
        hash_acc = jnp.stack(hash_planes)
        hashes[...] = jnp.where(valid.T, hash_acc, 0)
        goals[...] = goal.astype(jnp.uint32)
        validity[...] = valid.T.astype(jnp.uint32)

    return pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((4, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((1, capacity), jnp.uint32)),
        in_specs=(parent_spec, *(pl.BlockSpec(x.shape) for x in
                   (generator_tiles, central_tile, zobrist_tiles, count))),
        out_specs=tuple(pl.BlockSpec((rows, tile_candidates), lambda i: (0, i))
                        for rows in (4, 1, 1)),
        grid=(capacity // tile_candidates,), interpret=interpret,
        name='beam_stream2_immediate_hash_goal',
    )(parent_tiles, generator_tiles, central_tile, zobrist_tiles, count)
