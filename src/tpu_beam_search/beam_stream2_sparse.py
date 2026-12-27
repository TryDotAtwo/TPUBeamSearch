"""Immediate S2 using a shared parent hash and exact per-move corrections."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from .beam_graph_structure import _CLASS_LANES, _representatives, correction_groups
from .beam_stream2 import _fold_position_rows, _gather_class_keys
from .tpu_layout import pad_to_multiple


class _MoveBucket(NamedTuple):
    delta_keys: jax.Array | np.ndarray
    sources: jax.Array | np.ndarray
    goal_changes: jax.Array | np.ndarray


@jax.tree_util.register_static
@dataclass(frozen=True)
class _HashColumns:
    high_xor: int


class SparseHashPlan(NamedTuple):
    base_keys: jax.Array | np.ndarray
    goal: jax.Array | np.ndarray
    buckets: tuple[_MoveBucket, ...]
    restore_order: jax.Array | np.ndarray | None
    compare_positions: jax.Array | np.ndarray | None = None
    columns: _HashColumns | None = None
    position_xor: jax.Array | np.ndarray | None = None

    @property
    def move_count(self):
        if self.restore_order is not None:
            return self.restore_order.shape[0]
        return sum(bucket.sources.shape[0] for bucket in self.buckets)


def prepare_sparse_hash_inputs(generators, goal, zobrist, *, _checked_fixed=(), _checked_equal=(),
                               reference_move=None, _checked_graph=None):
    """Prepare host arrays from the session's immutable permutation and hash inputs."""
    moves, goal, zobrist = map(np.asarray, (generators, goal, zobrist))
    if (moves.ndim != 2 or moves.dtype != np.int32 or min(moves.shape) <= 0
            or goal.shape != (moves.shape[1],) or goal.dtype != np.uint8
            or zobrist.ndim != 2 or zobrist.shape[0] != 4
            or zobrist.shape[1] % len(goal) or zobrist.dtype != np.uint32):
        raise ValueError('invalid sparse S2 permutation, goal or Zobrist ABI')
    width = len(goal)
    classes = zobrist.shape[1] // width
    if not 1 <= classes <= 256:
        raise ValueError('sparse S2 requires 1..256 Zobrist classes')
    positions = np.arange(width, dtype=np.int32)
    if np.any(np.sort(moves, axis=1) != positions):
        raise ValueError('sparse S2 requires full storage permutations')
    columns = position_xor = None
    if _checked_graph is not None and _checked_graph.s2_high_xor is not None:
        # Index the ORIGINAL random table by logical position and label.
        # Re-key before any change of basis or equal-position XOR reduction.
        masks = _checked_graph.s2_high_xor
        orbits = _checked_graph.orbits
        if isinstance(masks, tuple):
            # Precode this kernel's private input and target. The byte mask
            # clears the high bit and permutes the low bits in one XOR.
            position_xor = np.zeros(width, np.uint8)
            columns = _HashColumns(0)
        else:
            columns = _HashColumns(masks)
            masks = (masks,) * len(orbits)
        raw = zobrist.reshape(4, width, classes)
        one_bank = np.zeros((4, width, _CLASS_LANES), dtype=np.uint32)
        for orbit, mask in zip(orbits, masks, strict=True):
            pos = np.asarray(orbit, dtype=np.int32)
            alphabet = np.unique(goal[pos]).astype(np.int32)
            code = np.where(alphabet < _CLASS_LANES, alphabet,
                            (alphabet - _CLASS_LANES) ^ mask)
            if position_xor is not None:
                position_xor[pos] = _CLASS_LANES | mask
            if np.unique(code).size != len(code) or alphabet[-1] >= classes:
                raise ValueError("sparse S2 projection disagrees with the checked orbit")
            one_bank[:, pos[:, None], code] = raw[:, pos[:, None], alphabet]
        if position_xor is not None:
            # Aligned corrections below now see the injective codes of
            # their own source and target orbits, even with different masks.
            goal = np.where(goal < _CLASS_LANES, goal, goal ^ position_xor)
        # Identity padding has zero keys in the public permutation ABI.
        zobrist, classes = one_bank, _CLASS_LANES
    basis = _checked_graph.reference_permutation if _checked_graph is not None else ()
    if basis or reference_move is not None:
        if basis:
            if reference_move is not None or len(basis) > width:
                raise ValueError("conflicting S2 references or reference longer than state")
            reference = positions.copy()
            reference[:len(basis)] = basis
            if not np.array_equal(np.sort(reference), positions):
                raise ValueError("S2 reference must be a permutation")
        else:
            if type(reference_move) is not int or not 0 <= reference_move < len(moves):
                raise ValueError('S2 reference must be an original move index')
            reference = moves[reference_move]
        # Only relabel destinations in these immutable S2 tables. For s=p[d],
        # Z[d, x[g[d]]] = Z[inv[s], x[g[inv[s]]]], also for the goal test.
        # This moves no parent data and does not alter the scorer or S3.
        inv = np.argsort(reference)
        moves, goal = moves[:, inv], goal[inv]
        zobrist = zobrist.reshape(4, width, classes)[:, inv, :]
    # The input move names the source of each destination. The inverse
    # permutation names the new position of each existing parent value.
    moves, groups, restore_order = correction_groups(moves, _checked_fixed, _checked_equal)
    destinations = np.argsort(moves, axis=1)
    changed = destinations != positions
    padded_width = pad_to_multiple(width, 8)
    padded_classes = pad_to_multiple(classes, 128)
    base = np.pad(zobrist.reshape(4, width, classes),
                  ((0, 0), (0, padded_width - width), (0, padded_classes - classes)))
    base = base.reshape(4, padded_width, padded_classes // 128, 128).transpose(1, 2, 0, 3)

    # The parent hash still includes each original position. Delta keys
    # combine all their contributions before the first device invocation.
    corrections = base
    compare = None
    if _checked_equal:
        corrections = base.copy()
        if _checked_graph is not None and _checked_graph.fold_aligned:
            # For each legal primary label x, consume the original
            # Zobrist contribution at label rho(x) in every aligned copy.
            # Apply this to correction keys only. The parent kernel still
            # reads its original bytes and its own table at every position.
            def codes(labels):
                values = labels.astype(np.int32)
                if columns is not None:
                    values = np.where(values < _CLASS_LANES, values,
                                      (values - _CLASS_LANES) ^ columns.high_xor)
                return divmod(values, _CLASS_LANES)

            copies = {g[0]: g for g in _checked_graph.equal_positions}
            for source, target in _checked_graph.aligned_orbits:
                alphabet, first = np.unique(goal[list(source)], return_index=True)
                src_bank, src_lane = codes(alphabet)
                dst_bank, dst_lane = codes(goal[list(target)][first])
                for j in target:
                    for pos in copies.get(j, (j,)):
                        corrections[pos, src_bank, :, src_lane] = base[pos, dst_bank, :, dst_lane]
        for group in _checked_equal:
            corrections[group[0]] = np.bitwise_xor.reduce(corrections[list(group)], axis=0)
        compare = (_representatives(width, _checked_equal) == positions).astype(np.uint8)

    buckets = []
    for move_ids, support in groups:
        shape = (len(move_ids), support)
        deltas = np.zeros((*shape, *base.shape[1:]), dtype=np.uint32)
        sources = np.full(shape, width, dtype=np.int32)
        goal_changes = np.zeros(shape, dtype=np.uint32)
        for slot, move in enumerate(move_ids):
            source = positions[changed[move]]
            dest = destinations[move, source]
            live = slice(0, len(source))
            deltas[slot, live] = corrections[dest] ^ corrections[source]
            sources[slot, live] = source
            goal_changes[slot, live] = (goal[source].astype(np.uint32)
                                        | (goal[dest].astype(np.uint32) << 8))
        buckets.append(_MoveBucket(deltas, sources, goal_changes))
    return SparseHashPlan(np.ascontiguousarray(base), goal, tuple(buckets), restore_order,
                          compare, columns, position_xor)


def _hash_columns(values, mapping):
    values = values.astype(jnp.uint32)
    low = values & jnp.uint32(_CLASS_LANES - 1)
    if mapping is None:
        return low.astype(jnp.int32), values >= _CLASS_LANES
    if mapping.high_xor:
        low = jnp.where(values >= _CLASS_LANES, low ^ jnp.uint32(mapping.high_xor), low)
    return low.astype(jnp.int32), None


def _position_hashes(table, columns, upper):
    return jnp.stack(tuple(
        _fold_position_rows(_gather_class_keys(table, columns, upper, word),
                            jnp.bitwise_xor)
        for word in range(4)))


def pallas_sparse_hash_goal(parents, plan: SparseHashPlan, count, *, interpret=False):
    """Return the ordinary parent-major Hash128, exact goal and validity tiles."""
    if (parents.ndim != 2 or parents.dtype != jnp.uint8 or min(parents.shape) <= 0
            or count.shape != (1,) or count.dtype != jnp.uint32):
        raise ValueError('invalid sparse S2 parents or count')
    batch, width = parents.shape
    storage_width = pad_to_multiple(width, 8)
    if plan.goal.shape != (width,) or plan.base_keys.shape[0] != storage_width:
        raise ValueError('sparse S2 plan does not match parent width')
    moves = plan.move_count
    parent_tile = 128
    physical_batch = pad_to_multiple(batch, parent_tile)
    groups = physical_batch // parent_tile
    capacity = pad_to_multiple(batch * moves, parent_tile)
    if plan.position_xor is not None:
        # Share the local codes between the parent and all move gathers.
        # Scoring, the frontier and replay keep the original parent bytes.
        parents = jnp.where(parents < _CLASS_LANES, parents, parents ^ plan.position_xor)
    padded = jnp.pad(parents, ((0, physical_batch - batch), (0, storage_width - width)))
    tiles = padded.reshape(groups, parent_tile, storage_width).transpose(0, 2, 1)
    goal = plan.goal
    if plan.compare_positions is not None:
        # Count misses once per class, as do the per-move corrections.
        # 256 is outside the uint8 label alphabet, including label 255.
        goal = jnp.where(plan.compare_positions != 0, goal.astype(jnp.uint32), jnp.uint32(256))
    goal = jnp.pad(goal, (0, storage_width - width))[:, None]

    def parent_kernel(rows, table, target, hashes, misses):
        values = rows[0]
        columns, upper = _hash_columns(values, plan.columns)
        hashes[0] = _position_hashes(table, columns, upper)
        if plan.compare_positions is None:
            mismatch = values != target[...]
        else:
            mismatch = (values.astype(jnp.uint32) != target[...]) & (target[...] < 256)
        misses[0, 0] = _fold_position_rows(mismatch.astype(jnp.int32), jnp.add)

    def parent_spec(width):
        return pl.BlockSpec((1, width, parent_tile), lambda group: (group, 0, 0))

    base_hashes, base_misses = pl.pallas_call(
        parent_kernel, grid=(groups,), interpret=interpret, name='beam_s2_parent_hash',
        in_specs=(parent_spec(storage_width), pl.BlockSpec(plan.base_keys.shape),
                  pl.BlockSpec(goal.shape)),
        out_specs=(parent_spec(4), parent_spec(1)),
        out_shape=(jax.ShapeDtypeStruct((groups, 4, parent_tile), jnp.uint32),
                   jax.ShapeDtypeStruct((groups, 1, parent_tile), jnp.int32)),
    )(tiles, plan.base_keys, goal)

    # Unused positions in each move read the appended zero-byte column.
    extended = jnp.pad(padded[:, :width], ((0, 0), (0, 1)))

    def move_kernel(rows, deltas, targets, parent_hashes, parent_misses, hashes, goals):
        values = rows[0, 0].astype(jnp.uint32)
        columns, upper = _hash_columns(values, plan.columns)
        hashes[0, 0] = parent_hashes[0] ^ _position_hashes(deltas[0], columns, upper)
        goal_bytes = targets[0]
        old_matches = values == (goal_bytes & jnp.uint32(0xff))
        new_matches = values == (goal_bytes >> jnp.uint32(8))
        mismatch_change = old_matches.astype(jnp.int32) - new_matches.astype(jnp.int32)
        missed = parent_misses[0, 0] + _fold_position_rows(mismatch_change, jnp.add)
        goals[0, 0, 0] = (missed == 0).astype(jnp.uint32)

    def result_spec(width):
        return pl.BlockSpec((1, 1, width, parent_tile),
                            lambda move, group: (move, group, 0, 0))

    def move_parent_spec(width):
        return pl.BlockSpec((1, width, parent_tile), lambda move, group: (group, 0, 0))

    def apply_bucket(bucket):
        bucket_moves, support = bucket.sources.shape
        changed_values = jax.lax.gather(
            extended, bucket.sources[..., None],
            dimension_numbers=jax.lax.GatherDimensionNumbers(
                offset_dims=(0,), collapsed_slice_dims=(1,), start_index_map=(1,)),
            slice_sizes=(physical_batch, 1), mode='promise_in_bounds')
        changed_values = changed_values.reshape(
            groups, parent_tile, bucket_moves, support).transpose(2, 0, 3, 1)
        return pl.pallas_call(
            move_kernel, grid=(bucket_moves, groups), interpret=interpret, name='beam_s2_move_delta',
            in_specs=(result_spec(support),
                      pl.BlockSpec((1, *bucket.delta_keys.shape[1:]),
                                   lambda move, group: (move, 0, 0, 0, 0)),
                      pl.BlockSpec((1, support, 1),
                                   lambda move, group: (move, 0, 0)),
                      move_parent_spec(4), move_parent_spec(1)),
            out_specs=(result_spec(4), result_spec(1)),
            out_shape=(jax.ShapeDtypeStruct((bucket_moves, groups, 4, parent_tile), jnp.uint32),
                       jax.ShapeDtypeStruct((bucket_moves, groups, 1, parent_tile), jnp.uint32)),
        )(changed_values, bucket.delta_keys, bucket.goal_changes[..., None],
          base_hashes, base_misses)

    bucket_results = [apply_bucket(bucket) for bucket in plan.buckets]
    if plan.restore_order is None:
        (move_hashes, move_goals), = bucket_results
    else:
        # Restore action IDs before flattening to match score and provenance slots.
        move_hashes, move_goals = (
            jnp.take(jnp.concatenate(tiles, axis=0), plan.restore_order, axis=0, mode='clip')
            for tiles in zip(*bucket_results, strict=True)
        )

    hashes = move_hashes.transpose(2, 1, 3, 0).reshape(4, -1)[:, :capacity]
    goals = move_goals.transpose(2, 1, 3, 0).reshape(1, -1)[:, :capacity]
    parent_ids = jnp.arange(capacity, dtype=jnp.uint32)[None, :] // jnp.uint32(moves)
    live = (parent_ids < batch) & (parent_ids < count[0])
    return (jnp.where(live, hashes, jnp.uint32(0)),
            jnp.where(live, goals, jnp.uint32(0)), live.astype(jnp.uint32))


def pallas_sparse_hash_goal_window(parent_slots, plan, parent_counts, *, interpret=False):
    """Share physical parent tiles while preserving each original slot's live prefix."""
    rings, slots, parents, state_width = parent_slots.shape
    parent_rows = parent_slots.reshape(-1, state_width)
    move_count = plan.move_count
    slot_width = parents * move_count
    hashes, found, _ = pallas_sparse_hash_goal(
        parent_rows, plan, jnp.asarray([parent_rows.shape[0]], jnp.uint32),
        interpret=interpret)

    live_counts = jnp.where(parent_counts <= parents, parent_counts, jnp.uint32(0))
    valid = (jnp.arange(slot_width, dtype=jnp.uint32)[None, None, None, :]
             < live_counts[..., None, None] * jnp.uint32(move_count))

    def restore_slots(values):
        rows = values.shape[0]
        restored = values[:, :rings * slots * slot_width].reshape(
            rows, rings, slots, slot_width).transpose(1, 2, 0, 3)
        return jnp.where(valid, restored, jnp.uint32(0))

    # The shared hash pass packs logical children contiguously. Restore
    # each S2 tile boundary only after splitting by logical slot width.
    tail = pad_to_multiple(slot_width, 128) - slot_width

    def physical(x):
        return jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, tail))) if tail else x

    return (physical(restore_slots(hashes)), physical(restore_slots(found)),
            physical(valid.astype(jnp.uint32)))
