"""Validate and project target-indexed history before deferred publication."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

from .beam_history import (
    COMPACT_HISTORY_VALID,
    compact_final_history_allowed,
    compact_final_history_parent_capacity,
    unpack_final_history_word,
)


def make_sharded_checked_history_export(mesh, *, move_count, extended_edges=False):
    """Export rank-local compact history or lo, hi, and route with a common flag.

    Slots are in target order after the final coverage check. Target counts
    and source parent bounds are replicated. Use only the prefix of each
    returned plane, and discard it on invalid. For extended graph edges the
    bound is [0, previous_count] and the low word also identifies the source.
    """
    world_size = mesh.size
    if (mesh.axis_names != ('core',) or not 1 <= world_size <= 1 << 16
            or type(move_count) is not int or not 1 <= move_count <= 256):
        raise ValueError('invalid checked history mesh or move count')
    if extended_edges and move_count != 1 << 8:
        raise ValueError('extended graph edges require the full route byte')
    parent_capacity = compact_final_history_parent_capacity(world_size)

    def local_export(history, counts, previous_bounds):
        history = history[0]
        capacity = history.shape[0] * 128
        count = counts[lax.axis_index('core')]
        ordinals = jnp.arange(capacity, dtype=jnp.uint32).reshape(-1, 128)
        live = ordinals < count
        if history.shape[1] == 1:
            words = history[:, 0, :]
            lo, route = unpack_final_history_word(words, world_size=world_size)
            source = route >> jnp.uint32(16)
            owner = (route >> jnp.uint32(8)) & jnp.uint32(255)
            safe_source = jnp.minimum(source, jnp.uint32(world_size - 1))
            bound_lo = previous_bounds[safe_source, 0]
            bounds_invalid = jnp.any((previous_bounds[:, 1] != 0)
                | (previous_bounds[:, 0] > parent_capacity))
            live_ok = ((words & jnp.uint32(COMPACT_HISTORY_VALID)) != 0)
            live_ok &= (lo < bound_lo) & (source < world_size) & (owner < world_size)
            live_ok &= (route & jnp.uint32(255)) < move_count
            invalid = bounds_invalid | jnp.any(jnp.where(live, ~live_ok, words != 0))
            compact = words.reshape(1, capacity)
        else:
            lo, hi, route, target, valid = (history[:, plane, :] for plane in range(5))
            source = route >> jnp.uint32(16)
            safe_source = jnp.minimum(source, jnp.uint32(world_size - 1))
            bound_lo, bound_hi = jnp.moveaxis(previous_bounds[safe_source], -1, 0)
            parent_ok = (hi < bound_hi) | ((hi == bound_hi) & (lo < bound_lo))
            route_ok = (source < world_size) & ((route & jnp.uint32(255)) < move_count)
            if extended_edges:
                from .beam_adjacency import EDGE_GROUP_BITS

                parent_ok &= bound_lo == 0
                route_ok &= (lo >> jnp.uint32(EDGE_GROUP_BITS)) == source
            live_ok = (valid == 1) & (target == ordinals) & route_ok & parent_ok
            invalid = jnp.any(jnp.where(live, ~live_ok, valid != 0))
            compact = history[:, :3, :].transpose(1, 0, 2).reshape(3, capacity)
        invalid |= count > capacity
        common_invalid = lax.pmax(invalid.astype(jnp.uint32), 'core').astype(jnp.bool_)
        return compact[None], common_invalid

    sharded_export = jax.shard_map(
        local_export, mesh=mesh, in_specs=(P('core'), P(), P()),
        out_specs=(P('core'), P()),
    )

    @jax.jit
    def export(history, target_counts, previous_bounds):
        if (history.ndim != 4 or history.shape[0] != world_size
                or history.shape[2] not in (1, 5) or history.shape[3] != 128
                or not 0 < history.shape[1] * 128 < 1 << 32
                or target_counts.shape != (world_size,)
                or previous_bounds.shape != (world_size, 2)
                or any(array.dtype != jnp.uint32
                       for array in (history, target_counts, previous_bounds))):
            raise ValueError('invalid checked history export geometry')
        if history.shape[2] == 1 and not compact_final_history_allowed(
                world_size, move_count, history.shape[1] * 128):
            raise ValueError('invalid compact history export geometry')
        return sharded_export(history, target_counts, previous_bounds)

    return export
