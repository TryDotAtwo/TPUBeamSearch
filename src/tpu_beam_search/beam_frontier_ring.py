"""Rank-local frontier slices for fixed-size donor candidate rings."""
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


MAX_RINGS_PER_CONSUME = 16


def word_feature_window(enabled, decoded_width, parents, slots, rings):
    """The window reader can return 150 logical labels without the decoded tail."""
    return (enabled and rings > 1 and slots == 1 and decoded_width == 160
            and parents % 8 == 0
            and os.environ.get('TPUBS_EXPERIMENTAL_WORD_FEATURES') in (None, '1'))


def validate_rings_per_consume(width):
    """Keep the CLI, geometry planner and executable on the same window ABI."""
    if type(width) is not int or not 1 <= width <= MAX_RINGS_PER_CONSUME:
        raise ValueError(f'rings_per_consume must be an integer in [1,{MAX_RINGS_PER_CONSUME}]')


class FrontierRingInputs(NamedTuple):
    parent_slots: jax.Array
    parent_counts: jax.Array
    parent_bases: jax.Array
    payload_ring_base: jax.Array
    error: jax.Array


def _validate_geometry(frontier, frontier_count, ring_index, parents_per_slot,
                       slot_count, move_count):
    if (frontier.ndim != 2 or frontier.dtype != jnp.uint8
            or not 0 < frontier.shape[0] < 0x7fffffff
            or not frontier.shape[1]):
        raise ValueError('frontier must be nonempty uint8 [capacity,state_width]')
    if (frontier_count.shape != (1,) or ring_index.shape != (1,)
            or frontier_count.dtype != jnp.uint32 or ring_index.dtype != jnp.uint32):
        raise ValueError('frontier_count and ring_index must be uint32 [1]')
    if (type(parents_per_slot) is not int or parents_per_slot <= 0
            or type(slot_count) is not int or slot_count <= 0
            or type(move_count) is not int or not 1 <= move_count <= 256):
        raise ValueError('invalid static frontier-ring geometry')

    parents_per_ring = parents_per_slot * slot_count
    candidate_capacity = parents_per_ring * move_count
    if (parents_per_ring >= 0x7fffffff or candidate_capacity > 0xffffffff):
        raise ValueError('frontier-ring identity geometry exceeds uint32')
    return parents_per_ring, candidate_capacity


def _payload_ring_limit(candidate_capacity):
    return (0xffffffff - (candidate_capacity - 1)) // candidate_capacity


def _ring_controls(indices, live_count, capacity, parents_per_slot, slot_count,
                   parents_per_ring, candidate_capacity, *, ring_relative_payload=False):
    max_ring_count = (capacity + parents_per_ring - 1) // parents_per_ring

    count_bad = live_count > jnp.uint32(capacity)
    ring_bad = indices >= jnp.uint32(max_ring_count)
    reason = (count_bad.astype(jnp.uint32)
              | (ring_bad.astype(jnp.uint32) << jnp.uint32(1)))
    if not ring_relative_payload:
        payload_bad = indices > jnp.uint32(_payload_ring_limit(candidate_capacity))
        reason |= payload_bad.astype(jnp.uint32) << jnp.uint32(2)
    failed = reason != 0
    safe_ring = jnp.where(failed, jnp.uint32(0), indices)
    starts = safe_ring * jnp.uint32(parents_per_ring)

    slot_ids = jnp.arange(slot_count, dtype=jnp.uint32)
    slot_starts = starts[..., None] + slot_ids * jnp.uint32(parents_per_slot)
    remaining = jnp.where(live_count > slot_starts,
                          live_count - slot_starts, jnp.uint32(0))
    amounts = jnp.minimum(remaining, jnp.uint32(parents_per_slot))
    amounts = jnp.where(failed[..., None], jnp.uint32(0), amounts)
    lane0 = (jnp.arange(128, dtype=jnp.uint32) == 0).astype(jnp.uint32)
    parent_counts = amounts[..., None] * lane0
    raw_bases = jnp.stack((slot_starts, jnp.zeros_like(slot_starts)), axis=-1)
    parent_bases = jnp.where(failed[..., None, None], jnp.uint32(0), raw_bases)
    # S3 compares these ordinals only within the ring. Parent bases above
    # continue to identify absolute rank-local rows across all rings.
    payload_ring_base = (jnp.zeros_like(safe_ring) if ring_relative_payload else
                         safe_ring * jnp.uint32(candidate_capacity))[..., None]
    error = jnp.stack((failed.astype(jnp.uint32), reason), axis=-1)[..., None] * lane0
    return starts.astype(jnp.int32), failed, (parent_counts, parent_bases, payload_ring_base, error)


def _read_aligned_window(frontier, start, rows, *, interpret=False):
    # The published frontier has parent rows as its physical minor axis.
    # Read that orientation from HBM and transpose only the selected window.
    width = frontier.shape[1]

    def kernel(start_tile, source, out, sem):
        column = start_tile[0] * 128
        copy = pltpu.make_async_copy(source.at[:, pl.ds(column, rows)], out, sem)
        copy.start()
        copy.wait()

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(1,),
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),),
        out_specs=pl.BlockSpec((width, rows), lambda _i, _start: (0, 0)),
        scratch_shapes=(pltpu.SemaphoreType.DMA,))
    staged = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((width, rows), jnp.uint8),
                            grid_spec=grid, interpret=interpret, name='frontier_window_hbm_read')(
        (start // 128).reshape((1,)), frontier.T)
    return staged.T


def _gather_rings(frontier, live_count, indices, *, parents_per_slot, slot_count,
                  parents_per_ring, candidate_capacity, last_contiguous_first=-1,
                  full_window=False, ring_relative_payload=False):
    starts, failed, controls = _ring_controls(
        indices, live_count, frontier.shape[0], parents_per_slot, slot_count,
        parents_per_ring, candidate_capacity, ring_relative_payload=ring_relative_payload)
    aligned = frontier.shape[0] % parents_per_ring == 0
    if not aligned:
        absolute_rows = starts[..., None] + jnp.arange(parents_per_ring, dtype=jnp.int32)

    def gather():
        if aligned:
            def slice_ring(start):
                return lax.dynamic_slice_in_dim(frontier, start, parents_per_ring, axis=0)

            return jax.vmap(slice_ring)(starts) if starts.ndim else slice_ring(starts)
        # A slice that exceeds storage would clamp backwards. Keep absolute
        # row IDs on the tail and even when storage is shorter than one ring.
        return jnp.take(frontier, jnp.minimum(absolute_rows, frontier.shape[0] - 1), axis=0)

    if last_contiguous_first >= 0:
        window_rows = indices.shape[0] * parents_per_ring

        def contiguous():
            def plain(frontier, start):
                return lax.dynamic_slice_in_dim(frontier, start, window_rows, axis=0)

            def on_tpu(frontier, start):
                return lax.cond(start % 128 == 0,
                                lambda: _read_aligned_window(frontier, start, window_rows),
                                lambda: plain(frontier, start))

            args = (frontier, starts[0])
            if (frontier.shape[1] == 160 and window_rows % 128 == 0
                    and frontier.shape[0] % 128 == 0):
                contiguous_rows = lax.platform_dependent(*args, tpu=on_tpu, default=plain)
            else:
                contiguous_rows = plain(*args)
            return contiguous_rows.reshape((*indices.shape, parents_per_ring, frontier.shape[1]))

        fits = (full_window & (indices[0] <= last_contiguous_first)
                & (live_count <= frontier.shape[0]))
        parent_rows = lax.cond(fits, contiguous, gather)
    else:
        parent_rows = gather()

    if not aligned:
        row_live = (~failed[..., None]) & (absolute_rows < live_count.astype(jnp.int32))
        parent_rows = jnp.where(row_live[..., None], parent_rows, jnp.uint8(0))
    parent_slots = parent_rows.reshape(
        (*indices.shape, slot_count, parents_per_slot, frontier.shape[1]))
    return FrontierRingInputs(parent_slots, *controls)


def gather_frontier_ring(frontier, frontier_count, ring_index, *,
                         parents_per_slot, slot_count, move_count, ring_relative_payload=False):
    """Prepare fixed S1/S2 inputs without transferring frontier data to host.

    ``frontier`` is one rank's persistent padded frontier. The host may choose
    a common static number of ring epochs from the already published per-rank
    counts; this function masks exhausted rank-local slots on device. Parent
    bases remain absolute within the rank. By default payload IDs advance by
    one whole ring. Checked producers can use ring-relative payload ordinals.
    Invalid counts, epochs, or payload ranges produce zero parent counts and a
    nonzero error before any S2 candidate can be admitted.
    """
    parents_per_ring, candidate_capacity = _validate_geometry(
        frontier, frontier_count, ring_index, parents_per_slot, slot_count, move_count)
    return _gather_rings(frontier, frontier_count[0], ring_index[0],
                         parents_per_slot=parents_per_slot, slot_count=slot_count,
                         parents_per_ring=parents_per_ring, candidate_capacity=candidate_capacity,
                         ring_relative_payload=ring_relative_payload)


def gather_frontier_window(frontier, frontier_count, first, count, *, width,
                           parents_per_slot, slot_count, move_count, ring_relative_payload=False):
    """Prepare a static window of rings, repeating its last active input in the tail."""
    parents_per_ring, candidate_capacity = _validate_geometry(
        frontier, frontier_count, first, parents_per_slot, slot_count, move_count)
    offsets = jnp.minimum(jnp.arange(width, dtype=jnp.uint32), count - 1)
    indices = first[0] + offsets
    final_usable_ring = frontier.shape[0] // parents_per_ring - 1
    if not ring_relative_payload:
        final_usable_ring = min(final_usable_ring, _payload_ring_limit(candidate_capacity))
    return _gather_rings(frontier, frontier_count[0], indices,
                         parents_per_slot=parents_per_slot, slot_count=slot_count,
                         parents_per_ring=parents_per_ring, candidate_capacity=candidate_capacity,
                         last_contiguous_first=final_usable_ring - (width - 1),
                         full_window=count == width, ring_relative_payload=ring_relative_payload)


def gather_paged_frontier_rings(frontier, frontier_count, indices, codec, *,
                                parents_per_slot, slot_count, move_count, state_width,
                                ring_relative_payload=False):
    """Read and decode only the logical rings passed to the unchanged S1/S2."""
    from .beam_cube555_frontier_codec import unpack_cube555_frontier
    from .beam_final_paged_arena import gather_paged_frontier

    parents_per_ring = parents_per_slot * slot_count
    starts, failed, controls = _ring_controls(
        indices, frontier_count[0], frontier.locator.size, parents_per_slot,
        slot_count, parents_per_ring, parents_per_ring * move_count,
        ring_relative_payload=ring_relative_payload)
    rows = starts[..., None] + jnp.arange(parents_per_ring, dtype=jnp.int32)
    live = (~failed[..., None]) & (rows < frontier_count[0].astype(jnp.int32))
    logical = jnp.where(live, rows, 0)
    encoded = gather_paged_frontier(frontier, logical)
    decoded = unpack_cube555_frontier(encoded, codec, state_width=state_width)
    decoded = jnp.where(live[..., None], decoded, jnp.uint8(0))
    return FrontierRingInputs(
        decoded.reshape((*indices.shape, slot_count, parents_per_slot, state_width)),
        *controls)
