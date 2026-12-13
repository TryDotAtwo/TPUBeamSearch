"""Experimental bounded A/B appends with explicit DMA-before-control ordering.

This standalone path is not yet connected to the search dispatcher. It requires
exclusive ownership of the output A/B/control tuple until all outputs complete;
in particular, an S4 reader or another writer may not overlap this call. JAX
input/output aliasing does not itself prove allocation reuse by the caller.
"""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .beam_collector import pallas_collector_preflight


def _resident_append_body(ai, bi, source, ci, admission, source_offsets, failure, ao, bo, co,
                          tile, first, second, plan_v, offsets_v, control_v, fatal_v, sem,
                          *, shards, source_capacity):
    def copy(src, dst):
        op = pltpu.make_async_copy(src, dst, sem)
        op.start()
        op.wait()

    copy(admission, plan_v)
    copy(source_offsets, offsets_v)
    copy(ci, control_v)
    copy(failure, fatal_v)
    lanes = jnp.arange(128, dtype=jnp.int32)
    rows = jnp.arange(8, dtype=jnp.int32)[:, None]
    for shard in range(shards):
        sibling = plan_v[shard, 0, 0]
        dest = plan_v[shard, 1, 0].astype(jnp.int32)
        amount = plan_v[shard, 2, 0].astype(jnp.int32)
        enabled = plan_v[shard, 3, 0] != 0
        offset = offsets_v[0, shard].astype(jnp.int32)
        tile_start = (dest // 128) * 128
        tile_count = jnp.where(enabled, (dest % 128 + amount + 127) // 128, 0)

        def write_tile(index, unused):
            position = tile_start + index * 128
            section = pl.ds(position, 128)

            @pl.when(sibling == 0)
            def load_a():
                copy(ai.at[pl.ds(shard, 1), :, section], tile)

            @pl.when(sibling != 0)
            def load_b():
                copy(bi.at[pl.ds(shard, 1), :, section], tile)

            source_start = offset + position - dest
            first_index = jnp.clip(source_start, 0, source_capacity - 1)
            first_start = (first_index // 128) * 128
            second_start = jnp.minimum(first_start + 128, source_capacity - 128)
            copy(source.at[:, pl.ds(first_start, 128)], first)
            copy(source.at[:, pl.ds(second_start, 128)], second)
            source_index = jnp.clip(source_start + lanes, 0, source_capacity - 1)
            gather = jnp.broadcast_to((source_index % 128)[None, :], (8, 128))
            left = jnp.take_along_axis(first[...], gather, axis=1)
            right = jnp.take_along_axis(second[...], gather, axis=1)
            values = jnp.where((source_index // 128 == first_start // 128)[None, :], left, right)
            relative = position + lanes - dest
            valid = (relative >= 0) & (relative < amount)
            tile[0, :, :] = jnp.where(valid[None, :], values, tile[0, :, :])

            @pl.when(sibling == 0)
            def store_a():
                copy(tile, ao.at[pl.ds(shard, 1), :, section])

            @pl.when(sibling != 0)
            def store_b():
                copy(tile, bo.at[pl.ds(shard, 1), :, section])
            return unused

        lax.fori_loop(0, tile_count, write_tile, None)
        is_lane_zero = lanes[None, :] == 0
        c = control_v[shard, :, :]
        updated = c + ((rows == (2 + sibling.astype(jnp.int32))) & is_lane_zero).astype(jnp.uint32) * (
            amount.astype(jnp.uint32) * enabled.astype(jnp.uint32))
        updated = jnp.where((rows == 6) & is_lane_zero & enabled, sibling, updated)
        control_v[shard, :, :] = jnp.where((rows == 7) & is_lane_zero, fatal_v[0, 0], updated)
    # Every record DMA above has completed before the control DMA starts.
    copy(control_v, co)


def pallas_collector_scatter_resident(a, b, grouped, controls, counts, offsets, *, interpret=False):
    """Append complete shard partitions and publish controls after the stores.

    Grouped counts and exclusive offsets must describe valid source segments,
    as for the existing functional collector. A preflight rejection modifies
    no records and publishes a fatal status for every shard. Until validated on
    physical TPU under pressure this remains a standalone experimental call.
    """
    if (a.ndim != 3 or a.shape[1] != 8 or b.shape != a.shape
            or a.shape[2] < 128 or a.shape[2] % 128 or a.shape[2] > 0x7fffffff
            or controls.shape != (a.shape[0], 8, 128)
            or grouped.ndim != 2 or grouped.shape[0] != 8
            or grouped.shape[1] < 128 or grouped.shape[1] > 16384
            or grouped.shape[1] & (grouped.shape[1] - 1)
            or offsets.shape != counts.shape):
        raise ValueError('invalid resident collector geometry')
    if any(x.dtype != jnp.uint32 for x in (a, b, grouped, controls, counts, offsets)):
        raise ValueError('resident collector requires uint32')
    shards, _, capacity = a.shape
    plan, fatal = pallas_collector_preflight(controls, counts, capacity=capacity, interpret=interpret)
    source_capacity = grouped.shape[1]

    def kernel(ai, bi, source, ci, admission, source_offsets, failure, ao, bo, co,
               tile, first, second, plan_v, offsets_v, control_v, fatal_v, sem):
        _resident_append_body(ai, bi, source, ci, admission, source_offsets, failure, ao, bo, co,
            tile, first, second, plan_v, offsets_v, control_v, fatal_v, sem,
            shards=shards, source_capacity=source_capacity)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    outputs = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (a, b, controls))
    aa, bb, cc = pl.pallas_call(kernel, out_shape=outputs, in_specs=(hbm,) * 7,
        out_specs=(hbm,) * 3, input_output_aliases={0: 0, 1: 1, 3: 2},
        scratch_shapes=(pltpu.VMEM((1, 8, 128), jnp.uint32),
            pltpu.VMEM((8, 128), jnp.uint32), pltpu.VMEM((8, 128), jnp.uint32),
            pltpu.VMEM(plan.shape, jnp.uint32), pltpu.VMEM(offsets.shape, jnp.uint32),
            pltpu.VMEM(controls.shape, jnp.uint32), pltpu.VMEM((1, 128), jnp.uint32),
            pltpu.SemaphoreType.DMA), interpret=interpret,
        name='beam_collector_resident_append')(a, b, grouped, controls, plan, offsets, fatal)
    return aa, bb, cc, fatal
