"""Isolated grouped-parent DMA experiment; not wired into the search."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_beam_search.beam_final_error_summary import pallas_final_error_summary
from tpu_beam_search.beam_final_validation import pallas_validate_final_requests


def pallas_grouped_final_dma(parents, generators, requests, count, target_count, *,
                            parent_count, state_len, group_size=8, return_counts=None,
                            interpret=False):
    """Return the current response ABI, using independent in-flight load slots."""
    if (parents.ndim != 2 or parents.dtype != jnp.uint8 or not 0 < parents.shape[0] < 0x7fffffff
            or parents.shape[1] % 128 or not 0 < state_len <= parents.shape[1] - 4
            or generators.ndim != 2 or generators.shape[1] != parents.shape[1]
            or generators.dtype != jnp.int32 or parent_count.shape != (1,)
            or parent_count.dtype != jnp.uint32
            or type(group_size) is not int or group_size not in (1, 2, 4, 8, 16, 32, 64, 128)):
        raise ValueError('invalid grouped final DMA geometry')
    frontier_size = jnp.concatenate((parent_count, jnp.zeros((1,), jnp.uint32)))
    reasons = pallas_validate_final_requests(requests, count, frontier_size, target_count,
        move_count=generators.shape[0], interpret=interpret, return_counts=return_counts,
        parent_capacity=parents.shape[0])
    errors = pallas_final_error_summary(reasons, interpret=interpret)
    width, n = parents.shape[1], requests.shape[1]

    def kernel(p, g, r, c, e, out, staging, loads, stores):
        staging[...] = jnp.zeros((group_size, 1, width), jnp.uint8)
        lanes = jnp.arange(128, dtype=jnp.int32)

        def word(row, index):
            return jnp.sum(jnp.where(lanes == index % 128, r[row], jnp.uint32(0))
                           .astype(jnp.int32)).astype(jnp.uint32)

        for slot in range(group_size):
            index = pl.program_id(0) * group_size + slot
            @pl.when((index.astype(jnp.uint32) < c[0]) & (e[0, 0] == 0))
            def start_load():
                parent = word(0, index).astype(jnp.int32)
                copy = pltpu.make_async_copy(p.at[pl.ds(parent, 1), :, :],
                    staging.at[pl.ds(slot, 1), :, :], loads.at[slot])
                copy.start()

        for slot in range(group_size):
            index = pl.program_id(0) * group_size + slot
            @pl.when((index.astype(jnp.uint32) < c[0]) & (e[0, 0] == 0))
            def finish_load_and_prepare():
                parent = word(0, index).astype(jnp.int32)
                copy = pltpu.make_async_copy(p.at[pl.ds(parent, 1), :, :],
                    staging.at[pl.ds(slot, 1), :, :], loads.at[slot])
                copy.wait()
                target, packed = word(2, index), word(3, index)
                move = ((packed >> jnp.uint32(16)) & jnp.uint32(255)).astype(jnp.int32)
                selected = jnp.sum(jnp.where(jnp.arange(generators.shape[0])[:, None] == move,
                    g[...], 0), axis=0).astype(jnp.int32)
                selected = jnp.clip(selected, 0, width - 1)
                child = jnp.sum(jnp.where(jnp.arange(width, dtype=jnp.int32)[:, None]
                    == selected[None, :], staging[slot, 0].astype(jnp.int32)[:, None],
                    jnp.int32(0)), axis=0).astype(jnp.uint8)
                positions = jnp.arange(width)
                child = jnp.where(positions < state_len, child, jnp.uint8(0))
                for byte in range(4):
                    child = jnp.where(positions == state_len + byte,
                        ((target >> jnp.uint32(byte * 8)) & jnp.uint32(255)).astype(jnp.uint8), child)
                staging[slot, 0, :] = child

        for slot in range(group_size):
            index = pl.program_id(0) * group_size + slot
            copy = pltpu.make_async_copy(staging.at[pl.ds(slot, 1), :, :],
                out.at[pl.ds(index, 1), :, :], stores.at[slot])
            copy.start()
        for slot in range(group_size):
            index = pl.program_id(0) * group_size + slot
            copy = pltpu.make_async_copy(staging.at[pl.ds(slot, 1), :, :],
                out.at[pl.ds(index, 1), :, :], stores.at[slot])
            copy.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    wire = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((n, 1, width), jnp.uint8),
        in_specs=(hbm, pl.BlockSpec(generators.shape),
                  pl.BlockSpec((4, 128), lambda i: (0, (i * group_size) // 128)),
                  pl.BlockSpec((1,)), pl.BlockSpec((2, 128))),
        out_specs=hbm, grid=(n // group_size,),
        scratch_shapes=(pltpu.VMEM((group_size, 1, width), jnp.uint8),
                        pltpu.SemaphoreType.DMA((group_size,)),
                        pltpu.SemaphoreType.DMA((group_size,))),
        interpret=interpret, name='beam_final_grouped_parent_dma')(
            parents[:, None, :], generators, requests, count, errors)
    return wire[:, 0, :], errors
