"""Read 96-byte Cube555 rows through aligned slices of the existing arena."""

import jax
import jax.numpy as jnp
from jax import lax


def aligned_reader_bytes(plan, *, lanes, sublanes):
    """Source arrays considered for the aligned reader on one rank.

    Each 24-word row starts at a multiple of gcd(128, 24) = 8. Two
    adjacent lines cover it. A tile of eight parents supplies a complete
    vector register of source words. Budget both reads, their merge and
    the broadcast offsets even when all four arrays coexist.
    """
    if ((sublanes, lanes) != (8, 128) or plan.parents_per_slot % sublanes
            or plan.frontier_arena_count != 1 or plan.rings_per_consume <= 1
            or plan.frontier_storage_bytes_per_row != 24 * 4):
        return None
    rows = plan.parents_per_slot * plan.rings_per_consume
    intermediate = rows * lanes * 4 * 4
    candidate = dict(plan.device_memory_phases).get('candidate_windows')
    budget = plan.device_memory_budget_bytes
    if candidate is None or budget is None or candidate + intermediate > budget:
        return None
    return intermediate


def plan_word_reader(mesh, plan):
    """Prefer two aligned vector reads to 24 indexed scalar reads.

    The rank count, graph identity and device name do not select an
    implementation. Unknown vector widths keep the ordinary word reader.
    """
    if any(device.platform != 'tpu' for device in mesh.devices.flat):
        return None
    from jax.experimental.pallas import tpu as pltpu
    try:
        hardware = pltpu.get_tpu_info()
        return aligned_reader_bytes(plan, lanes=hardware.num_lanes, sublanes=hardware.num_sublanes)
    except (AttributeError, ValueError, TypeError, RuntimeError):
        return None


def gather_paged_word_rows(arena, slots):
    """Return a 128-lane source and a modulo-128 word offset per physical slot."""
    if (arena.ndim != 3 or not arena.shape[0] or arena.shape[1:] != (24, 128)
            or arena.dtype != jnp.uint32 or slots.ndim != 1 or slots.dtype != jnp.int32):
        raise ValueError('expected uint32 [pages,24,128] and int32 [rows] physical slots')
    live = (slots >= 0) & (slots < arena.shape[0] * 128)
    safe = jnp.where(live, slots, 0)
    page = safe >> 7
    start = (safe & 127) * 24
    row, base = start >> 7, start & 127

    def read(index):
        return lax.gather(
            arena, jnp.stack((page, index), axis=1),
            lax.GatherDimensionNumbers(offset_dims=(1,), collapsed_slice_dims=(0, 1),
                                       start_index_map=(0, 1)),
            slice_sizes=(1, 1, 128), mode='promise_in_bounds')

    # Only starts at 112 and 120 cross a line. They need its last 16 or
    # 8 words and at most the first 16 of the next line in this same page.
    first = read(row)
    second = read(row + (base >= 112).astype(jnp.int32))
    merged = jnp.where(jnp.arange(128) < 16, second, first)
    return jnp.where(live[:, None], merged, jnp.uint32(0)), base


def gather_paged_words(arena, slots, *, interpret=False):
    """Gather physical int32 slots into uint32 [n,24], zeroing invalid slots."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    sources, base = gather_paged_word_rows(arena, slots)
    rows = slots.size

    def dense(data, starts):
        index = (starts[:, None] + jnp.arange(24, dtype=jnp.int32)) & 127
        return jnp.take_along_axis(data, index, axis=1, mode='promise_in_bounds')

    def tile(data, starts):
        def kernel(words, indices, out):
            out[...] = jnp.take_along_axis(words[...], indices[...], axis=1,
                                            mode='promise_in_bounds')

        def spec():
            return pl.BlockSpec((8, 128), lambda i: (i, 0))

        index = (starts[:, None] + jnp.arange(128, dtype=jnp.int32)) & 127
        call = pl.pallas_call(
            kernel, grid=(rows // 8,), interpret=interpret,
            in_specs=(spec(), spec()), out_specs=spec(),
            out_shape=jax.ShapeDtypeStruct((rows, 128), jnp.uint32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=('parallel',)),
            name='beam_paged_word_lookup')
        return call(data, index)[:, :24]

    if rows % 8 or not rows:
        return dense(sources, base)
    if interpret:
        return tile(sources, base)
    return lax.platform_dependent(sources, base, tpu=tile, default=dense)
