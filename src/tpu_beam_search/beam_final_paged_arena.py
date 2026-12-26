"""Rank-local Cube555 arena and bounded final writes after exact selection."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .beam_cube555_frontier_codec import (
    CUBE555_PACKED_BYTES,
    apply_cube555_packed_moves,
    permute_cube555_frontier,
)


PACKED_BYTES = CUBE555_PACKED_BYTES
PACKED_WORDS = PACKED_BYTES // 4
_WORD_TILE = 128
_INITIAL_TILE_ROWS = 128 * PACKED_WORDS // _WORD_TILE


class PagedFrontier(NamedTuple):
    arena: jax.Array
    locator: jax.Array
    page_ids: jax.Array


class PagedLocalSchedule(NamedTuple):
    page_ids: jax.Array
    retiring: jax.Array
    starts: jax.Array
    counts: jax.Array
    lane_moves: jax.Array
    locator: jax.Array
    old_pages: jax.Array
    count: jax.Array
    error: jax.Array


def _shape(frontier):
    arena, locator, page_ids = frontier
    if (arena.ndim != 3 or arena.shape[2] != _WORD_TILE or arena.dtype != jnp.uint32
            or not arena.shape[0] or arena.shape[1] % 8):
        raise ValueError('packed arena must have aligned uint32 [pages, rows, 128] storage')
    pages = arena.shape[0]
    page_size = arena.shape[1] * _WORD_TILE // PACKED_WORDS
    if (page_size < 1 or page_size * PACKED_WORDS != arena.shape[1] * _WORD_TILE
            or locator.shape != (pages * page_size,) or locator.dtype != jnp.int32
            or page_ids.shape != (pages,) or page_ids.dtype != jnp.int32):
        raise ValueError('packed arena metadata has incompatible dimensions')
    return pages, page_size


def _bytes_to_words(rows):
    return lax.bitcast_convert_type(rows.reshape(rows.shape[:-1] + (PACKED_WORDS, 4)),
                                    jnp.uint32)


def _words_to_bytes(rows):
    return lax.bitcast_convert_type(rows, jnp.uint8).reshape(rows.shape[:-1] + (PACKED_BYTES,))


def _validate_paged_geometry(capacity, page_size):
    if (type(capacity) is not int or type(page_size) is not int or page_size < 128
            or page_size % 128 or capacity < page_size or capacity % page_size
            or capacity >= (1 << 31)):
        raise ValueError('frontier capacity must be a positive multiple of the 128-aligned page size')


def create_paged_frontier(capacity, *, page_size=128, packed=None):
    """Create one arena with a dense prefix of packed rows in logical order."""
    _validate_paged_geometry(capacity, page_size)
    if packed is not None:
        packed = jnp.asarray(packed)
        if (packed.ndim != 2 or packed.shape[1] != PACKED_BYTES
                or packed.dtype != jnp.uint8 or packed.shape[0] > capacity):
            raise ValueError('initial packed frontier must be uint8 [count, 96] within capacity')
    count = 0 if packed is None else packed.shape[0]
    rows = (jnp.zeros((capacity, PACKED_WORDS), jnp.uint32) if count == 0 else
            jnp.pad(_bytes_to_words(packed), ((0, capacity - count), (0, 0))))
    pages = capacity // page_size
    slots = jnp.arange(capacity, dtype=jnp.int32)
    return PagedFrontier(rows.reshape((pages, page_size * PACKED_WORDS // _WORD_TILE, _WORD_TILE)),
                         jnp.where(slots < count, slots, -1),
                         jnp.arange(pages, dtype=jnp.int32))


def _create_tpu_initial_frontier(capacity, *, page_size, packed, active, interpret=False):
    """Write the zeroed arena and its optional root directly in output tiles."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _validate_paged_geometry(capacity, page_size)
    pages = capacity // page_size
    page_rows = page_size * PACKED_WORDS // _WORD_TILE
    tile_shape = (1, _INITIAL_TILE_ROWS, _WORD_TILE)
    root_words = jnp.where(active, _bytes_to_words(packed), jnp.uint32(0))
    root_tile = jnp.pad(root_words, ((0, _INITIAL_TILE_ROWS - 1),
                                    (0, _WORD_TILE - PACKED_WORDS)))[None, ...]

    def initialize_tile(root_ref, arena_ref):
        first = (pl.program_id(0) == 0) & (pl.program_id(1) == 0)
        arena_ref[...] = lax.cond(first, lambda: root_ref[...],
                                  lambda: jnp.zeros(tile_shape, jnp.uint32))

    arena = pl.pallas_call(
        initialize_tile,
        out_shape=jax.ShapeDtypeStruct((pages, page_rows, _WORD_TILE), jnp.uint32),
        in_specs=(pl.BlockSpec(tile_shape),),
        out_specs=pl.BlockSpec(tile_shape, lambda page, tile: (page, tile, 0)),
        grid=(pages, page_rows // _INITIAL_TILE_ROWS),
        compiler_params=pltpu.CompilerParams(dimension_semantics=('parallel', 'parallel')),
        interpret=interpret, name='beam_initial_paged_arena',
    )(root_tile)
    slots = jnp.arange(capacity, dtype=jnp.int32)
    return PagedFrontier(arena, jnp.where(active & (slots == 0), jnp.int32(0), jnp.int32(-1)),
                         jnp.arange(pages, dtype=jnp.int32))


def _gather_words(frontier, logical_indices):
    _, page_size = _shape(frontier)
    logical_indices = jnp.asarray(logical_indices)
    capacity = frontier.locator.shape[0]
    in_bounds = (logical_indices >= 0) & (logical_indices < capacity)
    slots = jnp.take(frontier.locator, logical_indices, mode='clip')
    live = in_bounds & (slots >= 0) & (slots < capacity)
    slots = jnp.where(live, slots, 0)
    words = (slots[..., None] % page_size * PACKED_WORDS
             + jnp.arange(PACKED_WORDS, dtype=jnp.int32))
    # Gather only the requested packed words. Reshaping the entire arena to
    # row-major layout before this gather can copy the frontier on TPU.
    rows = frontier.arena[slots[..., None] // page_size,
                          words // _WORD_TILE, words % _WORD_TILE]
    return jnp.where(live[..., None], rows, jnp.uint32(0))


def gather_paged_frontier(frontier, logical_indices):
    """Return packed rows in the original logical entry order, with zero padding."""
    return _words_to_bytes(_gather_words(frontier, logical_indices))


def _permute_packed_words(rows, moves, generators):
    """Apply an orbit-preserving byte permutation to 5-bit packed labels."""
    sources = jnp.take(generators, moves, axis=0, mode='clip')
    return _bytes_to_words(permute_cube555_frontier(_words_to_bytes(rows), sources))


def _line_children(arena, slots, moves, plan, *, interpret=False):
    """Both local and surplus children use the physical 128-word source lines."""
    from .beam_cube555_frontier_codec import _apply_register_moves
    from .beam_paged_word_gather import gather_paged_word_rows

    lines, offsets = gather_paged_word_rows(arena, slots)
    # The register program has no ICI, DMA or cross-core semaphores.
    # Mosaic's distributed interpreter adds a mesh barrier at each call,
    # but surplus ranks can execute different numbers of local blocks.
    # Use the regular Pallas interpreter inside this rank-local loop.
    return _apply_register_moves(lines, moves, plan, offsets=offsets, interpret=bool(interpret))


def materialize_paged_rows(frontier, parents, moves, generators, *, packed_move_plan=None,
                            count=None, register_block=0, interpret=False):
    """Make a balance chunk from the still-readable old arena.

    The counted path reads only blocks intersecting the live prefix. A
    nonzero register_block uses the same source-line kernel as local
    retirement after resolving logical parents through the old locator.
    The default handles arbitrary page sizes in 128-row tiles.
    """
    if packed_move_plan is not None and count is not None:
        parents, moves = jnp.asarray(parents), jnp.asarray(moves)
        if (parents.ndim != 1 or moves.shape != parents.shape
                or not jnp.issubdtype(parents.dtype, jnp.integer)
                or not jnp.issubdtype(moves.dtype, jnp.integer)):
            raise ValueError('packed balance requests need same-width integer parent and move vectors')
        width = parents.shape[0]
        if not width:
            return jnp.zeros((0, PACKED_BYTES), jnp.uint8)
        live_count = jnp.clip(_scalar(count), 0, width)
        if register_block and (register_block < 128 or register_block % 128
                               or _shape(frontier)[1] != 128
                               or packed_move_plan.operations.shape[1] > 128):
            raise ValueError('invalid register balance block or move table')
        tile_rows = register_block or 128
        output_rows = (width + tile_rows - 1) // tile_rows * tile_rows
        lanes = jnp.arange(tile_rows, dtype=jnp.int32)

        def materialize_tile(tile, output):
            indices = tile * tile_rows + lanes
            live = indices < live_count
            # Absolute masked gathers avoid shifting the last partial tile
            # back into an earlier request interval.
            tile_parents = jnp.where(live, jnp.take(parents, indices, mode='clip'), 0)
            tile_moves = jnp.where(live, jnp.take(moves, indices, mode='clip'), 0)
            if register_block:
                valid = live & (tile_parents >= 0) & (tile_parents < frontier.locator.shape[0])
                slots = jnp.take(frontier.locator, tile_parents, mode='clip')
                children = _line_children(
                    frontier.arena, jnp.where(valid, slots, -1), tile_moves,
                    packed_move_plan, interpret=interpret)
            else:
                rows = _gather_words(frontier, tile_parents)
                children = apply_cube555_packed_moves(rows, tile_moves, packed_move_plan)
            children = jnp.where(live[:, None], children, jnp.uint32(0))
            return lax.dynamic_update_slice(output, children, (tile * tile_rows, 0))

        children = lax.fori_loop(0, (live_count + tile_rows - 1) // tile_rows,
            materialize_tile, jnp.zeros((output_rows, PACKED_WORDS), jnp.uint32))
        return _words_to_bytes(children[:width])

    rows = _gather_words(frontier, parents)
    if packed_move_plan is None:
        children = _permute_packed_words(rows, moves, generators)
    else:
        children = apply_cube555_packed_moves(rows, moves, packed_move_plan)
    if count is not None:
        children = jnp.where(jnp.arange(children.shape[0])[:, None] < _scalar(count),
                             children, jnp.uint32(0))
    return _words_to_bytes(children)


def _scalar(value):
    return jnp.asarray(value).reshape(()).astype(jnp.int32)


def prepare_paged_local_schedule(frontier, old_count, parents, moves, targets, count,
                                 next_count, *, move_count=30, absolute_slots=False):
    """Freeze and validate local-child descriptors without mutating the arena.

    ``next_count`` includes later incoming balance rows. ``count`` covers
    only children born on this rank and staying here. All targets are
    original logical destinations, regardless of physical page order.
    """
    pages, page_size = _shape(frontier)
    capacity = pages * page_size
    if (parents.ndim != 1 or parents.shape != moves.shape or parents.shape != targets.shape
            or not parents.size or type(move_count) is not int or move_count < 1):
        raise ValueError('local page requests need same-width nonempty parent, move and target vectors')
    if any(not jnp.issubdtype(value.dtype, jnp.integer) for value in (parents, moves, targets)):
        raise ValueError('local page request indices must be integers')
    old_count, count, next_count = map(_scalar, (old_count, count, next_count))
    bad_counts = ((old_count < 0) | (old_count > capacity) | (count < 0)
                  | (count > parents.size) | (next_count < count) | (next_count > capacity))
    clipped_old = jnp.clip(old_count, 0, capacity)
    old_pages = clipped_old // page_size + (clipped_old % page_size != 0)
    ids = jnp.arange(pages, dtype=jnp.int32)
    ordinals = jnp.empty((pages,), jnp.int32).at[frontier.page_ids].set(ids)
    in_range = ((parents >= 0) & (parents < old_count) & (moves >= 0)
                & (moves < move_count) & (targets >= 0) & (targets < next_count))
    old_slots = jnp.take(frontier.locator, parents, mode='clip')
    parent_pages = old_slots // page_size
    page_ordinals = jnp.take(ordinals, parent_pages, mode='clip')
    live = jnp.arange(parents.size, dtype=jnp.int32) < count
    valid = (in_range & (old_slots >= 0) & (old_slots < capacity) & (page_ordinals < old_pages))
    keep = live & valid & ~bad_counts
    target_index = jnp.where(keep, targets.astype(jnp.int32), capacity)
    error = bad_counts | jnp.any(live & ~valid)

    used_pages = jnp.where(keep, parent_pages, pages)
    child_counts = jnp.zeros((pages,), jnp.int32).at[used_pages].add(1, mode='drop')
    # Sorting only the page IDs gives the capacity schedule. Initially free
    # pages plus the retiring pages in that order form the single append
    # queue, with no per-page allocation decisions in the materializer.
    live_counts = child_counts[frontier.page_ids]
    classes = jnp.where(ids >= old_pages, 3,
                        jnp.where(live_counts == 0, 0, 1 + (live_counts > page_size)))
    _, retiring = lax.sort_key_val(classes, frontier.page_ids)
    initially_free = pages - old_pages
    allocation = jnp.where(ids < initially_free,
                           jnp.take(frontier.page_ids, old_pages + ids, mode='clip'),
                           jnp.take(retiring, ids - initially_free, mode='clip'))
    counts = child_counts[retiring]
    starts = jnp.cumsum(counts, dtype=jnp.int32) - counts
    retire_ord = jnp.empty((pages,), jnp.int32).at[retiring].set(ids)
    keys = jnp.where(keep, jnp.take(retire_ord, parent_pages, mode='clip'), pages)
    if absolute_slots:
        if capacity * move_count > 1 << 31 or parents.size != capacity:
            raise ValueError('absolute page descriptors require one signed slot/move per target')
        # An old page i lives at allocation[initially_free+i]. Reject
        # schedules that might read a page written by an earlier block.
        latest = jnp.minimum(initially_free + ids + 1, pages) * page_size
        error |= jnp.any((ids < old_pages) & (starts + counts > latest))
        lane_moves = jnp.where(keep, old_slots + moves.astype(jnp.int32) * capacity, 0)
    else:
        lane_moves = old_slots % page_size + moves.astype(jnp.int32) * page_size
    # A page ordinal and logical destination fit in one unsigned sort key
    # on the 8-chip K1M profile. Reserve the last ordinal for padding, and
    # retain both keys at widths where a 32-bit key could wrap.
    target_bits = (capacity - 1).bit_length()
    if pages << target_bits < (1 << 32):
        packed = ((keys.astype(jnp.uint32) << target_bits)
                  | jnp.where(keep, target_index, 0).astype(jnp.uint32))
        ordered, descriptors = lax.sort_key_val(packed, lane_moves, is_stable=False)
        target_order = jnp.where(ordered < jnp.uint32(pages << target_bits),
                                 (ordered & jnp.uint32((1 << target_bits) - 1)).astype(jnp.int32),
                                 capacity)
    else:
        _, target_order, descriptors = lax.sort((keys, target_index, lane_moves), num_keys=2,
                                                is_stable=False)
    emitted = jnp.arange(parents.size, dtype=jnp.int32)
    output_page = jnp.take(allocation, emitted // page_size, mode='clip')
    output_slot = output_page * page_size + emitted % page_size
    locator = jnp.full((capacity,), -1, jnp.int32).at[target_order].set(output_slot, mode='drop')
    # Each live request must occupy a distinct destination. A collision
    # leaves fewer marked slots regardless of which scatter writer wins.
    error |= jnp.sum(locator >= 0, dtype=jnp.int32) != count
    return PagedLocalSchedule(allocation, retiring, starts, counts, descriptors, locator,
                              old_pages, count, error)


def _write_page(arena, page_ids, ordinal, words):
    row = words.reshape((1, arena.shape[1], _WORD_TILE))
    return lax.dynamic_update_slice_in_dim(arena, row, page_ids[ordinal], axis=0)


def _materialize_slot_blocks(frontier, schedule, packed_move_plan, *, block_rows=4096,
                             line_moves=False, interpret=False):
    """Read the parents of a bounded output block before retiring its pages.

    The validated inclusive child count through old page i is at most
    (initially_free + i + 1) * page_size. The output page of every child
    is therefore at or before the parent's page in allocation order, even
    when that parent's children span multiple blocks.
    """
    from .beam_cube555_frontier_codec import _apply_register_moves, _apply_packed_moves_xla
    from .beam_paged_word_gather import gather_paged_words

    pages, page_size = _shape(frontier)
    capacity = pages * page_size
    if (page_size != 128 or block_rows < page_size or block_rows % page_size
            or block_rows > capacity or schedule.lane_moves.size != capacity
            or packed_move_plan.operations.shape[1] > 128):
        raise ValueError('invalid Cube555 slot block or move table')
    live = jnp.where(schedule.error, 0, schedule.count)
    lanes = jnp.arange(block_rows, dtype=jnp.int32)
    per_block = block_rows // page_size

    def materialize(block, arena):
        start = block * block_rows
        if capacity % block_rows:
            # A dynamic_slice would shift the final block back and replay
            # earlier parents. Never read a retired page through padded lanes.
            position = start + lanes
            descriptors = jnp.take(schedule.lane_moves, position, mode='clip')
            descriptors = jnp.where(position < live, descriptors, descriptors[0])
        else:
            descriptors = lax.dynamic_slice_in_dim(schedule.lane_moves, start, block_rows)
        slots, moves = descriptors % capacity, descriptors // capacity
        if line_moves:
            # A 24-word record can cross one 128-word boundary. The line
            # loader already puts its wrapped prefix at lanes 0..15.
            children = _line_children(arena, slots, moves, packed_move_plan, interpret=interpret)
        else:
            parents = gather_paged_words(arena, slots)
            children = lax.platform_dependent(
                parents, moves, packed_move_plan,
                tpu=_apply_register_moves, default=_apply_packed_moves_xla)
        children = jnp.where((start + lanes < live)[:, None], children, jnp.uint32(0))

        def write(index, arena):
            rows = lax.dynamic_slice_in_dim(children, index * page_size, page_size)
            return _write_page(arena, schedule.page_ids, block * per_block + index, rows)

        count = jnp.minimum(per_block, (live - start + page_size - 1) // page_size)
        return lax.fori_loop(0, count, write, arena)

    arena = lax.fori_loop(0, (live + block_rows - 1) // block_rows, materialize, frontier.arena)
    return PagedFrontier(arena, jnp.where(schedule.error, frontier.locator, schedule.locator),
                         jnp.where(schedule.error, frontier.page_ids, schedule.page_ids))


def materialize_paged_locals(frontier, schedule, generators, *, packed_move_plan=None):
    """Consume a validated schedule using one old page and one output page.

    The input arena belongs to the caller. Donate it at the outer execution
    boundary when the old generation can be recovered from the committed
    checkpoint. Invalid schedules leave the input frontier intact.
    """
    pages, page_size = _shape(frontier)
    lanes = jnp.arange(page_size, dtype=jnp.int32)
    empty = jnp.zeros((page_size, PACKED_WORDS), jnp.uint32)
    active = jnp.arange(pages, dtype=jnp.int32) < schedule.old_pages
    first = jnp.sum(active & (schedule.counts == 0), dtype=jnp.int32)
    need = jnp.where(schedule.error, 0, schedule.count)
    zero = jnp.int32(0)

    def output_page(carry):
        arena, staged, next_source, remaining, ordinal = carry
        base = ordinal * page_size
        live_rows = jnp.minimum(need - base, page_size)
        descriptors = jnp.take(schedule.lane_moves, base + lanes, mode='clip')

        def fragment(inner):
            staged, next_source, remaining, filled, parent_rows = inner

            def stage_page():
                old = lax.dynamic_slice_in_dim(arena, schedule.retiring[next_source], 1,
                                               axis=0).reshape((page_size, PACKED_WORDS))
                return old, next_source + 1, schedule.counts[next_source]

            staged, next_source, remaining = lax.cond(
                remaining == 0, stage_page, lambda: (staged, next_source, remaining))
            taken = jnp.minimum(remaining, live_rows - filled)
            selected = staged[descriptors % page_size]
            write = (lanes >= filled) & (lanes < filled + taken)
            parent_rows = jnp.where(write[:, None], selected, parent_rows)
            return staged, next_source, remaining - taken, filled + taken, parent_rows

        # A source page can serve multiple output pages. Carry its snapshot
        # across writes, and read the arena without changing it while filling
        # the current page. Delaying the write preserves the retirement order.
        staged, next_source, remaining, _, parent_rows = lax.while_loop(
            lambda inner: inner[3] < live_rows, fragment,
            (staged, next_source, remaining, zero, empty))
        # Moves act on individual rows and leave the zero padding unchanged.
        move_ids = descriptors // page_size
        if packed_move_plan is None:
            children = _permute_packed_words(parent_rows, move_ids, generators)
        else:
            children = apply_cube555_packed_moves(parent_rows, move_ids, packed_move_plan)
        arena = _write_page(arena, schedule.page_ids, ordinal, children)
        return arena, staged, next_source, remaining, ordinal + 1

    # Keep the only mutable arena outside conditionals. A whole-arena branch
    # can force XLA to allocate a second full buffer.
    arena, *_ = lax.while_loop(lambda carry: carry[4] * page_size < need, output_page,
                              (frontier.arena, empty, first, zero, zero))
    return PagedFrontier(arena, jnp.where(schedule.error, frontier.locator, schedule.locator),
                         jnp.where(schedule.error, frontier.page_ids, schedule.page_ids))


def append_paged_balance(frontier, packed_rows, targets, count, offset, *, target_count=None,
                         defer_write=None):
    """Append an incoming checked 96-byte chunk into the receiver's free pages.

    With defer_write true, the caller has checked occupied targets in the
    new history. Check this chunk's bounds and duplicates now, leaving
    the old arena and locator intact until the deferred append.
    An immediate receiver must have retired all old pages. An open output
    page is read and updated as one tile, keeping previously emitted lanes.
    Returned ``error`` is rank-local and must participate in global commit.
    """
    pages, page_size = _shape(frontier)
    capacity = pages * page_size
    if (packed_rows.ndim != 2 or packed_rows.shape[1] != PACKED_BYTES
            or packed_rows.dtype != jnp.uint8 or not packed_rows.shape[0]
            or targets.shape != (packed_rows.shape[0],)
            or not jnp.issubdtype(targets.dtype, jnp.integer)):
        raise ValueError('balance append needs packed uint8 rows and one integer target per row')
    width = packed_rows.shape[0]
    count, offset = map(_scalar, (count, offset))
    limit = jnp.int32(capacity) if target_count is None else _scalar(target_count)
    indices = jnp.arange(width, dtype=jnp.int32)
    live = indices < count
    existing = jnp.take(frontier.locator, targets, mode='clip')
    available = existing < 0
    if defer_write is not None:
        available |= defer_write
    valid = (targets >= 0) & (targets < limit) & available
    target_index = jnp.where(live & valid, targets.astype(jnp.int32), capacity)

    # All lanes beyond count are the same out-of-range sentinel. Sorting
    # those lanes costs a full response width even on an empty receiver.
    # Keep a bounded shape ladder and return only a scalar from its branches;
    # the single mutable arena remains outside all conditionals.
    spans = [min(width, 128)]
    while spans[-1] < width:
        spans.append(min(width, spans[-1] * 4))

    def duplicate_span(span):
        def check(indices):
            unique = lax.sort(indices[:span])
            return jnp.any((unique[1:] < capacity) & (unique[1:] == unique[:-1]))
        return check

    branch = jnp.sum(count > jnp.asarray(spans[:-1], jnp.int32), dtype=jnp.int32)
    duplicate = lax.cond(count > 1,
        lambda indices: lax.switch(branch, tuple(duplicate_span(span) for span in spans), indices),
        lambda _: jnp.bool_(False), target_index)
    error = (duplicate | jnp.any(live & ~valid) | (limit < 0) | (limit > capacity)
             | (count < 0) | (count > width) | (offset < 0) | (offset > limit)
             | (count > limit - offset))

    rows = _bytes_to_words(packed_rows)
    lanes = jnp.arange(page_size, dtype=jnp.int32)
    skip = error if defer_write is None else error | defer_write
    need = jnp.where(skip, 0, count)

    def step(state):
        arena, consumed = state
        first = offset + consumed
        ordinal, filled = first // page_size, first % page_size
        taken = jnp.minimum(need - consumed, page_size - filled)

        def read_open():
            return lax.dynamic_slice_in_dim(arena, frontier.page_ids[ordinal], 1,
                                            axis=0).reshape((page_size, PACKED_WORDS))

        old = lax.cond(filled != 0, read_open,
                       lambda: jnp.zeros((page_size, PACKED_WORDS), jnp.uint32))
        selected = jnp.take(rows, consumed + lanes - filled, axis=0, mode='clip')
        write = (lanes >= filled) & (lanes < filled + taken)
        updated = jnp.where(write[:, None], selected, old)
        return _write_page(arena, frontier.page_ids, ordinal, updated), consumed + taken

    arena, _ = lax.while_loop(lambda state: state[1] < need, step, (frontier.arena, jnp.int32(0)))
    physical = offset + indices
    slots = (jnp.take(frontier.page_ids, physical // page_size, mode='clip') * page_size
             + physical % page_size)
    locator = frontier.locator.at[jnp.where(skip, capacity, target_index)].set(slots, mode='drop')
    return PagedFrontier(arena, locator, frontier.page_ids), error
