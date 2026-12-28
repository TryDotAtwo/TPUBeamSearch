"""Materialize final requests into local frontier rows and remote responses."""
from functools import reduce
from operator import and_, or_

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from .beam_final_validation import pallas_validate_final_requests
from .beam_final_error_summary import pallas_final_error_summary
from .beam_history import COMPACT_HISTORY_VALID, unpack_final_history_word
from .beam_state_width_bridge import pallas_expand_state_rows
from .tpu_layout import TPU_COL_ALIGNMENT


def supports_tiled_final_parent(width):
    """Include every aligned row fitting S2's single vector of packed byte labels."""
    # Each final gather reads one 128-byte tile. The tile count need not
    # be a power of two. Keep the wider standalone materializer unchanged.
    vector_bytes = TPU_COL_ALIGNMENT * jnp.dtype(jnp.uint32).itemsize
    return 0 < width <= vector_bytes and width % TPU_COL_ALIGNMENT == 0


def invalid_local_birth_history(history, target_count, rank, *, world_size,
                                move_count, parent_capacity):
    """Read compact provenance in target order and check its materialization ABI."""
    words = history[:, 0, :].reshape(-1)
    parent, route = unpack_final_history_word(words, world_size=world_size)
    source = route >> jnp.uint32(16)
    owner = (route >> jnp.uint32(8)) & jnp.uint32(255)
    move = route & jnp.uint32(255)
    live = jnp.arange(words.size, dtype=jnp.uint32) < target_count[0]
    valid = (words & jnp.uint32(COMPACT_HISTORY_VALID)) != 0
    local = live & (source == rank)
    bad = (live != valid) | (live & (
        (source >= world_size) | (owner >= world_size) | (move >= move_count)))
    bad |= local & (parent >= parent_capacity)
    return jnp.any(bad)


def _load_child(parent_ref, generators, requests, index, stage, sem, state_len):
    """Wait for one parent row and apply the established TPU permutation."""
    lanes = jnp.arange(128, dtype=jnp.int32)

    def word(row):
        return jnp.sum(jnp.where(lanes == index % 128, requests[row], jnp.uint32(0))
                       .astype(jnp.int32)).astype(jnp.uint32)

    parent, target, packed = word(0), word(2), word(3)
    copy = pltpu.make_async_copy(
        parent_ref.at[pl.ds(parent.astype(jnp.int32), 1), :, :], stage, sem)
    copy.start()
    copy.wait()
    return _select_loaded_child(stage, generators, packed, state_len), target


def pallas_materialize_final(parents,generators,requests,count,target_count,*,state_len,interpret=False,
                             return_counts=None,stage_parents=False):
    """Whole invalid batch yields zero wire and error summary, no parent DMA.

    Caller validates permutations and return ranks and gates sending on errors.
    The parent arena is locally indexed and fits signed32. Each response
    contains the child bytes and the little-endian target index.
    With return_counts, target bounds and route bits are validated before DMA;
    otherwise the original scalar target bound/caller route contract applies.
    """
    if (parents.ndim != 2 or parents.dtype != jnp.uint8 or not 0 < parents.shape[0] < 0x7fffffff
            or not 0 < state_len <= parents.shape[1]-4
            or generators.ndim != 2 or generators.shape[1] % 128
            or parents.shape[1] > generators.shape[1]
            or (parents.shape[1] != generators.shape[1] and not stage_parents)
            or generators.dtype != jnp.int32):
        raise ValueError('invalid final parent/generator ABI')
    parent_width, width = parents.shape[1], generators.shape[1]
    reasons = pallas_validate_final_requests(requests,count,
        jnp.array([parents.shape[0],0],jnp.uint32),target_count,
        move_count=generators.shape[0],interpret=interpret,return_counts=return_counts)
    errors = pallas_final_error_summary(reasons,interpret=interpret)
    n = requests.shape[1]
    if stage_parents:
        # Keep the arbitrary-row DMA operand at request capacity. The original
        # parent IDs have already been validated and remain in the caller's
        # provenance; only this private materializer sees the staged IDs.
        lanes = jnp.arange(n, dtype=jnp.uint32)
        indices = jnp.where(lanes < count[0], requests[0], 0).astype(jnp.int32)
        parents = jax.lax.cond((errors[0, 0] == 0) & (count[0] != 0),
            lambda: jnp.take(parents, indices, axis=0, mode='clip'),
            lambda: jnp.zeros((n, parent_width), jnp.uint8))
        if parent_width != width:
            parents = pallas_expand_state_rows(
                parents, state_len=state_len, kernel_width=width, interpret=interpret)
        requests = requests.at[0].set(lanes)
    if supports_tiled_final_parent(width):
        return _materialize_final_tiled(
            parents, generators, requests, count, errors,
            state_len=state_len, interpret=interpret), errors

    def kernel(p,g,r,c,e,out,staging,sem):
        index = pl.program_id(0)
        staging[...] = jnp.zeros((1,1,width),jnp.uint8)
        @pl.when((index.astype(jnp.uint32) < c[0]) & (e[0,0] == 0))
        def valid():
            child,target = _load_child(p,g,r,index,staging,sem,state_len)
            positions = jnp.arange(width)
            for byte in range(4):
                child = jnp.where(positions == state_len+byte,
                    ((target>>jnp.uint32(byte*8))&jnp.uint32(255)).astype(jnp.uint8),child)
            staging[...] = child[None,None,:]
        # Explicit HBM row DMA avoids an illegal (1,width) pipelined window.
        # The parent read has completed before staging is reused for output.
        store = pltpu.make_async_copy(staging,out.at[pl.ds(index,1),:,:],sem)
        store.start()
        store.wait()
    # Record axis lies outside the two minor tiled dimensions. This may incur
    # physical layout conversion/padding; do not assume reshape is zero-copy.
    wire = pl.pallas_call(kernel,out_shape=jax.ShapeDtypeStruct((n,1,width),jnp.uint8),
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),pl.BlockSpec(generators.shape),
                  pl.BlockSpec((4,128),lambda i:(0,i//128)),pl.BlockSpec((1,)),pl.BlockSpec((2,128))),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),grid=(n,),
        scratch_shapes=(pltpu.VMEM((1,1,width),jnp.uint8),pltpu.SemaphoreType.DMA),
        interpret=interpret,name='beam_final_validated_parent_dma')(parents[:,None,:],generators,requests,count,errors)
    return wire[:,0,:],errors


def _gather_child_bytes(parent, selected):
    """Apply each of eight byte permutations in its own TPU sublane."""
    width = parent.shape[1]
    starts = range(0, width, 128)
    tables = tuple(parent[:, start:start + 128].astype(jnp.uint32) for start in starts)
    output = []
    for start in starts:
        source = selected[:, start:start + 128]
        tile = jnp.zeros((8, 128), jnp.uint32)
        for base, table in zip(starts, tables, strict=True):
            local = source - base
            gathered = jnp.take_along_axis(
                table, jnp.clip(local, 0, 127), axis=1, mode='promise_in_bounds')
            tile = jnp.where((local >= 0) & (local < 128), gathered, tile)
        output.append(tile)
    return jnp.concatenate(output, axis=1)


def _materialize_final_tiled(parents, generators, requests, count, errors, *,
                             state_len, interpret):
    """Read independent parents together and store one contiguous wire tile."""
    batch = 8
    width, n = parents.shape[1], requests.shape[1]
    shape = (n // batch, batch, width)

    def kernel(parent, moves, req, num, error, out, *scratch):
        full, staging, sem = scratch[:batch], scratch[batch], scratch[batch + 1]
        tile = pl.program_id(0)
        start = tile * batch

        def make_tile():
            lanes = jnp.arange(128, dtype=jnp.int32)
            reads, live, packed, targets = [], [], [], []
            for lane in range(batch):
                index = start + lane
                # Mosaic uses signed integer reductions. Exactly one lane
                # contributes to each word, including values with bit 31 set.
                words = jnp.sum(jnp.where(lanes == index % 128, req[...], 0)
                                .astype(jnp.int32), axis=1).astype(jnp.uint32)
                targets.append(words[2])
                packed.append(words[3])
                live.append(index.astype(jnp.uint32) < num[0])
                reads.append(pltpu.make_async_copy(
                    parent.at[pl.ds(words[0].astype(jnp.int32), 1), :, :],
                    full[lane], sem.at[lane]))

                @pl.when(live[lane])
                def start_read():
                    reads[lane].start()

            def wait_row(lane):
                def load():
                    reads[lane].wait()
                    return full[lane][0, 0]

                return jax.lax.cond(live[lane], load, lambda: jnp.zeros(width, jnp.uint8))

            rows = jnp.stack([wait_row(lane) for lane in range(batch)])
            perms = jnp.stack([_select_permutation(moves, value, width) for value in packed])
            positions = jnp.arange(width)
            children = jnp.where(positions < state_len, _gather_child_bytes(rows, perms), 0)
            sublanes = jax.lax.broadcasted_iota(jnp.int32, (batch, width), 0)
            target_words = jnp.zeros((batch, width), jnp.uint32)
            active = jnp.zeros((batch, width), jnp.bool_)
            for lane, (target, enabled) in enumerate(zip(targets, live, strict=True)):
                row = sublanes == lane
                target_words = jnp.where(row, target, target_words)
                active |= row & enabled
            for byte in range(4):
                children = jnp.where(positions == state_len + byte,
                                     (target_words >> jnp.uint32(8 * byte)) & jnp.uint32(255),
                                     children)
            return jnp.where(active, children, 0).astype(jnp.uint8)

        valid_tile = (start.astype(jnp.uint32) < num[0]) & (error[0, 0] == 0)
        staging[0] = jax.lax.cond(valid_tile, make_tile,
                                  lambda: jnp.zeros((batch, width), jnp.uint8))
        store = pltpu.make_async_copy(staging, out.at[pl.ds(tile, 1), :, :], sem.at[batch])
        store.start()
        store.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    wire = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(shape, jnp.uint8),
        in_specs=(hbm, pl.BlockSpec(generators.shape),
                  pl.BlockSpec((4, 128), lambda i: (0, i * batch // 128)),
                  pl.BlockSpec((1,)), pl.BlockSpec((2, 128))),
        out_specs=hbm, grid=(shape[0],),
        scratch_shapes=((pltpu.VMEM((1, 1, width), jnp.uint8),) * batch
                        + (pltpu.VMEM((1, batch, width), jnp.uint8),
                           pltpu.SemaphoreType.DMA((batch + 1,)))),
        interpret=interpret, name='beam_final_validated_parent_tiles')(
            parents[:, None, :], generators, requests, count, errors)
    return wire.reshape(n, width)


def pallas_materialize_history_local_final(
        frontier, parents, generators, history, target_count, rank, common_error, *,
        state_len, interpret=False):
    """Write the local births from validated packed history in target order."""
    capacity, width = frontier.shape
    parent_width = parents.shape[1]
    if (frontier.dtype != jnp.uint8 or not 0 < capacity < 1 << 31 or capacity % 128
            or parents.dtype != jnp.uint8 or not supports_tiled_final_parent(parent_width)
            or parent_width < width or width % 16 or not 0 < state_len <= width
            or generators.shape[1] != parent_width or generators.dtype != jnp.int32
            or history.shape != (capacity // 128, 1, 128) or history.dtype != jnp.uint32
            or target_count.shape != (1,) or target_count.dtype != jnp.uint32
            or common_error.shape not in ((1, 1), (1, 128))):
        raise ValueError('invalid packed local final materialization ABI')

    batch = 8
    move_count = generators.shape[0]
    move_groups = max(1, (move_count + batch - 1) // batch)
    # Put each group in one physical block along the sublane dimension.
    move_table = jnp.pad(generators, ((0, move_groups * batch - move_count), (0, 0)))
    move_table = move_table.reshape(move_groups, batch, parent_width)
    destination = frontier.reshape(-1, batch, width)
    controls = jnp.stack((target_count[0], rank.astype(jnp.uint32),
                          common_error[0, 0].astype(jnp.uint32)))
    controls = jnp.pad(controls, (0, 125))[None]

    def kernel(old, parent, moves, hist, controls, out, *scratch):
        full = scratch[:batch]
        stage, sem = scratch[batch:-1], scratch[-1]
        tile = pl.program_id(0)
        start = tile * batch
        indices = jnp.arange(128, dtype=jnp.int32)
        reads, actions, live = [], [], []

        for lane in range(batch):
            index = start + lane
            word = jnp.sum(jnp.where(indices == index % 128, hist[0], jnp.uint32(0))
                           .astype(jnp.int32)).astype(jnp.uint32)
            parent_id, route = unpack_final_history_word(word)
            source = route >> jnp.uint32(16)
            actions.append((route & jnp.uint32(255)).astype(jnp.int32))
            enabled = ((index.astype(jnp.uint32) < controls[0, 0])
                       & (source == controls[0, 1]) & (controls[0, 2] == 0)
                       & ((word & jnp.uint32(COMPACT_HISTORY_VALID)) != 0))
            live.append(enabled)
            read = pltpu.make_async_copy(
                parent.at[pl.ds(parent_id.astype(jnp.int32), 1), :, :],
                full[lane], sem.at[lane])
            reads.append(read)
            @pl.when(enabled)
            def start_read():
                read.start()

        @pl.when(reduce(or_, live))
        def materialize():
            def wait_row(lane):
                def load():
                    reads[lane].wait()
                    return full[lane][0, 0]

                return jax.lax.cond(live[lane], load,
                                    lambda: jnp.zeros((parent_width,), jnp.uint8))

            rows = jnp.stack([wait_row(lane) for lane in range(batch)])
            def select_move(move):
                # Invalid padded/remote moves can share this branch with a live lane.
                group = jnp.minimum(move // batch, move_groups - 1)
                action = group * batch + jnp.arange(batch, dtype=jnp.int32)
                selected = jnp.sum(jnp.where(action[:, None] == move,
                                             moves[group, :, :], 0), axis=0)
                return jnp.clip(selected, 0, parent_width - 1)

            permutation = jnp.stack([select_move(move) for move in actions])
            children = _gather_child_bytes(rows, permutation)
            children = jnp.where(jnp.arange(parent_width) < state_len,
                                 children, jnp.uint32(0)).astype(jnp.uint8)
            target = out.at[pl.ds(tile, 1), :, :]

            def blend():
                dma = pltpu.make_async_copy(
                    old.at[pl.ds(tile, 1), :, :], stage[0], sem.at[batch])
                dma.start()
                dma.wait()
                active = jnp.zeros((batch, 1), jnp.bool_)
                positions = jnp.arange(batch)[:, None]
                for lane in range(batch):
                    active |= (positions == lane) & live[lane]
                return jnp.where(active, children[:, :width], stage[0][0])

            tile_data = jax.lax.cond(reduce(and_, live), lambda: children[:, :width], blend)
            stage[0][...] = tile_data[None]
            dma = pltpu.make_async_copy(stage[0], target, sem.at[batch])
            dma.start()
            dma.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    result = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(destination.shape, jnp.uint8),
        in_specs=(hbm, hbm, pl.BlockSpec(move_table.shape),
                  pl.BlockSpec((None, 1, 128), lambda block: (block * batch // 128, 0, 0)),
                  pl.BlockSpec((1, 128))),
        out_specs=hbm, input_output_aliases={0: 0}, grid=(capacity // batch,),
        scratch_shapes=((pltpu.VMEM((1, 1, parent_width), jnp.uint8),) * batch
                        + (pltpu.VMEM((1, batch, width), jnp.uint8),
                           pltpu.SemaphoreType.DMA((batch + 1,)))),
        interpret=interpret, name='beam_final_history_local_tile')(
            destination, parents[:, None, :], move_table, history, controls)
    return result.reshape(frontier.shape)


def _select_permutation(generators, packed, width):
    move = ((packed >> jnp.uint32(16)) & jnp.uint32(255)).astype(jnp.int32)
    move_rows = jnp.arange(generators.shape[0], dtype=jnp.int32)
    selected = jnp.sum(jnp.where(move_rows[:, None] == move, generators[...], 0),
                       axis=0).astype(jnp.int32)
    return jnp.clip(selected, 0, width - 1)


def _select_loaded_child(stage, generators, packed, state_len):
    """Permute a byte row after the parent DMA completes."""
    width = stage.shape[-1]
    selected = _select_permutation(generators, packed, width)
    positions = jnp.arange(width, dtype=jnp.int32)
    child = jnp.sum(jnp.where(positions[:, None] == selected[None, :],
                             stage[0, 0].astype(jnp.int32)[:, None], 0),
                    axis=0).astype(jnp.uint8)
    return jnp.where(positions < state_len, child, jnp.uint8(0))


def pallas_materialize_local_final(parents, generators, requests, count, frontier,
                                   common_error, *, state_len, interpret=False):
    """Write validated, uniquely marked local requests into the private frontier.

    Both the accepted target mark and the common error decision must precede
    this call. Old parents remain read-only. The compact destination has only
    state bytes and zero padding, with no response target encoded in it.
    """
    capacity, width = frontier.shape
    n = requests.shape[1]
    parent_width = parents.shape[1]
    if (frontier.dtype != jnp.uint8 or not 0 < capacity < 1 << 31
            or parents.dtype != jnp.uint8 or parent_width < width
            or parent_width % 128 or width % 16 or not 0 < state_len <= width
            or generators.shape[1] != parent_width or generators.dtype != jnp.int32
            or requests.shape != (4, n) or not 0 < n < 1 << 31 or n % 128
            or count.shape != (1,) or common_error.shape != (1, 128)
            or any(x.dtype != jnp.uint32 for x in (requests, count, common_error))):
        raise ValueError('invalid direct local materialization ABI')

    batch = 8

    def kernel(old, parent, moves, req, num, error, out, *scratch):
        full, compact, sem = scratch[:batch], scratch[batch:2 * batch], scratch[-1]
        start = pl.program_id(0) * batch
        lanes = jnp.arange(128, dtype=jnp.int32)

        def word(row, index):
            return jnp.sum(jnp.where(lanes == index % 128, req[row], jnp.uint32(0))
                           .astype(jnp.int32)).astype(jnp.uint32)

        reads, writes, packed, live = [], [], [], []
        # Separate byte refs preserve the original [1,1,width] DMA layout.
        # Each lane owns its semaphore until both transfers have been waited.
        for lane in range(batch):
            index = start + lane
            parent_id, target = word(0, index), word(2, index)
            packed.append(word(3, index))
            live.append((index.astype(jnp.uint32) < num[0]) & (error[0, 0] == 0))
            reads.append(pltpu.make_async_copy(
                parent.at[pl.ds(parent_id.astype(jnp.int32), 1), :, :],
                full[lane], sem.at[lane]))
            writes.append(pltpu.make_async_copy(
                compact[lane], out.at[pl.ds(target.astype(jnp.int32), 1), :, :],
                sem.at[lane]))

            @pl.when(live[lane])
            def start_read():
                reads[lane].start()

        def store_child(lane, child):
            full[lane][...] = child[None, None, :]
            compact[lane][...] = full[lane][:, :, :width]
            writes[lane].start()

        if supports_tiled_final_parent(parent_width):
            @pl.when(live[0])
            def materialize_batch():
                def wait_row(lane):
                    def load():
                        reads[lane].wait()
                        return full[lane][0, 0]
                    return jax.lax.cond(live[lane], load,
                                        lambda: jnp.zeros((parent_width,), jnp.uint8))

                rows = jnp.stack([wait_row(lane) for lane in range(batch)])
                perms = jnp.stack([_select_permutation(moves, value, parent_width)
                                   for value in packed])
                children = _gather_child_bytes(rows, perms)
                for lane in range(batch):
                    @pl.when(live[lane])
                    def materialize():
                        child = jnp.where(jnp.arange(parent_width) < state_len,
                                          children[lane], jnp.uint32(0))
                        store_child(lane, child.astype(jnp.uint8))
        else:
            for lane in range(batch):
                @pl.when(live[lane])
                def materialize():
                    reads[lane].wait()
                    store_child(lane, _select_loaded_child(
                        full[lane], moves, packed[lane], state_len))

        for lane in range(batch):
            @pl.when(live[lane])
            def finish_write():
                writes[lane].wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    result = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((capacity, 1, width), jnp.uint8),
        in_specs=(hbm, hbm, pl.BlockSpec(generators.shape),
                  pl.BlockSpec((4, 128), lambda i: (0, i * batch // 128)),
                  pl.BlockSpec((1,)), pl.BlockSpec((1, 128))),
        out_specs=hbm, input_output_aliases={0: 0}, grid=(n // batch,),
        scratch_shapes=(*[pltpu.VMEM((1, 1, parent_width), jnp.uint8) for _ in range(batch)],
                        *[pltpu.VMEM((1, 1, width), jnp.uint8) for _ in range(batch)],
                        pltpu.SemaphoreType.DMA((batch,))),
        interpret=interpret, name='beam_final_direct_local_materialize')(
            frontier[:, None, :], parents[:, None, :], generators, requests, count, common_error)
    return result[:, 0, :]
