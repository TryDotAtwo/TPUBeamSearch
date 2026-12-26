"""Checked publication and exact rollback for the single packed frontier."""

from dataclasses import dataclass, replace
import warnings

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from .beam_cube555_frontier_codec import (
    CUBE555_LOGICAL_BYTES,
    CUBE555_PACKED_BYTES,
    Cube555FrontierCodec,
    pack_cube555_frontier,
    unpack_cube555_frontier,
    validate_cube555_frontier_state,
)
from .beam_final_paged_arena import (
    PagedFrontier,
    _create_tpu_initial_frontier,
    create_paged_frontier,
    gather_paged_frontier,
)
from .beam_history import RankHistoryStore, compact_final_history_allowed


_RANK_SHARDING = PagedFrontier(P('core'), P('core'), P('core'))
_RECOVERY_ROWS = 16_384


def _assemble_rank_storage(mesh, shards):
    sharding = NamedSharding(mesh, P('core'))

    def assemble(*rank_shards):
        shape = (mesh.size,) + rank_shards[0].shape[1:]
        return jax.make_array_from_single_device_arrays(shape, sharding, rank_shards)

    return jax.tree.map(assemble, *shards)


def _rank_shard(value, rank):
    for shard in value.addressable_shards:
        lead = shard.index[0]
        if (isinstance(lead, slice) and lead.start == rank and lead.stop == rank + 1
                and shard.data.shape[0] == 1):
            return shard.data
        if value.shape[0] == 1 and rank == 0 and shard.data.shape == value.shape:
            return shard.data
    raise ValueError(f'frontier rank {rank} has no local leading-axis shard')


@jax.jit
def _decode_rank_rows(storage, indices, codec):
    source = jax.tree.map(lambda leaf: leaf[0], storage)
    return unpack_cube555_frontier(gather_paged_frontier(source, indices), codec)


@dataclass(frozen=True, eq=False)
class PagedPublishedBeamDepth:
    """One accepted depth, with root and history sufficient for exact rollback."""

    depth: int
    storage: PagedFrontier
    counts: tuple[int, ...]
    history: RankHistoryStore
    root: np.ndarray
    root_rank: int
    codec: Cube555FrontierCodec

    def read_rank(self, rank, logical_indices):
        """Decode only the requested live rows on their owning device."""
        if type(rank) is not int or not 0 <= rank < len(self.counts):
            raise IndexError('frontier rank out of range')
        indices = np.asarray(logical_indices)
        if indices.size and (not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0)
                             or np.any(indices >= self.counts[rank])):
            raise IndexError('frontier index outside the accepted rank count')
        source = jax.tree.map(lambda leaf: _rank_shard(leaf, rank), self.storage)
        return _decode_rank_rows(source, indices.astype(np.int32), self.codec)


def make_initial_paged_depth(start, codec, mesh, capacity, *, root_rank=0, page_size=128,
                             history=None):
    """Allocate the empty packed arena once per rank and install one root row."""
    if (not isinstance(mesh, Mesh) or mesh.axis_names != ('core',) or mesh.is_multi_process
            or type(root_rank) is not int or not 0 <= root_rank < mesh.size):
        raise ValueError('paged frontier requires one local core mesh and a valid root rank')
    validate_cube555_frontier_state(start, codec)
    if history is None:
        history = RankHistoryStore(world_size=mesh.size)
    elif (not isinstance(history, RankHistoryStore) or len(history._layers) != mesh.size
          or any(history._layers)):
        raise ValueError('initial paged history must be empty and match the mesh')
    root = np.array(np.asarray(start)[:CUBE555_LOGICAL_BYTES], dtype=np.uint8, copy=True)
    root.flags.writeable = False
    on_tpu = all(device.platform == 'tpu' for device in mesh.devices.flat)

    def initialize(row, rank, runtime_codec):
        active = jax.lax.axis_index('core') == rank
        packed = pack_cube555_frontier(row[None, :], runtime_codec)
        if on_tpu:
            state = _create_tpu_initial_frontier(capacity, page_size=page_size,
                                                 packed=packed, active=active)
        else:
            state = create_paged_frontier(capacity, page_size=page_size,
                                          packed=jnp.where(active, packed, jnp.uint8(0)))
            state = state._replace(locator=jnp.where(active, state.locator, np.int32(-1)))
        return jax.tree.map(lambda leaf: leaf[None, ...], state)

    init = jax.jit(jax.shard_map(initialize, mesh=mesh, in_specs=(P(), P(), P()),
                                out_specs=_RANK_SHARDING, check_vma=False))
    try:
        storage = jax.block_until_ready(init(root, np.int32(root_rank), codec))
    except jax.errors.JaxRuntimeError as error:
        if 'RESOURCE_EXHAUSTED' not in str(error):
            raise
        warnings.warn('TPU frontier initializer exceeded HBM. Uploading rank-local shards.',
                      RuntimeWarning, stacklevel=2)
        storage = _upload_initial_storage(root, root_rank, codec, mesh, capacity, page_size)
    counts = tuple(int(rank == root_rank) for rank in range(mesh.size))
    return PagedPublishedBeamDepth(0, storage, counts, history,
                                   root, root_rank, codec)


def publish_paged_depth(current, storage, counts, packed_history):
    """Advance exactly one depth after the caller's collective validation gate."""
    ranks, capacity = current.storage.locator.shape
    counts = np.asarray(counts)
    history_shapes = [(ranks, 3, capacity)]
    if compact_final_history_allowed(ranks, 30, capacity):
        history_shapes.append((ranks, 1, capacity))
    if (counts.shape != (ranks,) or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0) or np.any(counts > capacity)
            or not isinstance(packed_history, jax.Array)
            or packed_history.shape not in history_shapes or packed_history.dtype != np.uint32):
        raise ValueError('invalid paged publication counts or history geometry')
    if (not isinstance(storage, PagedFrontier)
            or any(value.shape != old.shape or value.dtype != old.dtype
                   for value, old in zip(storage, current.storage, strict=True))):
        raise ValueError('paged publication must retain the allocated geometry')

    jax.block_until_ready((storage, packed_history))
    counts = tuple(int(count) for count in counts)
    by_rank = tuple(_rank_shard(packed_history, rank)[0] for rank in range(ranks))
    history = current.history._stage_checked_device_layer(
        by_rank, target_counts=counts, depth=current.depth,
        previous_counts=current.counts, move_count=30)
    return replace(current, depth=current.depth + 1, storage=storage, counts=counts, history=history)


def _recovery_history(published):
    # Finish accepted transfers before consuming any still-readable old arena.
    # Keep compact history packed: opening every canonical layer here expands
    # disk-backed words to .wide files and decodes unrelated parent paths.
    published.history.wait_for_transfers()
    ranks = published.history._layers
    if len(ranks) != len(published.counts) or any(len(layers) != published.depth for layers in ranks):
        raise ValueError('accepted history does not match the recoverable depth')
    return published.history


def _recover_labels(published, history, generators, rank, first, stop):
    count = stop - first
    origin = np.full(count, rank, dtype=np.int32)
    parent = np.arange(first, stop, dtype=np.uint64)
    moves = np.empty((published.depth, count), dtype=np.uint8)
    routes = np.empty(count, dtype=np.uint32)
    for layer in range(published.depth - 1, -1, -1):
        for source in range(len(published.counts)):
            lanes = origin == source
            if not np.any(lanes):
                continue
            try:
                parents, route_words = history.read_many(source, layer, parent[lanes])
            except IndexError as error:
                raise ValueError('accepted history references a parent outside its rank') from error
            parent[lanes] = parents
            routes[lanes] = route_words
        origin = (routes >> 16).astype(np.int32)
        if np.any(origin >= len(published.counts)):
            raise ValueError('accepted history references an unknown rank')
        moves[layer] = routes & 255
    if (np.any(origin != published.root_rank) or np.any(parent != 0)
            or np.any(moves >= generators.shape[0])):
        raise ValueError('accepted history has an invalid root or move')

    rows = np.broadcast_to(published.root, (count, CUBE555_LOGICAL_BYTES))
    for move in moves:
        rows = np.take_along_axis(rows, generators[move], axis=1)
    return rows


def _write_host_packed(rows, codec, output):
    ordinals = codec.ordinal_by_label[rows]
    bits = ((ordinals[..., None] >> np.arange(5, dtype=np.uint8)) & 1)
    data = np.packbits(bits.reshape(rows.shape[0], -1), axis=-1, bitorder='little')
    output[:, :data.shape[1]] = data


def _upload_initial_storage(root, root_rank, codec, mesh, capacity, page_size):
    """Install the root with one host staging buffer and no initializer executable."""
    pages = capacity // page_size
    tile_words = 128
    page_tiles = page_size * CUBE555_PACKED_BYTES // (np.dtype(np.uint32).itemsize * tile_words)
    shards = []
    for rank, device in enumerate(mesh.devices.flat):
        arena = np.zeros((1, pages, page_tiles, tile_words), dtype=np.uint32)
        locator = np.full((1, capacity), -1, dtype=np.int32)
        page_ids = np.arange(pages, dtype=np.int32)[None, :]
        if rank == root_rank:
            packed_root = arena.view(np.uint8).reshape(capacity, CUBE555_PACKED_BYTES)[:1]
            _write_host_packed(root[None, :], codec, packed_root)
            locator[0, 0] = 0
            del packed_root
        local = jax.device_put(PagedFrontier(arena, locator, page_ids), device=device)
        shards.append(jax.block_until_ready(local))
        del arena, locator, page_ids
    return _assemble_rank_storage(mesh, shards)


def recover_paged_depth(current, generators, mesh):
    """Rebuild the last accepted depth after destructive device work fails.

    Storage in ``current`` is consumed even if a leaf was not donated yet.
    Recovery holds one encoded rank buffer on the host and uploads it directly
    into the final arena shape. Historical paths are followed in bounded batches.
    """
    ranks, capacity = current.storage.locator.shape
    if (not isinstance(mesh, Mesh) or mesh.axis_names != ('core',) or mesh.is_multi_process
            or mesh.size != ranks or len(current.counts) != ranks):
        raise ValueError('paged recovery mesh does not match the accepted frontier')
    generators = np.asarray(jax.device_get(generators))
    if (generators.ndim != 2 or not 1 <= generators.shape[0] <= 256
            or generators.shape[1] < CUBE555_LOGICAL_BYTES
            or not np.issubdtype(generators.dtype, np.integer)):
        raise ValueError('paged recovery requires the accepted byte permutation table')
    generators = generators[:, :CUBE555_LOGICAL_BYTES]
    history = _recovery_history(current)
    arena_shape = current.storage.arena.shape[1:]
    pages = arena_shape[0]
    local_shapes = tuple((1,) + leaf.shape[1:] for leaf in current.storage)
    for leaf in current.storage:
        if not leaf.is_deleted():
            leaf.delete()

    source_shards = []
    for rank, (device, count) in enumerate(zip(mesh.devices.flat, current.counts, strict=True)):
        arena = np.zeros(local_shapes[0], dtype=np.uint32)
        packed = arena.view(np.uint8).reshape(capacity, CUBE555_PACKED_BYTES)
        locator = np.full(local_shapes[1], -1, dtype=np.int32)
        locator[0, :count] = np.arange(count, dtype=np.int32)
        page_ids = np.arange(pages, dtype=np.int32)[None, :]
        for first in range(0, count, _RECOVERY_ROWS):
            stop = min(first + _RECOVERY_ROWS, count)
            rows = _recover_labels(current, history, generators, rank, first, stop)
            _write_host_packed(rows, current.codec, packed[first:stop])
        shard = jax.device_put(PagedFrontier(arena, locator, page_ids), device=device)
        source_shards.append(jax.block_until_ready(shard))
        del arena, packed, locator, page_ids

    return replace(current, storage=_assemble_rank_storage(mesh, source_shards))
