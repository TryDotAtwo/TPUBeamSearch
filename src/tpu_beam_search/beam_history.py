"""Rank-local history staging and host reconstruction."""
from array import array
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from typing import Callable

import jax
import numpy as np


# Compact history on up to four ranks keeps parent22, move5, owner2,
# source2, valid1. Five through eight ranks use parent20 and two 3-bit ranks.
COMPACT_HISTORY_PARENT_CAPACITY = 1 << 22
COMPACT_HISTORY_VALID = 1 << 31
_DISK_CHUNK_ROWS = 1 << 20
_PACKED_DISK_PARENT_CAPACITY = 1 << 27
_PACKED_DISK_DTYPE = np.dtype([('parent_move', '<u4'), ('ranks', 'u1')], align=False)


def compact_final_history_parent_capacity(world_size):
    """Return the compact parent limit for this mesh, or zero for wide history."""
    if type(world_size) is not int or not 1 <= world_size <= 8:
        return 0
    return COMPACT_HISTORY_PARENT_CAPACITY if world_size <= 4 else 1 << 20


def compact_final_history_allowed(world_size, move_count, parent_capacity):
    return (type(move_count) is int and 1 <= move_count <= 32
            and type(parent_capacity) is int
            and 1 <= parent_capacity <= compact_final_history_parent_capacity(world_size))


def compact_paged_history_enabled(ranks, move_count, capacity):
    """Use a single checked word when all possible source-local indices fit.

    Retain the legacy switch for comparing the wide writer. A forced compact
    request never overrides the layout bounds.
    """
    return (compact_final_history_allowed(ranks, move_count, capacity)
            and os.environ.get('TPUBS_EXPERIMENTAL_R8_HISTORY', '1') == '1')


def packed_disk_history_allowed(world_size, move_count, parent_capacity):
    """Whether three-word device history can use five-byte host records."""
    return (type(world_size) is int and 1 <= world_size <= 8
            and type(move_count) is int and 1 <= move_count <= 32
            and type(parent_capacity) is int and 0 <= parent_capacity <= _PACKED_DISK_PARENT_CAPACITY)


def _compact_history_layout(world_size):
    capacity = compact_final_history_parent_capacity(world_size)
    if not capacity:
        raise ValueError('invalid compact history world size')
    parent_bits = capacity.bit_length() - 1
    rank_bits = (26 - parent_bits) // 2
    return parent_bits, rank_bits


def pack_final_history_word(parent_lo, route, *, world_size=4):
    """Pack an already validated, live record with the original owner and source."""
    parent_bits, rank_bits = _compact_history_layout(world_size)
    # Build a single high field before positioning it. The v5e receive
    # path lost moves below 8 when the isolated move was shifted by 20 and
    # ORed with the other fields. Validated fields occupy disjoint ranges,
    # so radix concatenation cannot carry into the next field.
    header = parent_lo.dtype.type(1 << rank_bits) + (route >> 16)
    header = (header << rank_bits) + ((route >> 8) & 255)
    header = (header << 5) + (route & 255)
    return (header << parent_bits) + parent_lo


def unpack_final_history_word(word, *, world_size=4):
    parent_bits, rank_bits = _compact_history_layout(world_size)
    rank_mask = (1 << rank_bits) - 1
    return (word & ((1 << parent_bits) - 1),
            ((word >> parent_bits) & 31)
            | (((word >> (parent_bits + 5)) & rank_mask) << 8)
            | (((word >> (31 - rank_bits)) & rank_mask) << 16))


@dataclass(frozen=True)
class HistoryEntry:
    parent_idx: int
    route_packed: int

    def __post_init__(self):
        if not isinstance(self.parent_idx,int) or not 0 <= self.parent_idx < 1 << 64:
            raise ValueError('history parent must fit uint64')
        if not isinstance(self.route_packed,int) or not 0 <= self.route_packed < 1 << 32:
            raise ValueError('history route must fit uint32')


@dataclass(frozen=True)
class HistoryPath:
    moves: tuple[int,...]
    parent_indices: tuple[int,...]


def decode_history_soa(records, *, world_size, move_count):
    """Iterate completed host [parent_lo,hi,route,target,valid] uint32 SoA.

    Caller must finish device transfer and retain immutable host storage through
    iteration. This does not wait for DMA or establish collective success.
    Feed this iterator into append_all_rank_layer, which stages every rank
    before publication; a malformed late record must not publish a prefix.
    No destination/source substitution or narrowing of parent IDs is allowed.
    """
    _validate_soa(records)
    _validate_history_geometry(world_size, move_count)
    for column in range(records.shape[1]):
        live = int(records[4,column])
        if live == 0:
            continue
        if live != 1:
            raise ValueError('invalid history validity')
        route = int(records[2,column])
        if route >> 16 >= world_size or (route & 255) >= move_count:
            raise ValueError('invalid history source rank or move')
        parent = int(records[0,column]) | (int(records[1,column]) << 32)
        yield int(records[3,column]), HistoryEntry(parent,route)


def _validate_soa(records):
    import numpy as np

    if (not isinstance(records, np.ndarray) or records.ndim != 2
            or records.shape[0] != 5 or records.dtype != np.uint32):
        raise ValueError('history requires completed host uint32 [5,N]')


def _validate_history_geometry(world_size, move_count):
    if (not isinstance(world_size, int) or not 1 <= world_size <= 65536
            or not isinstance(move_count, int) or not 1 <= move_count <= 256):
        raise ValueError('invalid history geometry')


def _pack_history_soa(records, *, target_count, previous_counts, move_count):
    """Validate one complete destination and return target-ordered host arrays."""
    import numpy as np

    records = np.asarray(records)
    _validate_soa(records)
    if not isinstance(target_count, int) or not 0 <= target_count < 1 << 32:
        raise ValueError('invalid history target_count')
    validity = records[4]
    if np.any(validity > 1):
        raise ValueError('invalid history validity')
    if np.all(validity[:target_count]) and not np.any(validity[target_count:]):
        planes = records[:4, :target_count]
    else:
        planes = records[:4, validity == 1]
    parent_lo, parent_hi, routes, targets = planes
    sources = routes >> np.uint32(16)
    if np.any(sources >= len(previous_counts)) or np.any((routes & 255) >= move_count):
        raise ValueError('invalid history source rank or move')

    parents = parent_lo.astype(np.uint64)
    parents |= parent_hi.astype(np.uint64) << np.uint64(32)
    if np.any(parents >= previous_counts[sources]):
        raise ValueError('history parent exceeds previous logical frontier')
    # The device writes accepted history into destination order. Still accept
    # arbitrary wire order after checking full coverage and uniqueness.
    if targets.size == target_count and np.array_equal(
        targets, np.arange(target_count, dtype=np.uint32)
    ):
        target_indices = slice(None)
    else:
        if np.any(targets >= target_count):
            raise ValueError('history target out of range')
        target_indices = targets.astype(np.intp)
        if np.any(np.bincount(target_indices) > 1):
            raise ValueError('duplicate history target')
        if targets.size != target_count:
            raise ValueError('missing history target')

    stored_parents = array('Q', [0]) * target_count
    stored_routes = array('I', [0]) * target_count
    np.frombuffer(stored_parents, dtype=np.uint64)[target_indices] = parents
    np.frombuffer(stored_routes, dtype=np.uint32)[target_indices] = routes
    return stored_parents, stored_routes


def _gather_history_arrays(parents, routes, indices):
    # Index plain ndarray views so the result owns storage even for memmaps.
    return np.asarray(parents)[indices], np.asarray(routes)[indices]


def _gather_compact_history(words, indices, world_size):
    parents, routes = unpack_final_history_word(words[indices], world_size=world_size)
    return parents.astype(np.uint64), routes


class _PackedDeviceHistory:
    """One validated target-ordered layer, with an asynchronous host copy."""

    def __init__(self, records, count, *, world_size):
        self._records = records if count else None
        self._count = count
        self._world_size = world_size
        self._host = None
        self._compact = records.shape[0] == 1
        self._words = None
        if count:
            records.copy_to_host_async()

    def wait_for_transfer(self):
        if self._compact:
            self._retain_raw_words()
        else:
            self.resolve()

    def _retain_raw_words(self):
        if self._records is not None:
            words = np.asarray(self._records)
            if self._compact:
                words = words[0]
            self._words = (words if self._count == words.shape[-1]
                           else words[..., :self._count].copy())
            self._records = None
        return self._words

    def resolve(self):
        import numpy as np

        if self._host is None:
            parents = array('Q', [0]) * self._count
            routes = array('I', [0]) * self._count
            if self._count:
                parent_words = np.frombuffer(parents, dtype=np.uint64)
                if self._compact:
                    self.wait_for_transfer()
                    low, route = unpack_final_history_word(self._words, world_size=self._world_size)
                    parent_words[:] = low
                else:
                    low, high, route = (self._words if self._words is not None
                                        else np.asarray(self._records)[:, :self._count])
                    parent_words[:] = high
                    parent_words <<= np.uint64(32)
                    parent_words |= low
                np.frombuffer(routes, dtype=np.uint32)[:] = route
                self._words = None
            self._host = parents, routes
            self._records = None
        return self._host

    def read_entry(self, index):
        if not isinstance(index, int) or not 0 <= index < self._count:
            raise IndexError('history parent index out of range')
        if self._compact and self._host is None:
            self.wait_for_transfer()
            return HistoryEntry(*unpack_final_history_word(
                int(self._words[index]), world_size=self._world_size))
        parents, routes = self.resolve()
        return HistoryEntry(parents[index], routes[index])

    def read_many(self, indices):
        if self._host is not None:
            return _gather_history_arrays(*self._host, indices)
        records = self._retain_raw_words()
        if self._compact:
            return _gather_compact_history(records, indices, self._world_size)
        parents = records[1, indices].astype(np.uint64)
        parents <<= np.uint64(32)
        parents |= records[0, indices]
        return parents, records[2, indices]

    def __iter__(self):
        return iter(self.resolve())

    def __getitem__(self, index):
        return self.resolve()[index]


def _pack_history_records(records, target_count):
    if not isinstance(target_count, int) or not 0 <= target_count < 1 << 32:
        raise ValueError('invalid history target_count')
    parents = array('Q', [0]) * target_count
    routes = array('I', [0]) * target_count
    seen = bytearray(target_count)
    count = 0
    for target, entry in records:
        if not isinstance(target, int) or not 0 <= target < target_count:
            raise ValueError('history target out of range')
        if seen[target]:
            raise ValueError('duplicate history target')
        if not isinstance(entry, HistoryEntry):
            raise TypeError('history records require HistoryEntry')
        parents[target], routes[target] = entry.parent_idx, entry.route_packed
        seen[target] = 1
        count += 1
    if count != target_count:
        raise ValueError('missing history target')
    return parents, routes


@partial(jax.jit, static_argnames='width')
def _slice_device_history(records, start, *, width):
    return jax.lax.dynamic_slice_in_dim(records, start, width, axis=1)


def _device_history_chunks(records, count):
    width = min(count, _DISK_CHUNK_ROWS)
    for start in range(0, count, width):
        # Keep the transfer shape constant for a partial last chunk.
        first = min(start, records.shape[1] - width)
        host = np.asarray(_slice_device_history(records, first, width=width))
        yield host[:, start - first:min(start + width, count) - first]


def _write_wide_history(path, count, chunks):
    """Write a uint64 parent plane followed by a uint32 route plane."""
    with path.open('wb') as stream:
        start = 0
        for parents, routes in chunks:
            stream.seek(8 * start)
            stream.write(memoryview(parents).cast('B'))
            stream.seek(8 * count + 4 * start)
            stream.write(memoryview(routes).cast('B'))
            start += len(parents)
        stream.flush()
        os.fsync(stream.fileno())


def _write_disk_chunks(path, chunks):
    with path.open('wb') as stream:
        for records in chunks:
            stream.write(memoryview(records).cast('B'))
        stream.flush()
        os.fsync(stream.fileno())


def _pack_disk_history(low, high, routes, previous_counts, move_count, *, parent_bits, out=None):
    source = routes >> 16
    owner = (routes >> 8) & 255
    move = routes & 255
    # These three fields cover all route bits, including bits the file omits.
    if (np.any(high) or np.any(low >= 1 << parent_bits)
            or np.any(source >= len(previous_counts)) or np.any(owner >= len(previous_counts))
            or np.any(move >= move_count) or np.any(low >= previous_counts[source])):
        layout = 'disk' if out is None else 'RAM'
        raise ValueError(f'invalid packed {layout} history record')
    packed = np.empty(low.size, dtype=_PACKED_DISK_DTYPE) if out is None else out
    packed['parent_move'] = low | (move << parent_bits)
    packed['ranks'] = (source << 3) | owner
    return packed


def _unpack_disk_history(records, *, parent_bits):
    words = records['parent_move']
    ranks = records['ranks'].astype(np.uint32)
    parents = (words & ((1 << parent_bits) - 1)).astype(np.uint64)
    routes = (words >> parent_bits) | ((ranks & 7) << 8) | ((ranks >> 3) << 16)
    return parents, routes


class _PackedMemoryLayer:
    """Keep the checked file representation in RAM. Decode only requested rows."""

    def __init__(self, records, count, previous, moves, parent_bits):
        data = np.empty(count, dtype=_PACKED_DISK_DTYPE)
        start = 0
        for low, high, route in _device_history_chunks(records, count):
            stop = start + low.size
            _pack_disk_history(low, high, route, previous, moves, parent_bits=parent_bits,
                               out=data[start:stop])
            start = stop
        if start != count:
            raise ValueError('incomplete packed history transfer')
        data.flags.writeable = False
        self._count = count
        self._packed_parent_bits = parent_bits
        self._data = data

    def read_entry(self, index):
        if not isinstance(index, int) or not 0 <= index < self._count:
            raise IndexError('history parent index out of range')
        parent, route = self.read_many(index)
        return HistoryEntry(int(parent), int(route))

    def read_many(self, indices):
        return _unpack_disk_history(self._data[indices], parent_bits=self._packed_parent_bits)

    def resolve(self):
        # Explicit access to the entire layer does not retain a second copy.
        return self.read_many(slice(None))

    def __iter__(self):
        return iter(self.resolve())

    def __getitem__(self, index):
        return self.resolve()[index]


class _DiskHistoryLayer:
    """Immutable file-backed history for a single rank and accepted depth."""

    def __init__(self, directory, rank, count, *, compact_world_size=None, packed_parent_bits=None):
        self._path = directory / f'rank-{rank}'
        self._count = count
        self._compact_world_size = compact_world_size
        # The layer owns its format: new wider parents must not reinterpret old bytes.
        self._packed_parent_bits = packed_parent_bits

    def _compact_words(self):
        return np.memmap(self._path, np.uint32, mode='r', shape=(self._count,))

    def _packed_records(self):
        return np.memmap(self._path, _PACKED_DISK_DTYPE, mode='r', shape=(self._count,))

    def _wide_planes(self, path):
        return (np.memmap(path, np.uint64, mode='r', shape=(self._count,)),
                np.memmap(path, np.uint32, mode='r', offset=8 * self._count,
                          shape=(self._count,)))

    def resolve(self):
        path = self._path
        if self._packed_parent_bits is not None or self._compact_world_size is not None:
            path = path.with_suffix('.wide')
            if not path.exists():
                if self._packed_parent_bits is not None:
                    records = self._packed_records()
                    decode = partial(_unpack_disk_history, parent_bits=self._packed_parent_bits)
                else:
                    records = self._compact_words()

                    def decode(words):
                        parents, routes = unpack_final_history_word(
                            words, world_size=self._compact_world_size)
                        return parents.astype(np.uint64), routes

                def chunks():
                    for start in range(0, self._count, _DISK_CHUNK_ROWS):
                        yield decode(records[start:start + _DISK_CHUNK_ROWS])

                pending = path.with_suffix('.pending')
                try:
                    _write_wide_history(pending, self._count, chunks())
                    pending.replace(path)
                finally:
                    pending.unlink(missing_ok=True)
        return self._wide_planes(path)

    def read_entry(self, index):
        if not isinstance(index, int) or not 0 <= index < self._count:
            raise IndexError('history parent index out of range')
        if self._packed_parent_bits is not None:
            parent, route = _unpack_disk_history(
                self._packed_records()[index], parent_bits=self._packed_parent_bits)
            return HistoryEntry(int(parent), int(route))
        if self._compact_world_size is not None:
            return HistoryEntry(*unpack_final_history_word(
                int(self._compact_words()[index]), world_size=self._compact_world_size))
        parents, routes = self.resolve()
        return HistoryEntry(int(parents[index]), int(routes[index]))

    def read_many(self, indices):
        if self._packed_parent_bits is not None:
            return _unpack_disk_history(self._packed_records()[indices],
                                        parent_bits=self._packed_parent_bits)
        if self._compact_world_size is not None:
            return _gather_compact_history(self._compact_words(), indices, self._compact_world_size)
        return _gather_history_arrays(*self._wide_planes(self._path), indices)

    def __iter__(self):
        return iter(self.resolve())

    def __getitem__(self, index):
        return self.resolve()[index]


def _retain_host_history(directory, rank, parents, routes):
    if directory is None or not len(parents):
        return parents, routes
    stored = _DiskHistoryLayer(directory, rank, len(parents))
    _write_wide_history(stored._path, len(parents), ((parents, routes),))
    return stored


def _retain_device_history(directory, rank, records, count, *, world_size,
                           packed_previous_counts=None, move_count=None):
    if directory is None and (packed_previous_counts is None or records.shape[0] == 1):
        return _PackedDeviceHistory(records, count, world_size=world_size)
    if not count:
        return array('Q'), array('I')
    if records.shape[0] == 1:
        stored = _DiskHistoryLayer(directory, rank, count, compact_world_size=world_size)
        _write_disk_chunks(stored._path, (words[0] for words in _device_history_chunks(records, count)))
        return stored
    if packed_previous_counts is not None:
        # Keep legacy 26-bit files byte-identical; bit 31 is available to move5
        # only in a layer explicitly tagged with the 27-bit parent layout.
        parent_bits = 26 if np.max(packed_previous_counts) <= 1 << 26 else 27
        if directory is None:
            return _PackedMemoryLayer(
                records, count, packed_previous_counts, move_count, parent_bits)
        stored = _DiskHistoryLayer(directory, rank, count, packed_parent_bits=parent_bits)
        _write_disk_chunks(stored._path, (
            _pack_disk_history(low, high, routes, packed_previous_counts, move_count,
                               parent_bits=parent_bits)
            for low, high, routes in _device_history_chunks(records, count)))
        return stored

    def chunks():
        for lo, hi, route in _device_history_chunks(records, count):
            parents = hi.astype(np.uint64)
            parents <<= np.uint64(32)
            parents |= lo
            yield parents, route

    stored = _DiskHistoryLayer(directory, rank, count)
    _write_wide_history(stored._path, count, chunks())
    return stored


_INDEXED_LAYERS = (_PackedDeviceHistory, _PackedMemoryLayer, _DiskHistoryLayer)


class RankHistoryStore:
    """Append-only history of uint64 parents and uint32 routes.

    A checked device layer can hold one pending host transfer across depths.
    A compact layer stays packed for individual lookups until a caller asks
    for the canonical parent and route arrays. Failed validation publishes no
    layer. An optional directory backs each accepted layer with immutable
    files and completes the writes before publication. The caller owns cleanup
    of accepted files. The store has one host writer.
    """

    def __init__(self, *, world_size: int, directory=None, packed_ram=False):
        if not isinstance(world_size,int) or not 1 <= world_size <= 65536:
            raise ValueError('invalid history world_size')
        if array('Q').itemsize != 8 or array('I').itemsize != 4:
            raise RuntimeError('host array word sizes do not match history ABI')
        if type(packed_ram) is not bool or (packed_ram and directory is not None):
            raise ValueError('packed RAM requires in-memory history')
        self._packed_ram = packed_ram
        self._layers = [[] for _ in range(world_size)]
        self._pending = ()
        self._directory = None
        if directory is not None:
            directory = Path(directory).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            self._directory = Path(mkdtemp(prefix='tpubeam-history-', dir=directory))

    @property
    def directory(self):
        """Return this search's unique persistent directory, if set."""
        return self._directory

    @contextmanager
    def _layer_files(self, depth):
        files = None
        if self.directory is not None:
            files = Path(mkdtemp(prefix=f'layer-{depth:06d}-', dir=self.directory))
        try:
            yield files
        except BaseException as error:
            if files is not None:
                try:
                    rmtree(files)
                except OSError as cleanup_error:
                    error.add_note(f'could not remove incomplete history layer: {cleanup_error}')
            raise

    def _with_layer(self, additions):
        staged = copy(self)
        staged._layers = [layers + [layer]
                          for layers, layer in zip(self._layers, additions, strict=True)]
        # A device publication drains the previous copy before staging.
        # A host-only append may follow a pending transfer. Preserve it.
        staged._pending += tuple(layers[-1] for layers in staged._layers
                                 if isinstance(layers[-1], _PackedDeviceHistory))
        return staged

    def _rank(self, rank):
        if not isinstance(rank,int) or not 0 <= rank < len(self._layers):
            raise IndexError('history rank out of range')
        return self._layers[rank]

    def append_rank_layer(self, rank, records, *, target_count):
        layers = self._rank(rank)
        with self._layer_files(len(layers)) as files:
            layers.append(_retain_host_history(
                files, rank, *_pack_history_records(records, target_count)))

    def append_all_rank_layer(self, records_by_rank, *, target_counts, depth):
        """Publish one validated host depth across all ranks, or change nothing.

        Single-host, single-writer operation after completed transfers and a
        successful distributed decision. This does not perform either wait.
        Existing layer arrays are shared; only rank layer lists are copied.
        Mixing with rank-local appends requires every rank at the same depth.
        """
        staged = self.stage_all_rank_layer(records_by_rank, target_counts=target_counts, depth=depth)
        self._layers = staged._layers

    def stage_all_rank_layer(self, records_by_rank, *, target_counts, depth):
        """Return a complete replacement history without changing this store.

        Used when frontier and history must be promoted through one enclosing
        state handle. Prior immutable layer arrays are shared, not recopied.
        """
        records_by_rank, target_counts = self._publication_inputs(
            records_by_rank, target_counts, depth)
        with self._layer_files(depth) as files:
            return self._with_layer(
                _retain_host_history(files, rank, *_pack_history_records(records, count))
                for rank, (records, count) in enumerate(zip(records_by_rank, target_counts, strict=True)))

    def stage_all_rank_soa_layer(self, records_by_rank, *, target_counts, depth,
                                 previous_counts, move_count):
        """Stage the completed wire arrays without creating entries per record."""
        import numpy as np

        records_by_rank, target_counts = self._publication_inputs(
            records_by_rank, target_counts, depth)
        world_size = len(self._layers)
        _validate_history_geometry(world_size, move_count)
        previous_counts = tuple(previous_counts)
        if len(previous_counts) != world_size or any(
            not isinstance(count, int) or not 0 <= count < 1 << 64
            for count in previous_counts
        ):
            raise ValueError('invalid previous logical frontier counts')
        bounds = np.asarray(previous_counts, dtype=np.uint64)
        with self._layer_files(depth) as files:
            return self._with_layer(
                _retain_host_history(files, rank, *_pack_history_soa(
                    records, target_count=count, previous_counts=bounds, move_count=move_count))
                for rank, (records, count) in enumerate(zip(records_by_rank, target_counts, strict=True)))

    def _stage_checked_device_layer(self, records_by_rank, *, target_counts, depth,
                                    previous_counts=None, move_count=None):
        """Stage ordered compact words or [parent_lo, parent_hi, route].

        Source bounds and move count allow five-byte storage on disk or in
        constrained RAM. The device wire and the ordinary async path are unchanged.
        """
        import jax
        import numpy as np

        records_by_rank, target_counts = self._publication_inputs(
            records_by_rank, target_counts, depth)
        world_size = len(self._layers)
        packed_previous_counts = None
        if previous_counts is not None or move_count is not None:
            try:
                previous_counts = tuple(previous_counts)
            except TypeError:
                raise ValueError('invalid previous logical frontier counts') from None
            if len(previous_counts) != world_size or any(
                type(count) is not int or not 0 <= count < 1 << 64 for count in previous_counts
            ):
                raise ValueError('invalid previous logical frontier counts')
            if type(move_count) is not int or not 1 <= move_count <= 256:
                raise ValueError('invalid history move count')
            if ((self.directory is not None or self._packed_ram)
                    and packed_disk_history_allowed(world_size, move_count, max(previous_counts))):
                packed_previous_counts = np.asarray(previous_counts, dtype=np.uint32)
        for records, count in zip(records_by_rank, target_counts, strict=True):
            if (not isinstance(records, jax.Array) or records.ndim != 2
                    or records.shape[0] not in (1, 3) or records.dtype != np.uint32
                    or not isinstance(count, int) or not 0 <= count <= records.shape[1]):
                raise ValueError('invalid checked device history geometry')
            if (self._packed_ram and records.shape[0] == 3 and count
                    and packed_previous_counts is None):
                raise ValueError('wide history cannot fit the selected host encoding')
            if (records.shape[0] == 1
                    and records.shape[1] > compact_final_history_parent_capacity(world_size)):
                raise ValueError('invalid compact device history geometry')
        # The previous depth's copy could run while this depth was computed.
        # Resolve it before retaining a second layer of device buffers.
        self.wait_for_transfers()
        with self._layer_files(depth) as files:
            return self._with_layer(
                _retain_device_history(files, rank, records, count, world_size=world_size,
                                       packed_previous_counts=packed_previous_counts,
                                       move_count=move_count)
                for rank, (records, count) in enumerate(zip(records_by_rank, target_counts, strict=True)))

    def wait_for_transfers(self):
        """Make every accepted history layer ready for host access."""
        for layer in self._pending:
            layer.wait_for_transfer()
        self._pending = ()

    def _publication_inputs(self, records_by_rank, target_counts, depth):
        if (not isinstance(depth, int) or depth < 0
                or any(len(layers) != depth for layers in self._layers)):
            raise ValueError('history publication depth mismatch')
        records_by_rank, target_counts = tuple(records_by_rank), tuple(target_counts)
        if len(records_by_rank) != len(self._layers) or len(target_counts) != len(self._layers):
            raise ValueError('history publication must include every rank')
        return records_by_rank, target_counts

    def _published_lengths(self):
        return tuple(tuple(layer._count if isinstance(layer, _INDEXED_LAYERS)
                           else len(layer[0]) for layer in ranks) for ranks in self._layers)

    def ordered_link_digest(self, depth, counts, *, visit=None):
        """Same canonical rank/parent64/route order as the physical comparison."""
        import hashlib
        digest = hashlib.sha256(np.asarray((depth, *counts), dtype="<u8").tobytes())
        for rank, count in enumerate(counts):
            # One plane at a time for long disk-backed layers. Keep the
            # inter-rank and per-plane byte order independent of chunking.
            def parts(check):
                for first in range(0, count, _DISK_CHUNK_ROWS):
                    ids = np.arange(first, min(first + _DISK_CHUNK_ROWS, count), dtype=np.intp)
                    pair = self.read_many(rank, depth - 1, ids)
                    if check and visit is not None:
                        visit(rank, *pair)
                    yield pair

            if count <= _DISK_CHUNK_ROWS:
                for parents, routes in parts(True):
                    digest.update(np.ascontiguousarray(parents, dtype="<u8"))
                    digest.update(np.ascontiguousarray(routes, dtype="<u4"))
            else:
                for field, dtype in enumerate(("<u8", "<u4")):
                    for pair in parts(field == 0):
                        digest.update(np.ascontiguousarray(pair[field], dtype=dtype))
        return digest.hexdigest()

    def full_input_work(self, beam_width):
        """Depth of the first full frontier and committed K-to-K transitions.

        The published host lengths are sufficient, including for disk-backed
        and compact history. A first fill can have zero subsequent transitions.
        """
        previous, completed = 1, 0
        first = 0 if beam_width == 1 else None
        for depth, counts in enumerate(zip(*self._published_lengths(), strict=True), 1):
            total = sum(counts)
            if first is None and total == beam_width:
                first = depth
            completed += int(previous == total == beam_width)
            previous = total
        return first, completed

    def has_full_transition(self, beam_width):
        return self.full_input_work(beam_width)[1] > 0

    def same_published_links(self, other):
        """Compare accepted parent and route records in bounded host chunks."""
        lengths = self._published_lengths()
        if lengths != other._published_lengths():
            return False
        for rank, depths in enumerate(lengths):
            for depth, count in enumerate(depths):
                for first in range(0, count, _DISK_CHUNK_ROWS):
                    ids = np.arange(first, min(first + _DISK_CHUNK_ROWS, count), dtype=np.intp)
                    ours = self.read_many(rank, depth, ids)
                    theirs = other.read_many(rank, depth, ids)
                    if not all(np.array_equal(a, b) for a, b in zip(ours, theirs, strict=True)):
                        return False
        return True

    def _stored_layer(self, rank, layer):
        layers = self._rank(rank)
        if not isinstance(layer,int) or not 0 <= layer < len(layers):
            raise IndexError('history layer out of range')
        return layers[layer]

    def read_entry(self, rank, layer, index):
        stored = self._stored_layer(rank, layer)
        if isinstance(stored, _INDEXED_LAYERS):
            return stored.read_entry(index)
        parents,routes = stored
        if not isinstance(index,int) or not 0 <= index < len(parents):
            raise IndexError('history parent index out of range')
        return HistoryEntry(parents[index],routes[index])

    def read_many(self, rank, layer, indices):
        """Gather owned uint64 parents and uint32 routes in query order.

        Indices are one-dimensional integers, with repeats allowed. An empty
        one-dimensional request returns empty arrays without reading the layer.
        """
        stored = self._stored_layer(rank, layer)
        indices = np.asarray(indices)
        if indices.ndim != 1:
            raise ValueError('history indices must be one-dimensional integers')
        if not indices.size:
            return np.empty(0, np.uint64), np.empty(0, np.uint32)
        if indices.dtype.kind not in 'iu':
            raise ValueError('history indices must be one-dimensional integers')
        private = isinstance(stored, _INDEXED_LAYERS)
        count = stored._count if private else len(stored[0])
        if int(indices.min()) < 0 or int(indices.max()) >= count:
            raise IndexError('history parent index out of range')
        indices = indices.astype(np.intp, copy=False)
        if private:
            return stored.read_many(indices)
        return _gather_history_arrays(*stored, indices)


def decode_extended_edge(parents, routes, *, move_count):
    """Decode one solved link or a vector of ordered CSR history links.

    Wide graph records use [real parent | source | ordinal group] in the
    uint64 slot. Keep the stored words unchanged through selection and
    publication. Only the real parent is an index into an earlier layer.
    """
    from .beam_adjacency import EDGE_GROUP_BITS

    if not 256 < move_count <= np.iinfo(np.int32).max:
        raise ValueError('invalid extended graph degree')
    source = (parents & 0xffffffff) >> EDGE_GROUP_BITS
    if np.any(source != (routes >> 16)) or np.any(source >= 256):
        raise ValueError('extended edge source disagrees with route')
    moves = ((parents & ((1 << EDGE_GROUP_BITS) - 1)) << 8) | (routes & 255)
    if np.any(moves >= move_count):
        raise ValueError('extended edge exceeds move_count')
    return parents >> 32, moves


def replay_history_slice(history, root, root_rank, generators, depth, world_size, rank, first, stop):
    """Recover a bounded target interval solely through its committed links."""
    from .beam_adjacency import AdjacencyGraph

    extended = isinstance(generators, AdjacencyGraph) and generators.shape[0] > 256
    count = stop - first
    origin = np.full(count, rank, dtype=np.int32)
    parent = np.arange(first, stop, dtype=np.uint64)
    moves = np.empty((depth, count), dtype=np.int32 if extended else np.uint8)
    routes = np.empty(count, dtype=np.uint32)
    for layer in range(depth - 1, -1, -1):
        for source in range(world_size):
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
        if np.any(origin >= world_size):
            raise ValueError('accepted history references an unknown rank')
        if np.any(((routes >> 8) & 255) >= world_size):
            raise ValueError('accepted history references an unknown owner')
        if extended:
            parent, moves[layer] = decode_extended_edge(parent, routes, move_count=generators.shape[0])
        else:
            moves[layer] = routes & 255
    if (np.any(origin != root_rank) or np.any(parent != 0)
            or np.any(moves >= generators.shape[0])):
        raise ValueError('accepted history has an invalid root or move')

    if isinstance(generators, AdjacencyGraph):
        return generators.walk(root, moves)
    rows = np.broadcast_to(root, (count, len(root)))
    for move in moves:
        rows = np.take_along_axis(rows, generators[move], axis=1)
    return rows


def reconstruct_history(solved: HistoryEntry, *, depth: int, world_size: int,
                        move_count: int,
                        read_entry: Callable[[int,int,int],HistoryEntry]) -> HistoryPath:
    """Follow (source rank, previous layer, local parent), returning forward order.

    The service must validate layer/index bounds and retain immutable history
    through this call. Depth counts generated moves; zero yields an empty path.
    K1/K2 suffixes and actual puzzle replay are separate caller responsibilities.
    No owner/target rank substitution or parent-index truncation is permitted.
    """
    if not isinstance(depth,int) or depth < 0:
        raise ValueError('history depth must be nonnegative')
    if not 1 <= world_size <= 65536 or not 1 <= move_count <= np.iinfo(np.int32).max:
        raise ValueError('invalid history rank/move geometry')
    moves, parents = [], []
    cursor = solved
    for remaining in range(depth,0,-1):
        if not isinstance(cursor,HistoryEntry):
            raise TypeError('history service must return HistoryEntry')
        rank = cursor.route_packed >> 16
        if rank >= world_size:
            raise ValueError('history source rank exceeds world_size')
        parent, move = cursor.parent_idx, cursor.route_packed & 255
        if move_count > 256:
            parent, move = decode_extended_edge(parent, cursor.route_packed, move_count=move_count)
            if ((cursor.route_packed >> 8) & 255) >= world_size:
                raise ValueError('extended edge has an invalid owner')
            # Directed graph sessions always seed rank zero with one vertex.
            if remaining == 1 and (rank or parent):
                raise ValueError('extended edge references an invalid search root')
        elif move >= move_count:
            raise ValueError('history move exceeds move_count')
        moves.append(move)
        parents.append(parent)
        if remaining > 1:
            cursor = read_entry(rank, remaining - 2, parent)
    return HistoryPath(tuple(reversed(moves)),tuple(reversed(parents)))
