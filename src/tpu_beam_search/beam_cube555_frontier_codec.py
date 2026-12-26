"""Lossless Cube555 storage with one five-bit label ordinal per position."""

from typing import NamedTuple

from jax import lax
import jax.numpy as jnp
import numpy as np


CUBE555_LOGICAL_BYTES = 150
CUBE555_PACKED_BYTES = 96
_ORDINAL_COUNT = 32
_OCTETS = 19
_WORD_BITS = 32
_PACKED_WORDS = CUBE555_PACKED_BYTES // 4


class Cube555OrbitArithmetic(NamedTuple):
    offset_words: np.ndarray
    face_shifts: np.ndarray
    ordinal_limits: np.ndarray
    strides: np.ndarray


class Cube555FrontierCodec(NamedTuple):
    """Device lookup tables derived from a validated permutation graph."""

    ordinal_by_label: np.ndarray
    label_by_orbit_ordinal: np.ndarray
    orbit_base_by_position: np.ndarray
    arithmetic: Cube555OrbitArithmetic | None = None


class Cube555PackedMovePlan(NamedTuple):
    operations: np.ndarray
    word_ends: np.ndarray
    keep_masks: np.ndarray


def _validate_generators(generators):
    generators = np.asarray(generators)
    width = CUBE555_LOGICAL_BYTES
    if (generators.ndim != 2 or generators.shape[0] == 0 or generators.shape[1] < width
            or not np.issubdtype(generators.dtype, np.integer)
            or not np.all(np.sort(generators[:, :width], axis=1) == np.arange(width))
            or not np.all(generators[:, width:] == np.arange(width, generators.shape[1]))):
        raise ValueError('Cube555 generators must permute 150 logical positions and fix padding')
    return generators


def _logical_host_state(state):
    state = np.asarray(state)
    if (state.ndim != 1 or state.size < CUBE555_LOGICAL_BYTES
            or not np.issubdtype(state.dtype, np.integer)
            or np.any(state < 0) or np.any(state > 255)
            or np.any(state[CUBE555_LOGICAL_BYTES:])):
        raise ValueError('Cube555 storage requires 150 integer bytes and a zero padding tail')
    return state[:CUBE555_LOGICAL_BYTES].astype(np.uint8)


def _prepare_orbit_arithmetic(label_table, bases, orbit_sizes):
    """Prove a grouped affine inverse for every orbit, or keep the table.

    Four byte offsets fit one uint32. Try each group width addressable by
    a shift and a two-bit offset lookup, including one- and two-byte cycles.
    The first two groups determine the only possible stride.
    """
    sizes = np.asarray(orbit_sizes, dtype=np.uint32)
    codes = np.arange(_ORDINAL_COUNT, dtype=np.uint32)
    offsets, shifts, strides = [], [], []
    for labels, count in zip(label_table.reshape(-1, _ORDINAL_COUNT), sizes, strict=True):
        for shift in range(3):
            width = 1 << shift
            base = labels[np.arange(4) % width].astype(np.uint32)
            word = np.sum(base << (8 * np.arange(4, dtype=np.uint32)), dtype=np.uint32)
            stride = int(labels[width]) - int(labels[0]) if count > width else 0
            offset = (word >> ((codes & 3) * 8)) & 255
            decoded = np.where(codes < count, stride * (codes >> shift) + offset, 0)
            if np.array_equal(decoded, labels):
                offsets.append(word)
                shifts.append(shift)
                strides.append(stride)
                break
        else:
            return None
    indices = bases // _ORDINAL_COUNT
    plan = Cube555OrbitArithmetic(*(np.asarray(values, np.uint32)[indices]
                                    for values in (offsets, shifts, sizes, strides)))
    for array in plan:
        array.flags.writeable = False
    return plan


def prepare_cube555_frontier_codec(generators, initial_state):
    """Bind each reference label to the position orbit in which it can move."""
    generators = _validate_generators(generators)
    width = CUBE555_LOGICAL_BYTES

    labels = _logical_host_state(initial_state)
    if np.unique(labels).size != width:
        raise ValueError('Cube555 frontier compression requires distinct labelled positions')
    roots = list(range(width))

    def find(position):
        while roots[position] != position:
            roots[position] = roots[roots[position]]
            position = roots[position]
        return position

    for generator in generators[:, :width]:
        for position, source in enumerate(generator):
            roots[find(position)] = find(int(source))
    orbits = {}
    for position in range(width):
        orbits.setdefault(find(position), []).append(position)
    return _orbit_codec(labels, tuple(orbits.values()))


def prepare_orbit_frontier_codec(goal, structure):
    """Use validated graph orbits. The suffix is fixed and always decodes to zero."""
    width = CUBE555_LOGICAL_BYTES
    if len(goal) > width:
        raise ValueError(f'packed frontier supports at most {width} logical positions')
    orbits = structure.orbits
    if len(goal) < width:
        # Fixed zero positions can share one alphabet without changing any move.
        orbits = (*orbits, tuple(range(len(goal), width)))
    return _orbit_codec(np.pad(goal, (0, width - len(goal))), orbits)


def _orbit_codec(labels, orbits):
    unique = np.unique(labels).size == labels.size
    shape = (256,) if unique else (len(orbits), 256)
    ordinal_by_label = np.full(shape, 255, dtype=np.uint8)
    label_by_orbit_ordinal = np.zeros(len(orbits) * _ORDINAL_COUNT, dtype=np.uint8)
    orbit_base_by_position = np.empty(labels.size, dtype=np.int32)
    sizes = []
    for orbit_index, orbit in enumerate(orbits):
        index = np.asarray(orbit)
        alphabet = np.unique(labels[index])
        if alphabet.size > _ORDINAL_COUNT:
            raise ValueError('position orbit exceeds the five-bit label capacity')
        base = orbit_index * _ORDINAL_COUNT
        orbit_base_by_position[index] = base
        lookup = ordinal_by_label if unique else ordinal_by_label[orbit_index]
        lookup[alphabet] = np.arange(alphabet.size, dtype=np.uint8)
        label_by_orbit_ordinal[base:base + alphabet.size] = alphabet
        sizes.append(alphabet.size)
    for lookup in (ordinal_by_label, label_by_orbit_ordinal, orbit_base_by_position):
        lookup.flags.writeable = False
    arithmetic = _prepare_orbit_arithmetic(label_by_orbit_ordinal, orbit_base_by_position, sizes)
    return Cube555FrontierCodec(ordinal_by_label, label_by_orbit_ordinal,
                               orbit_base_by_position, arithmetic)


def padded_orbit_state(rows):
    rows = np.asarray(rows)
    if rows.ndim == 0 or rows.shape[-1] == 0:
        raise ValueError('expected at least one logical parent position')
    if rows.shape[-1] >= CUBE555_LOGICAL_BYTES:
        return rows
    return np.pad(rows, [(0, 0)] * (rows.ndim - 1)
                  + [(0, CUBE555_LOGICAL_BYTES - rows.shape[-1])])


def host_orbit_ordinals(labels, codec):
    table = np.asarray(codec.ordinal_by_label)
    if table.ndim == 1:
        return table[labels]
    return table[np.asarray(codec.orbit_base_by_position) // _ORDINAL_COUNT, labels]


def validate_cube555_frontier_state(state, codec):
    """Reject a host starting state outside the orbit-valid labelled domain."""
    labels = _logical_host_state(state)
    ordinals = host_orbit_ordinals(labels, codec)
    if ((codec.ordinal_by_label.ndim == 1 and np.unique(labels).size != CUBE555_LOGICAL_BYTES)
            or np.any(ordinals >= _ORDINAL_COUNT)
            or not np.array_equal(
                np.asarray(codec.label_by_orbit_ordinal)[codec.orbit_base_by_position + ordinals],
                labels)):
        raise ValueError('Cube555 initial state has invalid or misplaced orbit labels')


def _require_byte_rows(rows, width, *, exact):
    rows = jnp.asarray(rows)
    if (rows.ndim == 0 or rows.dtype != jnp.uint8 or rows.shape[-1] < width
            or (exact and rows.shape[-1] != width)):
        raise ValueError('invalid Cube555 frontier row shape or dtype')
    return rows


def _pack_ordinals(ordinals):
    # Consecutive octets form 40-bit groups without any cross-group carry.
    ordinals = jnp.pad(ordinals, [(0, 0)] * (ordinals.ndim - 1) + [(0, 2)])
    groups = ordinals.reshape(ordinals.shape[:-1] + (_OCTETS, 8))
    a, b, c, d, e, f, g, h = (groups[..., i] for i in range(8))
    wire = jnp.stack((a | (b << 5), (b >> 3) | (c << 2) | (d << 7),
                      (d >> 1) | (e << 4), (e >> 4) | (f << 1) | (g << 6),
                      (g >> 2) | (h << 3)), axis=-1)
    wire = wire.reshape(wire.shape[:-2] + (CUBE555_PACKED_BYTES - 1,))
    return jnp.pad(wire, [(0, 0)] * (wire.ndim - 1) + [(0, 1)])


def _unpack_ordinals(rows):
    groups = rows[..., :-1].reshape(rows.shape[:-1] + (_OCTETS, 5))
    a, b, c, d, e = (groups[..., i] for i in range(5))
    ordinals = jnp.stack((a, (a >> 5) | (b << 3), b >> 2,
                          (b >> 7) | (c << 1), (c >> 4) | (d << 4), d >> 1,
                          (d >> 6) | (e << 2), e >> 3), axis=-1) & 31
    return ordinals.reshape(rows.shape[:-1] + (_OCTETS * 8,))[..., :CUBE555_LOGICAL_BYTES]


def pack_cube555_frontier(rows, codec):
    """Pack orbit-valid uint8 rows using 750 little-endian bits and zero tail bits."""
    rows = _require_byte_rows(rows, CUBE555_LOGICAL_BYTES, exact=False)
    labels = rows[..., :CUBE555_LOGICAL_BYTES].astype(jnp.int32)
    lookup = jnp.asarray(codec.ordinal_by_label)
    if lookup.ndim == 1:
        ordinals = jnp.take(lookup, labels, mode='clip')
    else:
        orbit = jnp.asarray(codec.orbit_base_by_position) // _ORDINAL_COUNT
        ordinals = lookup[orbit, labels]
    return _pack_ordinals(ordinals)


def unpack_cube555_frontier(rows, codec, *, state_width=160):
    """Decode a bounded tile of packed rows into original byte-labelled states."""
    if type(state_width) is not int or state_width < CUBE555_LOGICAL_BYTES:
        raise ValueError('Cube555 decoded width must contain all 150 logical bytes')
    rows = _require_byte_rows(rows, CUBE555_PACKED_BYTES, exact=True)
    ordinals = _unpack_ordinals(rows)
    if codec.arithmetic is None:
        indices = jnp.asarray(codec.orbit_base_by_position) + ordinals.astype(jnp.int32)
        labels = jnp.take(jnp.asarray(codec.label_by_orbit_ordinal), indices, mode='clip')
    else:
        offset_words, face_shifts, limits, strides = codec.arithmetic
        ordinals = ordinals.astype(jnp.uint32)
        face = ordinals >> jnp.asarray(face_shifts)
        offset = (jnp.asarray(offset_words) >> ((ordinals & 3) * 8)) & 255
        labels = jnp.where(ordinals < jnp.asarray(limits), jnp.asarray(strides) * face + offset, 0).astype(jnp.uint8)
    if state_width == CUBE555_LOGICAL_BYTES:
        return labels
    return jnp.pad(labels, [(0, 0)] * (labels.ndim - 1)
                   + [(0, state_width - CUBE555_LOGICAL_BYTES)])


def permute_cube555_frontier(rows, permutations):
    """Apply validated orbit-preserving permutations directly to packed rows."""
    rows = _require_byte_rows(rows, CUBE555_PACKED_BYTES, exact=True)
    permutations = jnp.asarray(permutations)
    if (permutations.ndim != rows.ndim or permutations.shape[-1] < CUBE555_LOGICAL_BYTES
            or not jnp.issubdtype(permutations.dtype, jnp.integer)):
        raise ValueError('Cube555 permutations must have one position index per logical byte')
    moved = jnp.take_along_axis(_unpack_ordinals(rows), permutations[..., :CUBE555_LOGICAL_BYTES],
                               axis=-1, mode='clip')
    return _pack_ordinals(moved)


def prepare_cube555_packed_move_plan(generators):
    """Precompute the exact changed bit ranges for each legal position permutation."""
    generators = _validate_generators(generators)
    move_count = len(generators)
    word_ends = np.zeros((move_count, _PACKED_WORDS), np.int32)
    tail_bits = (CUBE555_LOGICAL_BYTES * 5) % _WORD_BITS
    keep = [0xffffffff] * (_PACKED_WORDS - 1) + [(1 << tail_bits) - 1]
    keep_masks = np.tile(np.asarray(keep, np.uint32), (move_count, 1))
    packed_operations = []
    for move, permutation in enumerate(generators[:, :CUBE555_LOGICAL_BYTES]):
        words = [{} for _ in range(_PACKED_WORDS)]
        for destination, source in enumerate(map(int, permutation)):
            if source == destination:
                continue
            for bit in range(5):
                dst_word, dst_bit = divmod(destination * 5 + bit, _WORD_BITS)
                src_word, src_bit = divmod(source * 5 + bit, _WORD_BITS)
                shift = dst_bit - src_bit
                # Five bits each for the source word, left shift and right shift.
                operation = src_word | (max(0, shift) << 5) | (max(0, -shift) << 10)
                mask = 1 << dst_bit
                words[dst_word][operation] = words[dst_word].get(operation, 0) | mask
                keep_masks[move, dst_word] &= np.uint32(0xffffffff ^ mask)
        # Prefix zero before the first destination word. Unused operations also have zero mask.
        operations = [(0, 0)]
        for word, groups in enumerate(words):
            operations.extend(groups.items())
            word_ends[move, word] = len(operations) - 1
        packed_operations.append(operations)

    operations = np.zeros((move_count, max(map(len, packed_operations)), 2), np.uint32)
    for move, groups in enumerate(packed_operations):
        operations[move, :len(groups)] = groups
    plan = Cube555PackedMovePlan(operations, word_ends, keep_masks)
    for table in plan:
        table.flags.writeable = False
    return plan


def apply_cube555_packed_moves(words, moves, plan):
    """Apply one move per packed uint32 row using only changed bit groups."""
    if (words.ndim != 2 or words.shape[1] != _PACKED_WORDS or words.dtype != jnp.uint32
            or moves.shape != words.shape[:1] or not jnp.issubdtype(moves.dtype, jnp.integer)):
        raise ValueError('packed Cube555 moves require uint32 [rows,24] and one integer move per row')
    # Both retirement and surplus delivery use 128-row tiles. Avoid padding
    # larger dense shapes, or spanning multiple TPU registers in a gather.
    if words.shape[0] == 128 and plan.operations.shape[1] <= 128:
        return lax.platform_dependent(words, moves, plan, tpu=_apply_register_moves,
                                      default=_apply_packed_moves_xla)
    return _apply_packed_moves_xla(words, moves, plan)


def _apply_packed_moves_xla(words, moves, plan):
    operations = jnp.take(plan.operations, moves, axis=0, mode='clip')
    encoded, masks = operations[..., 0], operations[..., 1]
    source = jnp.take_along_axis(words, encoded & 31, axis=1, mode='clip')
    shifted = (source << ((encoded >> 5) & 31)) >> ((encoded >> 10) & 31)
    sums = jnp.cumsum(shifted & masks, axis=1, dtype=jnp.uint32)
    ends = jnp.take(plan.word_ends, moves, axis=0, mode='clip')
    prefixes = jnp.take_along_axis(sums, ends, axis=1, mode='clip')
    starts = jnp.pad(prefixes[:, :-1], ((0, 0), (1, 0)))
    # Unsigned subtraction recovers the masked contributions of each word
    # even when the cumulative sum wraps. Their destination bits never overlap.
    keep = jnp.take(plan.keep_masks, moves, axis=0, mode='clip')
    return (words & keep) | (prefixes - starts)


def _apply_register_moves(words, moves, plan, *, interpret=False, offsets=None):
    """Apply packed moves to eight parents at once.

    With offsets, read the original 128-lane lines from gather_paged_word_rows.
    Gather changed and retained words independently from those same lines.
    """
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n, size = words.shape
    groups = plan.operations.shape[1]
    if (n % 8 or size != (128 if offsets is not None else _PACKED_WORDS)
            or words.dtype != jnp.uint32 or groups > 128):
        raise ValueError('invalid register move width or operation count')
    if offsets is not None and (offsets.shape != (n,) or offsets.dtype != jnp.int32):
        raise ValueError('expected an int32 offset per source line')

    def row_tile(x):
        return jnp.pad(x, ((0, 0), (0, 128 - x.shape[1])))

    ops = jnp.take(plan.operations, moves, axis=0, mode='clip')
    ends = jnp.take(plan.word_ends, moves, axis=0, mode='clip')
    keep = jnp.take(plan.keep_masks, moves, axis=0, mode='clip')
    def update(parent, encoded, mask, last, retained, output, base=None):
        lane = jnp.arange(128, dtype=jnp.int32)[None, :]
        src = (encoded & 31).astype(jnp.int32)
        unchanged = parent
        if base is not None:
            src = (base + src) & 127
            unchanged = jnp.take_along_axis(parent, (base + lane) & 127,
                                            axis=1, mode='promise_in_bounds')
        source = jnp.take_along_axis(parent, src, axis=1, mode='promise_in_bounds')
        shifted = (source << ((encoded >> 5) & 31)) >> ((encoded >> 10) & 31)
        # Each word occupies a contiguous range of operations. Recover its
        # sum modulo 2**32 from the two inclusive prefixes, including an
        # initial zero for unchanged words. Only the first groups lanes count.
        prefix = shifted & mask
        for bit in range((groups - 1).bit_length()):
            stride = 1 << bit
            prior = pltpu.roll(prefix, stride, axis=1)
            prefix += jnp.where(lane >= stride, prior, jnp.uint32(0))
        through = jnp.take_along_axis(prefix, last, axis=1, mode='promise_in_bounds')
        before = jnp.where(lane > 0, pltpu.roll(through, 1, axis=1), jnp.uint32(0))
        output[...] = (unchanged & retained) | (through - before)

    if offsets is None:
        inputs = tuple(map(row_tile, (words, ops[..., 0], ops[..., 1], ends, keep)))

        def body(parent, op, mask, last, retained, output):
            update(parent[...], op[...], mask[...], last[...], retained[...], output)
    else:
        # A generated operation has three five-bit fields. Each inclusive
        # word end is an index in at most 128 groups. The high seven bits
        # below encode the physical offset even on lanes after word 23.
        control = (row_tile(ops[..., 0]) | (row_tile(ends).astype(jnp.uint32) << 15)
                   | (offsets.astype(jnp.uint32)[:, None] << 22))
        inputs = words, control, row_tile(ops[..., 1]), row_tile(keep)

        def body(parent, op, mask, retained, output):
            encoded = op[...]
            last = ((encoded >> 15) & 127).astype(jnp.int32)
            base = (encoded >> 22).astype(jnp.int32)
            update(parent[...], encoded, mask[...], last, retained[...], output, base)

    spec = pl.BlockSpec((8, 128), lambda block: (block, 0))
    call = pl.pallas_call(
        body, out_shape=jax.ShapeDtypeStruct((n, 128), jnp.uint32),
        in_specs=(spec,) * len(inputs), out_specs=spec, grid=(n // 8,),
        compiler_params=pltpu.CompilerParams(dimension_semantics=('parallel',)),
        name='packed_cube555_register_moves' if offsets is None else 'packed_cube555_line_moves',
        interpret=interpret)
    return call(*inputs)[:, :_PACKED_WORDS]
