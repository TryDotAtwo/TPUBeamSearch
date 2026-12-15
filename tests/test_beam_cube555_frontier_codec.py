import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_cube555_frontier_codec import (
    _apply_register_moves,
    apply_cube555_packed_moves,
    pack_cube555_frontier,
    permute_cube555_frontier,
    prepare_cube555_frontier_codec,
    prepare_cube555_packed_move_plan,
    unpack_cube555_frontier,
    validate_cube555_frontier_state,
)


def _fixture():
    rng = np.random.default_rng(555)
    positions = rng.permutation(150)
    orbits = np.split(positions, (6, 30, 54, 78, 102, 126))
    initial = rng.choice(256, size=150, replace=False).astype(np.uint8)
    generators = np.tile(np.arange(160, dtype=np.int32), (30, 1))
    for generator in generators:
        for orbit in orbits:
            generator[orbit] = np.roll(orbit, rng.integers(len(orbit)))
    return initial, generators, orbits


def test_cube555_packed_wire_and_direct_moves_match_labelled_bytes():
    initial, generators, orbits = _fixture()
    initial_padded = np.pad(initial, (0, 10))
    codec = prepare_cube555_frontier_codec(generators, initial_padded)
    validate_cube555_frontier_state(initial, codec)
    encode = jax.jit(pack_cube555_frontier)
    decode = jax.jit(unpack_cube555_frontier)
    move = jax.jit(permute_cube555_frontier)

    # Independent little-endian wire construction, including the padding bits.
    ordinals = np.empty(150, dtype=np.uint8)
    for orbit in orbits:
        ordinals[orbit] = np.argsort(np.argsort(initial[orbit]))
    expected_word = sum(int(code) << (5 * i) for i, code in enumerate(ordinals))
    expected_bytes = np.frombuffer(expected_word.to_bytes(96, 'little'), dtype=np.uint8)
    packed = encode(initial_padded[None, :], codec)
    assert packed.shape == (1, 96)
    np.testing.assert_array_equal(packed[0], expected_bytes)
    np.testing.assert_array_equal(decode(packed, codec)[0], initial_padded)

    children = initial_padded[generators]
    moved_packed = move(packed, generators)
    np.testing.assert_array_equal(moved_packed, encode(children, codec))
    np.testing.assert_array_equal(decode(moved_packed, codec), children)

    identity = np.arange(160, dtype=np.int32)[None]
    all_generators = np.concatenate((generators, identity))
    plan = prepare_cube555_packed_move_plan(all_generators)
    mixed_parents = np.concatenate((children, initial_padded[None]))
    move_ids = np.arange(len(all_generators), dtype=np.int32)[::-1].copy()
    expected = encode(np.take_along_axis(mixed_parents, all_generators[move_ids], axis=1), codec)
    source_words = encode(mixed_parents, codec).view(jnp.uint32)
    source_words = source_words.at[:, -1].set(source_words[:, -1] | jnp.uint32(0xffffc000))
    sparse = jax.jit(apply_cube555_packed_moves)(source_words, move_ids, plan)
    np.testing.assert_array_equal(sparse.view(jnp.uint8), expected)


def test_register_page_matches_label_permutations_with_distinct_moves_and_padding():
    initial, generators, orbits = _fixture()
    # Sparse turns keep the operation list inside one VREG. Include identity
    # and parents with nonzero unused bits to exercise the last word mask.
    sparse = np.tile(np.arange(160, dtype=np.int32), (30, 1))
    for i in range(1, 30):
        orbit = orbits[1 + i % 6]
        sparse[i, orbit] = np.roll(orbit, 1 + i % 23)
    plan = prepare_cube555_packed_move_plan(sparse)
    codec = prepare_cube555_frontier_codec(generators, np.pad(initial, (0, 10)))
    parents = np.pad(initial, (0, 10))[generators[np.arange(128) % 30]]
    moves = (np.arange(128, dtype=np.int32) * 7) % 30
    expected = pack_cube555_frontier(np.take_along_axis(parents, sparse[moves], axis=1), codec)
    words = pack_cube555_frontier(parents, codec).view(jnp.uint32)
    words = words.at[:, -1].set(words[:, -1] | jnp.uint32(0xffffc000))
    registered = _apply_register_moves(words, jnp.asarray(moves), plan, interpret=True)
    dispatched = jax.jit(apply_cube555_packed_moves)(words, moves, plan)
    for actual in (registered, dispatched):
        np.testing.assert_array_equal(actual.view(jnp.uint8), expected)


def test_cube555_preflight_rejects_out_of_domain_states_and_generators():
    initial, generators, orbits = _fixture()
    codec = prepare_cube555_frontier_codec(generators, initial)
    misplaced = initial.copy()
    first, second = [orbit[0] for orbit in orbits[:2]]
    misplaced[[first, second]] = initial[[second, first]]
    with pytest.raises(ValueError, match='orbit labels'):
        validate_cube555_frontier_state(misplaced, codec)

    wider_orbit = generators.copy()
    wider_orbit[0, :150] = np.roll(np.arange(150), 1)
    with pytest.raises(ValueError, match='five-bit'):
        prepare_cube555_frontier_codec(wider_orbit, initial)

    touched_padding = generators.copy()
    touched_padding[0, [150, 151]] = (151, 150)
    with pytest.raises(ValueError, match='fix padding'):
        prepare_cube555_frontier_codec(touched_padding, initial)


def test_cube555_orbit_arithmetic_matches_all_ordinal_codes_and_relabeled_fallback():
    face_offsets = ((0, 4, 20, 24), (1, 9, 15, 23), (2, 10, 14, 22),
                    (3, 5, 19, 21), (6, 8, 16, 18), (7, 11, 13, 17), (12,))
    identity = np.arange(150, dtype=np.int32)
    generator = identity.copy()
    for offsets in face_offsets:
        orbit = (25 * np.arange(6)[:, None] + offsets).reshape(-1)
        generator[orbit] = np.roll(orbit, 1)

    codec = prepare_cube555_frontier_codec(generator[None], identity)
    assert codec.arithmetic is not None
    expected_bits = sum(1 << (5 * pos) for pos in range(identity.size))
    packed = np.asarray([list(((code * expected_bits) | (0x3ffff << 750)).to_bytes(96, 'little'))
                         for code in range(32)], dtype=np.uint8)
    decode = jax.jit(unpack_cube555_frontier)
    direct = decode(packed, codec)
    np.testing.assert_array_equal(direct, decode(packed, codec._replace(arithmetic=None)))
    np.testing.assert_array_equal(direct[:, 150:], 0)

    relabeled = identity.astype(np.uint8)
    relabeled[[0, 26]] = relabeled[[26, 0]]
    generic = prepare_cube555_frontier_codec(generator[None], relabeled)
    assert generic.arithmetic is None
    encoded = pack_cube555_frontier(relabeled[generator], generic)
    np.testing.assert_array_equal(decode(encoded, generic)[:150], relabeled[generator])
