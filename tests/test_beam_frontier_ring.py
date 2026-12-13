import jax
import jax.numpy as jnp
import numpy as np


def test_frontier_ring_gathers_rank_local_parent_prefix_and_ring_offsets():
    from tpu_beam_search.beam_frontier_ring import gather_frontier_ring

    frontier = jnp.arange(16 * 4, dtype=jnp.uint8).reshape((16, 4))
    result = gather_frontier_ring(
        frontier,
        jnp.asarray([11], jnp.uint32),
        jnp.asarray([1], jnp.uint32),
        parents_per_slot=4,
        slot_count=2,
        move_count=2,
    )

    assert result.parent_slots.shape == (2, 4, 4)
    np.testing.assert_array_equal(np.asarray(result.parent_slots),
                                  np.asarray(frontier[8:16]).reshape((2, 4, 4)))
    np.testing.assert_array_equal(np.asarray(result.parent_counts[:, 0]), [3, 0])
    np.testing.assert_array_equal(np.asarray(result.parent_counts[:, 1:]), 0)
    np.testing.assert_array_equal(np.asarray(result.parent_bases), [[8, 0], [12, 0]])
    np.testing.assert_array_equal(np.asarray(result.payload_ring_base), [16])
    assert int(result.error[0, 0]) == 0


def test_frontier_ring_rejects_count_and_ring_index_before_admitting_parents():
    from tpu_beam_search.beam_frontier_ring import gather_frontier_ring

    frontier = jnp.arange(16 * 4, dtype=jnp.uint8).reshape((16, 4))
    over_count = gather_frontier_ring(
        frontier, jnp.asarray([17], jnp.uint32), jnp.asarray([0], jnp.uint32),
        parents_per_slot=4, slot_count=2, move_count=2,
    )
    assert int(over_count.error[0, 0]) == 1
    assert not np.asarray(over_count.parent_counts).any()
    assert not np.asarray(over_count.parent_bases).any()

    outside_frontier = gather_frontier_ring(
        frontier, jnp.asarray([11], jnp.uint32), jnp.asarray([2], jnp.uint32),
        parents_per_slot=4, slot_count=2, move_count=2,
    )
    assert int(outside_frontier.error[0, 0]) == 1
    assert not np.asarray(outside_frontier.parent_counts).any()
    assert not np.asarray(outside_frontier.parent_bases).any()


def _frontier_with_absolute_row_ids(capacity):
    rows = jnp.arange(capacity, dtype=jnp.uint32)
    encoded = jnp.stack((rows & 0xFF, rows >> 8), axis=1).astype(jnp.uint8)
    return encoded


def test_unaligned_tail_ring_gathers_absolute_rows_without_dynamic_slice_clamp():
    from tpu_beam_search.beam_frontier_ring import gather_frontier_ring

    frontier = _frontier_with_absolute_row_ids(1025)
    result = gather_frontier_ring(
        frontier, jnp.asarray([1025], jnp.uint32), jnp.asarray([4], jnp.uint32),
        parents_per_slot=256, slot_count=1, move_count=1)

    np.testing.assert_array_equal(np.asarray(result.parent_slots[0, 0]), [0, 4])
    np.testing.assert_array_equal(np.asarray(result.parent_counts[:, 0]), [1])
    np.testing.assert_array_equal(np.asarray(result.parent_bases), [[1024, 0]])
    assert int(result.error[0, 0]) == 0


def test_frontier_ring_129_capacity_uses_last_absolute_row_and_zero_padding():
    from tpu_beam_search.beam_frontier_ring import gather_frontier_ring

    frontier = _frontier_with_absolute_row_ids(129)
    result = gather_frontier_ring(
        frontier, jnp.asarray([129], jnp.uint32), jnp.asarray([1], jnp.uint32),
        parents_per_slot=128, slot_count=1, move_count=1)

    expected = np.zeros((128, 2), np.uint8)
    expected[0] = [128, 0]
    np.testing.assert_array_equal(np.asarray(result.parent_slots[0]), expected)
    np.testing.assert_array_equal(np.asarray(result.parent_counts[:, 0]), [1])
    np.testing.assert_array_equal(np.asarray(result.parent_bases), [[128, 0]])
    assert int(result.error[0, 0]) == 0


def test_frontier_ring_pads_storage_smaller_than_one_window_and_empty_rank():
    from tpu_beam_search.beam_frontier_ring import gather_frontier_ring

    frontier = _frontier_with_absolute_row_ids(100)
    one_window = gather_frontier_ring(
        frontier, jnp.asarray([100], jnp.uint32), jnp.asarray([0], jnp.uint32),
        parents_per_slot=128, slot_count=1, move_count=1)
    expected = np.zeros((128, 2), np.uint8)
    expected[:100] = np.asarray(frontier)
    np.testing.assert_array_equal(np.asarray(one_window.parent_slots[0]), expected)
    assert int(one_window.parent_counts[0, 0]) == 100

    empty = gather_frontier_ring(
        _frontier_with_absolute_row_ids(1025), jnp.asarray([0], jnp.uint32),
        jnp.asarray([4], jnp.uint32), parents_per_slot=256,
        slot_count=1, move_count=1)
    assert not np.asarray(empty.parent_slots).any()
    assert not np.asarray(empty.parent_counts).any()
    assert int(empty.error[0, 0]) == 0


def test_aligned_frontier_ring_keeps_the_dynamic_slice_fast_path_values():
    from tpu_beam_search.beam_frontier_ring import gather_frontier_ring

    frontier = _frontier_with_absolute_row_ids(1024)
    result = gather_frontier_ring(
        frontier, jnp.asarray([1024], jnp.uint32), jnp.asarray([3], jnp.uint32),
        parents_per_slot=256, slot_count=1, move_count=1)
    np.testing.assert_array_equal(
        np.asarray(result.parent_slots[0]), np.asarray(frontier[768:1024]))


def test_k1m_geometry_gathers_full_and_partial_192_parent_tail_without_stale_rows():
    from tpu_beam_search.beam_frontier_ring import gather_frontier_ring

    rows = np.arange(262144, dtype=np.uint32)
    frontier = jnp.asarray(np.stack((
        rows & 0xFF,
        (rows >> 8) & 0xFF,
        (rows >> 16) & 0xFF,
        (rows >> 24) & 0xFF,
    ), axis=1).astype(np.uint8))
    cases = (
        # Saturated K=1M rank: capacity is not divisible by the 192-row ring.
        (262144, 1365, 262080, 64),
        # Observed depth-4 partial frontier from the K=1M configured run.
        (4448, 23, 4416, 32),
        (4447, 23, 4416, 31),
    )

    for frontier_count, ring_index, base, live in cases:
        result = gather_frontier_ring(
            frontier,
            jnp.asarray([frontier_count], jnp.uint32),
            jnp.asarray([ring_index], jnp.uint32),
            parents_per_slot=192,
            slot_count=1,
            move_count=30,
        )
        expected = np.zeros((192, 4), np.uint8)
        expected[:live] = np.asarray(frontier[base:base + live])
        np.testing.assert_array_equal(
            np.asarray(result.parent_slots[0]), expected)
        np.testing.assert_array_equal(
            np.asarray(result.parent_counts[:, 0]), [live])
        np.testing.assert_array_equal(
            np.asarray(result.parent_counts[:, 1:]), 0)
        np.testing.assert_array_equal(
            np.asarray(result.parent_bases), [[base, 0]])
        np.testing.assert_array_equal(
            np.asarray(result.payload_ring_base), [ring_index * 192 * 30])
        assert int(result.error[0, 0]) == 0


def test_frontier_window_preserves_single_ring_controls_and_all_parent_bytes():
    from tpu_beam_search.beam_frontier_ring import gather_frontier_ring, gather_frontier_window

    geometry = dict(parents_per_slot=128, slot_count=2, move_count=30)
    width = 2
    gather_window = jax.jit(lambda frontier, live, first, count: gather_frontier_window(
        frontier, live, first, count, width=width, **geometry))
    for capacity, cases in (
            (1025, ((289, 0, 2), (0, 2, 2), (1025, 3, 2), (1025, 4, 1),
                    (1026, 0, 2), (1025, 5, 2))),
            (1024, ((289, 0, 2), (1024, 3, 1))),
            (129, ((129, 0, 1),))):
        frontier = _frontier_with_absolute_row_ids(capacity)
        for live, first, count in cases:
            live = jnp.asarray([live], jnp.uint32)
            actual = gather_window(frontier, live, jnp.asarray([first], jnp.uint32),
                                   jnp.uint32(count))
            expected = tuple(gather_frontier_ring(
                frontier, live, jnp.asarray([first + min(offset, count - 1)], jnp.uint32),
                **geometry) for offset in range(width))
            for window_field, *ring_fields in zip(actual, *expected, strict=True):
                np.testing.assert_array_equal(window_field, np.stack(ring_fields))
