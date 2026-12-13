import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_candidate_ring import (
    assemble_candidate_ring,
    pallas_candidate_ring_validity,
)
from tpu_beam_search.beam_external_sort import pallas_external_stream3
from tpu_beam_search.beam_stream2_batch import Stream2Batch


def _slot_counts(values):
    result = np.zeros((len(values), 128), np.uint32)
    result[:, 0] = values
    return result


def _stream2_batch(slot, count):
    words = np.zeros((8, 128), np.uint32)
    words[0] = np.arange(128, dtype=np.uint32) + 1000 * slot
    words[4] = np.arange(128, dtype=np.uint32) + 100 * slot
    words[6] = 5
    words[7] = np.arange(128, dtype=np.uint32) % 2
    payload = np.arange(128, dtype=np.uint32) + 128 * slot
    error = np.zeros((2, 128), np.uint32)
    error[1, 0] = np.uint32(0xFFFFFFFF)
    return Stream2Batch(
        jnp.asarray(words),
        jnp.asarray(payload[None]),
        jnp.asarray([count], jnp.uint32),
        jnp.asarray(error),
        jnp.zeros((1, 128), jnp.uint32),
        jnp.zeros((4, 128), jnp.uint32),
        jnp.zeros((1, 128), jnp.uint32),
    )


def test_ring_validity_masks_each_slot_prefix_and_counts_partial_final_slot():
    slot_counts = jnp.asarray(_slot_counts([2, 0, 3]))

    valid, count, error = pallas_candidate_ring_validity(
        slot_counts,
        slot_candidate_capacity=128,
        move_count=2,
        candidate_capacity=512,
        interpret=True,
    )

    expected = np.zeros((1, 512), np.uint32)
    expected[0, :4] = 1
    expected[0, 256:262] = 1
    np.testing.assert_array_equal(np.asarray(valid), expected)
    assert int(count[0, 0]) == 10
    assert int(error[0, 0]) == 0


def test_ring_s3_uses_one_global_dedup_and_ignores_inactive_slots_at_max_threshold():
    slot_counts = jnp.asarray(_slot_counts([2, 0, 3]))
    valid, count, error = pallas_candidate_ring_validity(
        slot_counts,
        slot_candidate_capacity=128,
        move_count=2,
        candidate_capacity=512,
        interpret=True,
    )
    assert int(error[0, 0]) == 0

    words = np.zeros((8, 512), np.uint32)
    words[0] = np.arange(512, dtype=np.uint32) + 100
    words[4] = np.arange(512, dtype=np.uint32)
    words[3] = np.uint32(0x80000000)
    words[6] = 5
    # A live duplicate arrives in a later slot with a better key. An inactive
    # candidate in the first slot has an even better key and must be ignored.
    words[0, [0, 4, 256]] = 77
    words[1, [0, 4, 256]] = 31
    words[6, 0] = 7
    words[6, 4] = 0
    words[6, 256] = 3
    payload = np.arange(512, dtype=np.uint32)[None]

    local, remote, local_count, send_count, send_offset = pallas_external_stream3(
        jnp.asarray(words),
        jnp.asarray(payload),
        jnp.asarray([512], jnp.uint32),
        jnp.asarray([0xFFFFFFFF], jnp.uint32),
        local_rank=0,
        world_size=1,
        valid_mask=valid,
        interpret=True,
    )

    assert int(count[0, 0]) == 10
    assert int(local_count[0, 0]) == 9
    assert int(send_count[0, 0]) == 0
    assert int(send_offset[0, 0]) == 0
    survivors = np.asarray(local)[:, :9]
    duplicate = np.flatnonzero(survivors[0] == 77)
    assert duplicate.shape == (1,)
    assert int(survivors[4, duplicate[0]]) == 256
    assert int(survivors[6, duplicate[0]]) == 3
    assert np.all(np.asarray(remote)[6] == 0xFFFFFFFF)


@pytest.mark.parametrize(
    "values, corrupt_lane, first_error",
    [([65, 0], False, 0), ([1, 0], True, 128 + 7)],
)
def test_ring_validity_fails_closed_on_slot_overflow_or_malformed_count_control(
    values, corrupt_lane, first_error
):
    raw = _slot_counts(values)
    if corrupt_lane:
        raw[1, 7] = 1

    valid, count, error = pallas_candidate_ring_validity(
        jnp.asarray(raw),
        slot_candidate_capacity=128,
        move_count=2,
        candidate_capacity=256,
        interpret=True,
    )

    expected_error = np.zeros((2, 128), dtype=np.uint32)
    expected_error[:, 0] = [1, first_error]
    np.testing.assert_array_equal(error, expected_error)
    assert not np.any(np.asarray(count))
    assert not np.any(np.asarray(valid))


def test_ring_validity_rejects_unrepresentable_static_geometry():
    slot_counts = jnp.asarray(_slot_counts([1, 1]))
    with pytest.raises(ValueError, match="candidate capacity"):
        pallas_candidate_ring_validity(
            slot_counts,
            slot_candidate_capacity=128,
            move_count=2,
            candidate_capacity=128,
            interpret=True,
        )


def test_ring_assembly_preserves_slot_order_payloads_and_single_s3_scan_count():
    ring = assemble_candidate_ring(
        (_stream2_batch(0, 4), _stream2_batch(1, 6)),
        jnp.asarray(_slot_counts([2, 3])),
        slot_candidate_capacity=128,
        move_count=2,
        candidate_capacity=256,
        interpret=True,
    )

    assert ring.batch.words.shape == (8, 256)
    assert int(ring.batch.count[0]) == 256
    assert int(ring.live_count[0, 0]) == 10
    assert int(ring.error[0, 0]) == 0
    valid = np.asarray(ring.valid_mask)[0]
    np.testing.assert_array_equal(np.flatnonzero(valid), list(range(4)) + list(range(128, 134)))
    np.testing.assert_array_equal(np.asarray(ring.batch.payload)[0, :4], np.arange(4, dtype=np.uint32))
    np.testing.assert_array_equal(np.asarray(ring.batch.payload)[0, 128:134], np.arange(128, 134, dtype=np.uint32))


def test_ring_assembly_rejects_s2_count_mismatch_before_s3():
    ring = assemble_candidate_ring(
        (_stream2_batch(0, 5), _stream2_batch(1, 6)),
        jnp.asarray(_slot_counts([2, 3])),
        slot_candidate_capacity=128,
        move_count=2,
        candidate_capacity=256,
        interpret=True,
    )

    assert int(ring.error[0, 0]) != 0
    assert int(ring.batch.count[0]) == 256
    assert not np.asarray(ring.valid_mask).any()


def test_ring_assembly_masks_solved_flags_from_inactive_slot_tails():
    first = _stream2_batch(0, 4)._replace(
        found=jnp.zeros((1,128),jnp.uint32).at[0,2].set(1).at[0,10].set(1))
    ring = assemble_candidate_ring(
        (first,_stream2_batch(1,6)),
        jnp.asarray(_slot_counts([2,3])),
        slot_candidate_capacity=128,
        move_count=2,
        candidate_capacity=256,
        interpret=True,
    )

    assert int(ring.error[0,0]) == 0
    assert int(ring.batch.found[0,2]) == 1
    assert int(ring.batch.found[0,10]) == 0
