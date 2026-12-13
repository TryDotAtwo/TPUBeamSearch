"""Tiled ring wire packing must preserve peer order and bounded reads."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def wire_inputs(capacity, rank):
    world = 4
    remote = np.arange(8 * capacity, dtype=np.uint32).reshape(8, capacity) + 100
    counts = np.zeros((1, 128), np.uint32)
    offsets = np.zeros_like(counts)
    amounts = ([0, 3, 60, 65] if capacity == 128 else
               [0, 127, 2, capacity - 129])
    # Rotate which rank owns the empty local interval.
    amounts = np.roll(amounts, rank)
    cursor = 0
    for peer in range(world):
        offsets[0, peer] = cursor
        counts[0, peer] = amounts[peer]
        cursor += int(amounts[peer])
    offsets[0, world] = cursor
    return remote, counts, offsets


@pytest.mark.parametrize('capacity,rank', [(128, 0), (256, 0), (512, 2)])
def test_wire_tiles_preserve_unaligned_peer_intervals(capacity, rank):
    from tpu_beam_search.beam_stream3_wire_tiled import pallas_stream3_wire_slots_tiled

    remote, counts, offsets = wire_inputs(capacity, rank)
    slots, actual_counts = pallas_stream3_wire_slots_tiled(
        *(jnp.asarray(x) for x in (remote, counts, offsets)),
        local_rank=rank, world_size=4, interpret=True)
    slots, actual_counts = np.asarray(slots), np.asarray(actual_counts)
    assert slots.shape == (3, 8, capacity)
    assert actual_counts.shape == (3, 128)
    for epoch in range(3):
        peer = (rank + epoch + 1) % 4
        amount = int(counts[0, peer])
        start = int(offsets[0, peer])
        neutral = np.zeros((8, capacity), np.uint32)
        neutral[6] = 0xffffffff
        neutral[:, :amount] = remote[:, start:start + amount]
        np.testing.assert_array_equal(slots[epoch], neutral)
        assert actual_counts[epoch, 0] == amount
        assert not actual_counts[epoch, 1:].any()


def test_wire_clamps_invalid_offset_for_speculative_reads():
    from tpu_beam_search.beam_stream3 import pallas_stream3_send_error
    from tpu_beam_search.beam_stream3_wire_tiled import pallas_stream3_wire_slots_tiled

    remote, counts, offsets = wire_inputs(256, 0)
    offsets[0, 1] = np.uint32(0xffffffff)
    slots, actual_counts = pallas_stream3_wire_slots_tiled(
        *(jnp.asarray(x) for x in (remote, counts, offsets)),
        local_rank=0, world_size=4, interpret=True)
    error = pallas_stream3_send_error(jnp.asarray(counts), jnp.asarray(offsets),
        local_rank=0, world_size=4, capacity=256, interpret=True)
    assert int(error[0, 0]) == 1
    assert int(actual_counts[0, 0]) == int(counts[0, 1])
    np.testing.assert_array_equal(np.asarray(slots)[0, :, 0], remote[:, -1])


def test_wire_tiles_abstractly_lower_for_v5e():
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_stream3_wire_tiled import pallas_stream3_wire_slots_tiled

    mesh = AbstractMesh((1,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    sharding = NamedSharding(mesh, PartitionSpec())
    shapes = ((8, 512), (1, 128), (1, 128))
    arguments = tuple(jax.ShapeDtypeStruct(shape, jnp.uint32, sharding=sharding) for shape in shapes)
    with jax.sharding.use_abstract_mesh(mesh):
        fn = jax.jit(lambda *args: pallas_stream3_wire_slots_tiled(
            *args, local_rank=0, world_size=4))
        ir = fn.trace(*arguments).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir and 'beam_stream3_wire_slots_tiled' in ir
