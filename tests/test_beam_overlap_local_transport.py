"""The experimental fused boundary must preserve append and wire semantics."""
import jax
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu


@pytest.mark.parametrize('ranks', [2, 4])
@pytest.mark.parametrize('dma_mode', ['on_wait', 'eager'])
def test_fused_append_and_transport_match_separate_calls(ranks, dma_mode, capsys):
    from tpu_beam_search.beam_collector_resident import pallas_collector_scatter_resident
    from tpu_beam_search.beam_overlap_local_transport import make_overlap_local_transport
    from tpu_beam_search.beam_remote_exchange_tiled import make_tiled_variable_exchange_call

    devices = jax.devices('cpu')
    if len(devices) < ranks:
        pytest.skip(f'set JAX_NUM_CPU_DEVICES={ranks} for the TPU interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:ranks]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    interpret = pltpu.InterpretParams(detect_races=True, dma_execution_mode=dma_mode)
    separate_exchange = make_tiled_variable_exchange_call(
        mesh, capacity=512, interpret=interpret, experimental_pipeline_tiles=True)
    fused_exchange = make_overlap_local_transport(mesh, capacity=512, interpret=interpret)

    def local(separate, *values):
        send, payload, neutral, a, b, grouped, control, counts, offsets = (
            jax.tree.map(lambda x: x[0], values))
        if separate:
            a, b, control, fatal = pallas_collector_scatter_resident(
                a, b, grouped, control, counts, offsets, interpret=interpret)
            snapshots, received = separate_exchange(send, payload, send, neutral)
        else:
            snapshots, received, a, b, control, fatal = fused_exchange(
                send, payload, neutral, a, b, grouped, control, counts, offsets)
        # The first two windows are temporary staging slots, not outputs.
        return jax.tree.map(lambda x: x[None], (snapshots[2:], received, a, b, control, fatal))

    def make_call(separate):
        def body(*values):
            return local(separate, *values)
        return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(part,) * 9,
                                     out_specs=(part,) * 6, check_vma=False))

    baseline, fused = make_call(True), make_call(False)
    payload = np.arange(ranks * (ranks - 1) * 8 * 512, dtype=np.uint32).reshape(
        ranks, ranks - 1, 8, 512)
    neutral = np.zeros((ranks, 8, 512), np.uint32)
    neutral[:, 6] = 0xffffffff
    a = np.arange(ranks * 2 * 8 * 256, dtype=np.uint32).reshape(ranks, 2, 8, 256) + 100
    b = a + np.uint32(100000)
    grouped = np.arange(ranks * 8 * 256, dtype=np.uint32).reshape(ranks, 8, 256) + 900000
    control = np.zeros((ranks, 2, 8, 128), np.uint32)
    control[:, 0, 2, 0] = 127
    control[:, 1, 1, 0] = 125
    control[:, 1, 4, 0] = 1
    control[:, 1, 6, 0] = 1
    counts = np.zeros((ranks, 1, 128), np.uint32)
    counts[:, 0, :2] = [2, 4]
    offsets = np.zeros_like(counts)
    offsets[:, 0, 1:3] = [2, 6]
    send = np.zeros((ranks, ranks - 1, 128), np.uint32)
    for rank in range(ranks):
        for epoch in range(ranks - 1):
            send[rank, epoch, 0] = (0, 1, 129, 257, 512)[(rank * 3 + epoch) % 5]

    for case in ('asymmetric', 'local_empty', 'delayed_rank', 'local_overflow'):
        local_control, local_counts, local_offsets = control.copy(), counts.copy(), offsets.copy()
        if case == 'local_empty':
            local_counts[0, 0, :2] = 0
            local_offsets[0, 0, :3] = 0
        if case == 'delayed_rank':
            local_counts[:, 0, :2] = 0
            local_offsets[:, 0, :3] = 0
            # Rank zero must process two source tiles while its peers reach
            # their receive waits and cannot yet reuse the same wire slots.
            local_counts[0, 0, :2] = [120, 16]
            local_offsets[0, 0, :3] = [0, 120, 136]
        if case == 'local_overflow':
            local_control[0, 0, 0, 0] = 256
            local_control[0, 0, 1, 0] = 256
            local_control[0, 0, 2, 0] = 0
        args = (send, payload, neutral, a, b, grouped, local_control, local_counts, local_offsets)
        expected = jax.device_get(baseline(*args))
        actual = jax.device_get(fused(*args))
        for x, y in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(x, y, err_msg=case)
        for rank in range(ranks):
            for epoch in range(ranks - 1):
                source = (rank - epoch - 1) % ranks
                amount = int(send[source, epoch, 0])
                np.testing.assert_array_equal(actual[0][rank, epoch, :, :amount],
                                              payload[source, epoch, :, :amount])
        if case == 'local_overflow':
            assert int(actual[-1][0, 0, 0]) == 1
            np.testing.assert_array_equal(actual[2][0], a[0])
            np.testing.assert_array_equal(actual[3][0], b[0])
    assert 'RACE DETECTED' not in capsys.readouterr().out


def test_fused_append_and_transport_lowers_for_four_abstract_v5e():
    import jax.numpy as jnp
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_overlap_local_transport import make_overlap_local_transport

    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    with jax.sharding.use_abstract_mesh(mesh):
        exchange = make_overlap_local_transport(mesh, capacity=512)

        def local(*args):
            result = exchange(*jax.tree.map(lambda x: x[0], args))
            return jax.tree.map(lambda x: x[None], result)

        mapped = jax.shard_map(local, mesh=mesh, in_specs=(part,) * 9,
                               out_specs=(part,) * 6, check_vma=False)
        shapes = ((4, 3, 128), (4, 3, 8, 512), (4, 8, 512), (4, 2, 8, 256),
                  (4, 2, 8, 256), (4, 8, 256), (4, 2, 8, 128), (4, 1, 128), (4, 1, 128))
        args = tuple(jax.ShapeDtypeStruct(shape, jnp.uint32, sharding=NamedSharding(mesh, part))
                     for shape in shapes)
        ir = jax.jit(mapped).trace(*args).lower(lowering_platforms=('tpu',)).as_text()
    assert 'beam_overlap_local_append_with_peer_dma' in ir
