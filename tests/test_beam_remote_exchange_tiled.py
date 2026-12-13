"""Variable-size TPU exchange must retain peer counts and neutral tails."""

import jax
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu


def test_two_rank_tiled_exchange_handles_asymmetric_counts_and_zero_peer(capsys):
    from tpu_beam_search.beam_remote_exchange_tiled import make_tiled_variable_exchange_call

    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    exchange = make_tiled_variable_exchange_call(mesh, capacity=512,
        interpret=pltpu.InterpretParams(detect_races=True))

    def local(*args):
        return jax.tree.map(lambda x: x[None], exchange(*jax.tree.map(lambda x: x[0], args)))

    call = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(part,) * 4, out_specs=(part, part), check_vma=False))
    payload = np.arange(2 * 8 * 512, dtype=np.uint32).reshape(2, 1, 8, 512)
    neutral = np.zeros((2, 8, 512), np.uint32)
    neutral[:, 6] = 0xffffffff

    def run(send_counts):
        counts = np.zeros((2, 1, 128), np.uint32)
        counts[:, 0, 0] = send_counts
        return jax.device_get(call(counts, payload, counts, neutral))

    for sent in ([129, 1], [0, 257]):
        snapshots, received = run(sent)
        np.testing.assert_array_equal(received[:, 0, 0], sent[::-1])
        for rank in range(2):
            count = sent[1 - rank]
            np.testing.assert_array_equal(snapshots[rank, 2, :, :count],
                                          payload[1 - rank, 0, :, :count])
            # The last partially transferred tile is allowed to contain padded
            # sender bytes. Complete tiles after it must be neutral.
            neutral_from = ((count + 127) // 128) * 128
            np.testing.assert_array_equal(snapshots[rank, 2, :, neutral_from:],
                                          neutral[rank, :, neutral_from:])
    assert 'RACE DETECTED' not in capsys.readouterr().out


@pytest.mark.parametrize('mode', ['whole', 'tiled', 'pipelined'])
def test_four_rank_tiled_exchange_reuses_slots_across_three_peer_epochs(mode, capsys):
    from tpu_beam_search.beam_remote_exchange_tiled import make_tiled_variable_exchange_call
    from tpu_beam_search.beam_remote_exchange import make_variable_exchange_call

    devices = jax.devices('cpu')
    if len(devices) < 4:
        pytest.skip('set JAX_NUM_CPU_DEVICES=4 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:4]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    tiled = mode != 'whole'
    factory = make_tiled_variable_exchange_call if tiled else make_variable_exchange_call
    exchange = factory(mesh, capacity=512,
        interpret=pltpu.InterpretParams(detect_races=True),
        **({'experimental_pipeline_tiles': True} if mode == 'pipelined' else {}))

    def local(*args):
        return jax.tree.map(lambda x: x[None], exchange(*jax.tree.map(lambda x: x[0], args)))

    call = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(part,) * 4, out_specs=(part, part), check_vma=False))
    counts = np.zeros((4, 3, 128), np.uint32)
    payload = np.arange(4 * 3 * 8 * 512, dtype=np.uint32).reshape(4, 3, 8, 512)
    neutral = np.zeros((4, 8, 512), np.uint32)
    neutral[:, 6] = 0xffffffff
    cases = [np.array([[0, 129, 512], [1, 257, 0], [128, 0, 511], [257, 1, 129]], np.uint32),
             np.zeros((4, 3), np.uint32), np.full((4, 3), 512, np.uint32)]
    rng = np.random.default_rng(117)
    edge_counts = np.array([0, 1, 127, 128, 129, 255, 256, 257, 511, 512], np.uint32)
    cases.extend(rng.choice(edge_counts, (4, 3)) for _ in range(5))
    for sent in cases:
        counts[:, :, 0] = sent
        snapshots, received = jax.device_get(call(counts, payload, counts, neutral))
        for rank in range(4):
            for epoch in range(3):
                source = (rank - epoch - 1) % 4
                count = int(sent[source, epoch])
                assert int(received[rank, epoch, 0]) == count
                np.testing.assert_array_equal(snapshots[rank, 2 + epoch, :, :count],
                                              payload[source, epoch, :, :count],
                                              err_msg=f'rank={rank}, epoch={epoch}, source={source}, count={count}')
                if tiled or not count:
                    neutral_from = ((count + 127) // 128) * 128
                    np.testing.assert_array_equal(snapshots[rank, 2 + epoch, :, neutral_from:],
                                                  neutral[rank, :, neutral_from:])
    assert 'RACE DETECTED' not in capsys.readouterr().out


@pytest.mark.parametrize('pipeline', [False, True])
def test_tiled_exchange_lowers_for_four_abstract_v5e(pipeline):
    import jax.numpy as jnp
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_remote_exchange_tiled import make_tiled_variable_exchange_call

    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    with jax.sharding.use_abstract_mesh(mesh):
        exchange = make_tiled_variable_exchange_call(
            mesh, capacity=512, experimental_pipeline_tiles=pipeline)

        def local(*args):
            return jax.tree.map(lambda x: x[None], exchange(*jax.tree.map(lambda x: x[0], args)))

        mapped = jax.shard_map(local, mesh=mesh, in_specs=(part,) * 4,
                               out_specs=(part, part), check_vma=False)
        shapes = ((4, 3, 128), (4, 3, 8, 512), (4, 3, 128), (4, 8, 512))
        args = tuple(jax.ShapeDtypeStruct(shape, jnp.uint32, sharding=NamedSharding(mesh, part))
                     for shape in shapes)
        ir = jax.jit(mapped).trace(*args).lower(lowering_platforms=('tpu',)).as_text()
    assert 'beam_stream3_tiled_variable_count_exchange' in ir
