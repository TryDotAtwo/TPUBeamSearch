from types import SimpleNamespace
import numpy as np
import jax.numpy as jnp
import pytest
import jax


@pytest.mark.parametrize('failed',[False,True])
def test_response_chunk_transports_bytes_or_preserves_preparation_failure(failed):
    from tpu_beam_search.beam_final_response_chunk import make_final_response_chunk_call
    from tpu_beam_search.beam_final_response_routing import pallas_prepare_final_response_exchange
    wire=(np.arange(256*128,dtype=np.uint32).reshape(256,128)//7).astype(np.uint8)
    requests=np.zeros((4,256),np.uint32)
    control=np.zeros((2,128),np.uint32)
    control[0,0]=129
    validation=np.zeros((2,128),np.uint32)
    validation[0,0]=int(failed)
    grouped,intervals,error=pallas_prepare_final_response_exchange(
        *map(jnp.asarray,(wire,requests,control,validation)),world_size=1,interpret=True)
    call=make_final_response_chunk_call(SimpleNamespace(size=1),wire_width=128,interpret=True)
    for epoch,length in ((0,128),(1,1),(2,0)):
        received,status=map(np.asarray,call(grouped,intervals,error,jnp.array([epoch],jnp.uint32)))
        expected=np.zeros((128,128),np.uint8)
        if not failed:
            expected[:length]=wire[epoch*128:epoch*128+length]
        np.testing.assert_array_equal(received,expected)
        assert status[0,0]==(0 if failed else length)
        assert status[1,0]==int(failed)


def test_response_epoch_eight_rank_abi_traces_without_host_readback():
    from tpu_beam_search.beam_final_response_chunk import make_final_response_chunk_call
    call=make_final_response_chunk_call(SimpleNamespace(size=8),wire_width=128)
    trace=jax.make_jaxpr(call,axis_env=[('core',8)])(
        jax.ShapeDtypeStruct((35,1024),jnp.uint32),
        jax.ShapeDtypeStruct((3,128),jnp.uint32),
        jax.ShapeDtypeStruct((1,128),jnp.uint32),
        jax.ShapeDtypeStruct((1,),jnp.uint32))
    assert [(x.shape,x.dtype) for x in trace.out_avals]==[
        ((1024,128),jnp.dtype('uint8')),((2,128),jnp.dtype('uint32'))]


def test_response_chunk_preserves_shuffled_129_records_across_epochs():
    from tpu_beam_search.beam_final_response_chunk import make_final_response_chunk_call
    from tpu_beam_search.beam_final_response_routing import pallas_prepare_final_response_exchange
    rows = (np.arange(256*128,dtype=np.uint32).reshape(256,128)//7).astype(np.uint8)
    requests = np.zeros((4,256),np.uint32)
    control = np.zeros((2,128),np.uint32)
    control[0,0] = 129
    order = np.random.default_rng(4200).permutation(129)
    rows[:129] = rows[:129][order]
    grouped,intervals,error = pallas_prepare_final_response_exchange(
        jnp.asarray(rows),jnp.asarray(requests),jnp.asarray(control),
        jnp.zeros((2,128),jnp.uint32),world_size=1,interpret=True)
    call = make_final_response_chunk_call(SimpleNamespace(size=1),wire_width=128,interpret=True)
    for epoch,length in ((0,128),(1,1),(2,0)):
        got,status = map(np.asarray,call(grouped,intervals,error,jnp.array([epoch],jnp.uint32)))
        expected = np.zeros((128,128),np.uint8)
        expected[:length] = rows[epoch*128:epoch*128+length]
        np.testing.assert_array_equal(got,expected)
        assert status[0,0] == length


def test_response_chunk_routes_4096_style_multi_tile_prefix():
    from tpu_beam_search.beam_final_response_chunk import make_final_response_chunk_call
    from tpu_beam_search.beam_final_response_routing import pallas_prepare_final_response_exchange

    wire = (np.arange(512 * 128, dtype=np.uint32).reshape(512, 128) // 5).astype(np.uint8)
    requests = np.zeros((4, 512), np.uint32)
    control = np.zeros((2, 128), np.uint32)
    control[0, 0] = 300
    grouped, intervals, error = pallas_prepare_final_response_exchange(
        *map(jnp.asarray, (wire, requests, control, np.zeros_like(control))),
        world_size=1, interpret=True)
    call = make_final_response_chunk_call(
        SimpleNamespace(size=1), wire_width=128, chunk_width=256, interpret=True)
    for epoch, length in ((0, 256), (1, 44), (2, 0)):
        got, status = map(np.asarray, call(
            grouped, intervals, error, jnp.asarray([epoch], jnp.uint32)))
        expected = np.zeros((256, 128), np.uint8)
        expected[:length] = wire[epoch * 256:epoch * 256 + length]
        np.testing.assert_array_equal(got, expected)
        assert status[0, 0] == length and not status[1].any()


def test_variable_response_tiles_preserve_eight_rank_bytes_and_common_failure():
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from benchmarks.beam_response_isolation_probe import (
        RESPONSE_CHUNK, RESPONSE_RANKS, expected_response_chunk, response_chunk_fixture,
    )
    from tpu_beam_search.beam_final_response_chunk import make_final_response_chunk_call

    devices = jax.devices('cpu')[:RESPONSE_RANKS]
    if len(devices) != RESPONSE_RANKS:
        pytest.skip('requires eight CPU devices for interpreted TPU DMA')
    mesh = Mesh(np.asarray(devices), ('core',))
    grouped, intervals, amounts = response_chunk_fixture()
    error = np.zeros((RESPONSE_RANKS, 1, 128), np.uint32)

    call = make_final_response_chunk_call(
        mesh, wire_width=128, chunk_width=RESPONSE_CHUNK, variable_tiles=True,
        interpret=pltpu.InterpretParams(detect_races=True, dma_execution_mode='eager'))

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P('core'), P('core'), P('core'), P()),
                   out_specs=(P('core'), P('core')), check_vma=False)
    def run(payload, ranges, failed, epoch):
        wire, status = call(payload[0], ranges[0], failed[0], epoch)
        return wire[None], status[None]

    for epoch, fail in ((0, False), (1, False), (0, True)):
        error[4, 0, 0] = fail
        got_wire, got_status = run(grouped, intervals, error, np.array([epoch], np.uint32))
        expected_wire, expected_status = expected_response_chunk(grouped, intervals, amounts, epoch, fail)
        np.testing.assert_array_equal(got_wire, expected_wire)
        np.testing.assert_array_equal(got_status, expected_status)
