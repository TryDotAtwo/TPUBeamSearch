import numpy as np
import jax.numpy as jnp
import pytest


@pytest.mark.parametrize('count',[0,1])
@pytest.mark.parametrize('error',[0,7,0xffffffff])
def test_upstream_error_survives_empty_chunk_and_blocks_nonempty_chunk(count,error):
    from tpu_beam_search.beam_final_chunk import pallas_pack_final_chunk
    intervals=np.zeros((3,128),np.uint32)
    intervals[1,0]=count
    prior=np.zeros((1,128),np.uint32)
    prior[0,0]=error
    wire,control=map(np.asarray,pallas_pack_final_chunk(
        jnp.ones((4,128),jnp.uint32),jnp.asarray(intervals),
        jnp.array([0],jnp.uint32),world_size=2,prior_error=jnp.asarray(prior),interpret=True))
    expected=np.zeros((2,4,128),np.uint32)
    expected_control=np.zeros((2,2,128),np.uint32)
    if error:
        expected_control[:,1,0]=1
    elif count:
        expected[0,:,0]=1
        expected_control[0,0,0]=1
    np.testing.assert_array_equal(wire,expected)
    np.testing.assert_array_equal(control,expected_control)


@pytest.mark.parametrize('chunk',[0,1,2,0xffffffff])
def test_chunk_preserves_unaligned_ranges_and_zero_tail(chunk):
    from tpu_beam_search.beam_final_chunk import pallas_pack_final_chunk
    payload=np.arange(4*384,dtype=np.uint32).reshape(4,384)
    intervals=np.zeros((3,128),np.uint32)
    intervals[0,:4]=[0,1,130,384]
    intervals[1,:4]=[1,129,254,0]
    wire,control=map(np.asarray,pallas_pack_final_chunk(jnp.asarray(payload),jnp.asarray(intervals),
        jnp.array([chunk],jnp.uint32),world_size=4,interpret=True))
    for rank in range(4):
        start,count=map(int,intervals[:2,rank])
        offset=min(chunk*128,count)
        length=min(128,count-offset)
        expected=np.zeros((4,128),np.uint32)
        expected[:,:length]=payload[:,start+offset:start+offset+length]
        np.testing.assert_array_equal(wire[rank],expected)
        assert control[rank,0,0]==length
        assert not control[rank,1].any()


@pytest.mark.parametrize('indexed', [False, True])
def test_pack_final_chunk_supports_multi_tile_width(indexed):
    from tpu_beam_search.beam_final_chunk import IndexedFinalPayload, pallas_pack_final_chunk

    payload = np.arange(4 * 512, dtype=np.uint32).reshape(4,512)
    intervals = np.zeros((3,128),np.uint32)
    intervals[0,:4] = [3,127,200,400]
    intervals[1,:4] = [300,260,312,112]
    grouped = jnp.asarray(payload)
    if indexed:
        order = np.random.default_rng(721).permutation(payload.shape[1])
        grouped = IndexedFinalPayload(jnp.asarray(payload[:, order]),
                                      jnp.asarray(np.argsort(order)[None], jnp.uint32))
    received = [[] for _ in range(4)]
    for chunk in range(3):
        wire,control = map(np.asarray,pallas_pack_final_chunk(
            grouped,jnp.asarray(intervals),
            jnp.asarray([chunk],jnp.uint32),world_size=4,
            chunk_width=256,interpret=True))
        assert wire.shape == (4,4,256)
        for rank in range(4):
            start,count = map(int,intervals[:2,rank])
            offset = min(chunk * 256,count)
            length = min(256,max(0,count-offset))
            expected = np.zeros((4,256),np.uint32)
            expected[:,:length] = payload[:,start+offset:start+offset+length]
            np.testing.assert_array_equal(wire[rank],expected)
            assert int(control[rank,0,0]) == length
            assert not control[rank,1].any()
            received[rank].append(wire[rank,:,:length])
    for rank in range(4):
        expected = payload[:,int(intervals[0,rank]):
                           int(intervals[0,rank]+intervals[1,rank])]
        np.testing.assert_array_equal(np.concatenate(received[rank],axis=1),expected)


@pytest.mark.parametrize('bad', ['bounds','rank','ordinal'])
def test_bad_interval_blocks_all_payload_reads(bad):
    from tpu_beam_search.beam_final_chunk import IndexedFinalPayload, pallas_pack_final_chunk
    intervals=np.zeros((3,128),np.uint32)
    intervals[1,0]=1
    payload=jnp.ones((4,128),jnp.uint32)
    if bad=='bounds':
        intervals[0,1],intervals[1,1]=0xffffffff,2
    elif bad=='rank':
        intervals[2,0]=1
    else:
        intervals[0,1],intervals[1,1]=1,1
        ordinals=jnp.arange(128,dtype=jnp.uint32)[None,:].at[0,1].set(128)
        payload=IndexedFinalPayload(payload,ordinals)
    wire,control=map(np.asarray,pallas_pack_final_chunk(payload,jnp.asarray(intervals),
        jnp.array([0],jnp.uint32),world_size=2,interpret=True))
    assert not wire.any()
    assert not control[:,0].any()
    np.testing.assert_array_equal(control[:,1,0],[1,1])


@pytest.mark.parametrize('bad_route', [False, True])
def test_group_intervals_and_chunks_preserve_every_valid_record(bad_route):
    from types import SimpleNamespace
    from tpu_beam_search.beam_final_delivery_exchange import pallas_prepare_delivery_exchange
    from tpu_beam_search.beam_final_chunk import pallas_pack_final_chunk
    payload=np.arange(4*256,dtype=np.uint32).reshape(4,256)
    ranks=np.full((1,256),2,np.uint32)
    ranks[0,::17]=0
    ranks[0,0]=0xffffffff
    valid=np.full((1,256),7,np.uint32)
    valid[0,::31]=0
    if bad_route:
        ranks[0,129]=0xffffffff
    plan=SimpleNamespace(requests=jnp.asarray(payload),sources=jnp.asarray(ranks),
        valid=jnp.asarray(valid),history=None,error=jnp.zeros((1,128),jnp.uint32))
    grouped,intervals,_,_,error=pallas_prepare_delivery_exchange(
        plan,world_size=3,interpret=True)
    expected=[payload[:,(valid[0]!=0)&(ranks[0]==rank)] for rank in range(3)]
    counts=np.array([row.shape[1] for row in expected])
    np.testing.assert_array_equal(intervals[:2,:3],[counts.cumsum()-counts,counts])
    np.testing.assert_array_equal(intervals[:2,3:],0)
    assert int(intervals[2,0]) == int(bad_route)
    assert int(error[0,0]) == int(bad_route)
    received=[[] for _ in range(3)]
    for index in range(3):
        wire,control=map(np.asarray,pallas_pack_final_chunk(grouped,intervals,
            jnp.array([index],jnp.uint32),world_size=3,prior_error=error,interpret=True))
        np.testing.assert_array_equal(control[:,1,0],int(bad_route))
        for rank in range(3):
            assert not wire[rank,:,int(control[rank,0,0]):].any()
            received[rank].append(wire[rank,:,:int(control[rank,0,0])])
    for rank in range(3):
        accepted=expected[rank][:,:0] if bad_route else expected[rank]
        np.testing.assert_array_equal(np.concatenate(received[rank],axis=1),accepted)


def test_cross_tile_dma_with_interpreter_race_detection():
    from jax.experimental.pallas import tpu as pltpu
    from tpu_beam_search.beam_final_chunk import pallas_pack_final_chunk
    payload=np.arange(4*256,dtype=np.uint32).reshape(4,256)
    intervals=np.zeros((3,128),np.uint32)
    intervals[0,0],intervals[1,0]=127,2
    wire,control=map(np.asarray,pallas_pack_final_chunk(jnp.asarray(payload),jnp.asarray(intervals),
        jnp.array([0],jnp.uint32),world_size=1,
        interpret=pltpu.InterpretParams(detect_races=True)))
    np.testing.assert_array_equal(wire[0,:,:2],payload[:,127:129])
    assert not wire[0,:,2:].any()
    assert control[0,0,0]==2
def test_split_take_uses_two_128_lanes_for_unaligned_positions():
    import jax.numpy as jnp
    from tpu_beam_search.beam_final_chunk import _split_take
    values=jnp.arange(256,dtype=jnp.uint32)[None,:]
    got=_split_take(values[:,:128],values[:,128:],jnp.arange(128,dtype=jnp.int32)+127)
    want=jnp.arange(127,255,dtype=jnp.uint32)[None,:]
    assert jnp.array_equal(got,want)


def test_split_take_preserves_plane_axis_for_tpu_supported_gather():
    from tpu_beam_search.beam_final_chunk import _split_take
    values = jnp.arange(2 * 256, dtype=jnp.uint32).reshape(2, 256)
    positions = jnp.arange(128, dtype=jnp.int32) + 127
    got = _split_take(values[:, :128], values[:, 128:], positions)
    want = values[:, 127:255]
    np.testing.assert_array_equal(got, want)


def test_split_take_accepts_separately_loaded_vmem_halves():
    from tpu_beam_search.beam_final_chunk import _split_take
    values = jnp.arange(2 * 256, dtype=jnp.uint32).reshape(2, 256)
    positions = jnp.arange(128, dtype=jnp.int32) + 127
    got = _split_take(values[:, :128], values[:, 128:], positions)
    np.testing.assert_array_equal(got, values[:, 127:255])
