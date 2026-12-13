from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_eight_rank_final_depth_traces_selection_and_both_streams():
    from tpu_beam_search.beam_final_depth import make_final_depth_call
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    u32=lambda shape:jax.ShapeDtypeStruct(shape,jnp.uint32)
    state=FinalMaterializationState(jax.ShapeDtypeStruct((128,160),jnp.uint8),
        u32((1,5,128)),u32((1,128)),u32((2,128)),u32((1,128)),
        u32((2,128)),u32((1,128)))
    call=make_final_depth_call(SimpleNamespace(size=8),state_len=150,move_count=30)
    trace=jax.make_jaxpr(call,axis_env=[('core',8)])(
        u32((1,8,128)),u32((1,8,128)),u32((1,8,128)),
        u32((1,)),u32((2,128)),u32((1,128)),
        jax.ShapeDtypeStruct((128,256),jnp.uint8),
        jax.ShapeDtypeStruct((30,256),jnp.int32),state)
    assert [value.shape for value in trace.out_avals]==[
        (128,160),(1,5,128),(1,128),(2,128),(1,128),(2,128),(1,128),
        (8,),(2,128),(2,128),(1,128),(1,128),(1,128),(1,128),(1,)]


def test_final_depth_exposes_stream_round_entrypoint():
    from tpu_beam_search.beam_final_depth import make_final_depth_call
    call=make_final_depth_call(SimpleNamespace(size=1),state_len=8,move_count=1,
                               interpret=True)
    assert callable(call.from_stream_round)


def test_rank_local_array_extracts_its_device_shard_without_mesh_replication():
    import pytest
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search.beam_final_depth import _rank_local_array

    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("requires four local devices to exercise a rank-sharded slice")
    devices = tuple(devices[:4])
    mesh = Mesh(np.asarray(devices, dtype=object), ("core",))
    value = jax.device_put(
        np.arange(4 * 3, dtype=np.uint32).reshape(4, 3),
        NamedSharding(mesh, P("core", None)),
    )

    for rank, device in enumerate(devices):
        local = _rank_local_array(value, mesh, rank)
        shards = local.addressable_shards
        assert len(shards) == 1
        assert shards[0].device == device
        np.testing.assert_array_equal(np.asarray(local), [rank * 3, rank * 3 + 1, rank * 3 + 2])


def test_one_rank_frozen_final_depth_selects_and_materializes_in_physical_order():
    from tpu_beam_search.beam_final_depth import make_final_depth_call
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import (
        PublishedBeamDepth,commit_final_epoch_states)
    from tpu_beam_search.beam_history import HistoryEntry,RankHistoryStore
    a=np.zeros((1,8,128),np.uint32)
    b=np.zeros_like(a)
    a[:,6],b[:,6]=0xffffffff,0xffffffff
    a[0,6,0]=b[0,6,0]=5
    # Distinct state hashes must survive the logical A/B union.
    a[0,0,0]=11
    b[0,0,0]=22
    a[0,4,0],b[0,4,0]=1,0
    controls=np.zeros((1,8,128),np.uint32)
    controls[0,:2,0]=1
    parents=np.zeros((2,256),np.uint8)
    parents[:,:3]=[[1,2,3],[4,5,6]]
    generators=np.arange(256,dtype=np.int32)[None,:]
    zero=jnp.zeros((1,128),jnp.uint32)
    state=FinalMaterializationState(jnp.zeros((128,160),jnp.uint8),
        jnp.zeros((1,5,128),jnp.uint32),zero,jnp.zeros((2,128),jnp.uint32),
        zero,jnp.zeros((2,128),jnp.uint32),zero)
    beam=jnp.zeros((2,128),jnp.uint32).at[0,0].set(2)
    stream_state=SimpleNamespace(a=jnp.asarray(a),b=jnp.asarray(b),
        controls=jnp.asarray(controls),
        threshold_a=jnp.zeros((2,128),jnp.uint32).at[0,0].set(5).at[1,0].set(1),
        threshold_b=jnp.zeros((2,128),jnp.uint32),
        threshold_active=jnp.zeros((1,128),jnp.uint32))
    flush_calls=[]
    def flush_final_threshold(actual_state,actual_beam):
        flush_calls.append(actual_state)
        np.testing.assert_array_equal(np.asarray(actual_beam),np.asarray(beam))
        return actual_state,zero
    stream_round=SimpleNamespace(flush_final_threshold=flush_final_threshold)
    (result,target_counts,keep,_,response_error,history_error,_,_,
     exact_threshold,prior_error,flush_error)=(
        make_final_depth_call(SimpleNamespace(size=1),state_len=150,
                              move_count=1,interpret=True).from_stream_round(
            stream_round,stream_state,beam,zero,jnp.asarray(parents),
            jnp.asarray(generators),state))
    assert flush_calls==[stream_state]
    assert int(keep[0,0])==2 and int(target_counts[0])==2
    assert not np.asarray(result.error).any()
    assert not np.asarray(response_error).any()
    assert not np.asarray(history_error).any()
    assert not np.asarray(prior_error).any()
    assert not np.asarray(flush_error).any()
    np.testing.assert_array_equal(np.asarray(exact_threshold),[5])
    np.testing.assert_array_equal(np.asarray(result.frontier)[:2,:3],
                                  [[4,5,6],[1,2,3]])
    current=PublishedBeamDepth(0,(jnp.zeros((128,160),jnp.uint8),),(2,),
                               RankHistoryStore(world_size=1))
    published=commit_final_epoch_states(current,states_by_rank=(result,),
        target_counts=target_counts,move_count=1,interpret=True)
    assert published.depth==1 and published.counts==(2,)
    assert published.history.read_entry(0,0,0)==HistoryEntry(1,0)
    assert published.history.read_entry(0,0,1)==HistoryEntry(0,0)


def test_exact_request2_flush_feeds_frozen_selection_and_materialization():
    from tpu_beam_search.beam_final_depth import make_final_depth_call
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import (
        PublishedBeamDepth,commit_final_epoch_states)
    from tpu_beam_search.beam_history import HistoryEntry,RankHistoryStore
    from tpu_beam_search.beam_runner import StreamRoundState,make_stream_round_call
    from tpu_beam_search.beam_types import pack_candidates

    bank_a=pack_candidates([1,2],[0,1],[5,4],[0,0],capacity=128)
    bank_b=pack_candidates([3,4],[2,3],[7,7],[0,0],capacity=128)
    controls=np.zeros((1,8,128),np.uint32)
    controls[0,0,0]=controls[0,1,0]=2
    hist=jnp.zeros((2,128),jnp.uint32)
    streams=StreamRoundState(jnp.asarray(bank_a[None]),jnp.asarray(bank_b[None]),
        jnp.asarray(controls),hist,hist,jnp.zeros((1,128),jnp.uint32),
        jnp.zeros((4,128),jnp.uint32),jnp.zeros((2,128),jnp.uint32),
        jnp.zeros((2,128),jnp.uint32),jnp.zeros((1,128),jnp.uint32))
    beam=jnp.zeros((2,128),jnp.uint32).at[0,0].set(2)
    prior=jnp.zeros((1,128),jnp.uint32)
    parents=np.zeros((128,256),np.uint8)
    parents[:2,:3]=[[1,2,3],[4,5,6]]
    generators=np.arange(256,dtype=np.int32)[None,:]
    materialization=FinalMaterializationState(
        jnp.zeros((128,160),jnp.uint8),jnp.zeros((1,5,128),jnp.uint32),
        prior,jnp.zeros((2,128),jnp.uint32),prior,
        jnp.zeros((2,128),jnp.uint32),prior)
    stream_round=make_stream_round_call(SimpleNamespace(size=1),bins=8,period=8,
        clean_ready_threshold=120,dirty_trigger=1,candidate_capacity=128,
        receive_capacity=0,interpret=True)
    final_depth=make_final_depth_call(SimpleNamespace(size=1),state_len=150,
        move_count=1,interpret=True)

    (result,target_counts,keep,_,response_error,history_error,_,_,
     exact_threshold,prior_error,flush_error)=(
        final_depth.from_stream_round(stream_round,streams,beam,prior,
            jnp.asarray(parents),jnp.asarray(generators),materialization))

    assert int(keep[0,0])==2 and int(target_counts[0])==2
    assert int(response_error[0,0])==0 and int(history_error[0,0])==0
    assert int(prior_error[0,0])==0 and int(flush_error[0,0])==0
    assert exact_threshold.shape == (1,)
    assert int(result.error[0,0])==0
    np.testing.assert_array_equal(np.asarray(result.frontier)[:2,:3],
                                  [[4,5,6],[1,2,3]])
    current=PublishedBeamDepth(0,(jnp.zeros((128,160),jnp.uint8),),(2,),
                               RankHistoryStore(world_size=1))
    published=commit_final_epoch_states(current,states_by_rank=(result,),
        target_counts=target_counts,move_count=1,interpret=True)
    assert published.depth==1 and published.counts==(2,)
    assert published.history.read_entry(0,0,0)==HistoryEntry(1,0)
    assert published.history.read_entry(0,0,1)==HistoryEntry(0,0)


@pytest.mark.parametrize('beam_size,cutoff,parents_expected,phase', [
    (3, 5, [0,1,5], [1,3]),
    (7, 0xffffffff, [4,0,1,5,2], [5,0]),
    (0, 0xffffffff, [], [0,0]),
])
@pytest.mark.parametrize('dirty_tail', [False, True])
def test_final_search_uses_active_cutoff_in_one_fresh_snapshot(
        beam_size,cutoff,parents_expected,phase,dirty_tail):
    from tpu_beam_search.beam_final_depth import make_final_depth_call
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth,commit_final_epoch_states
    from tpu_beam_search.beam_history import HistoryEntry,RankHistoryStore
    from tpu_beam_search.beam_runner import StreamRoundState,make_stream_round_call
    from tpu_beam_search.beam_types import pack_candidates

    mesh = SimpleNamespace(size=1)
    zero = jnp.zeros((1,128),jnp.uint32)
    pair = jnp.zeros((2,128),jnp.uint32)
    epoch = jnp.zeros((4,128),jnp.uint32)
    controls = np.zeros((1,8,128),np.uint32)
    controls[0,:2,0] = [3,4]
    fatal = beam_size == 0
    if fatal:
        controls[0,7,0] = 1
    bank_a = pack_candidates([0,1,3],[4,0,3],[8,2,6],[0]*3,capacity=128)
    if dirty_tail:
        controls[0, 1, 0] = controls[0, 3, 0] = 2
        bank_b = pack_candidates([2,3,10,4],[1,5,6,2],[5,5,9,5],[0]*4,capacity=128)
    else:
        bank_b = pack_candidates([2,3,4,10],[1,5,2,6],[5,5,5,9],[0]*4,capacity=128)
    stream = StreamRoundState(
        jnp.asarray(bank_a[None]),jnp.asarray(bank_b[None]),jnp.asarray(controls),pair,pair,
        zero,epoch,pair,pair.at[:,0].set(jnp.array([8,1],jnp.uint32)),zero.at[0,0].set(1))
    beam = pair.at[0,0].set(max(1,beam_size))
    frontier = jnp.zeros((128,256),jnp.uint8).at[:7,0].set(jnp.arange(1,8,dtype=jnp.uint8))
    generators = jnp.arange(256,dtype=jnp.int32)[None,:]
    scratch = FinalMaterializationState(jnp.zeros((128,160),jnp.uint8),
        jnp.zeros((1,5,128),jnp.uint32),zero,pair,zero,pair,zero)
    round_call = make_stream_round_call(mesh,bins=16,period=8,clean_ready_threshold=120,
        dirty_trigger=4,receive_capacity=0,interpret=True)
    def old_flush(*_):
        raise AssertionError('the normal final path must use the shared snapshot')

    round_call.flush_final_threshold = old_flush
    depth = make_final_depth_call(mesh,state_len=150,move_count=1,interpret=True)
    outputs = depth.from_stream_round(round_call,stream,beam,zero,frontier,generators,scratch)
    result,target_counts,keep,counts = outputs[:4]
    np.testing.assert_array_equal(outputs[8],[cutoff])
    np.testing.assert_array_equal(counts[:,0],phase)
    assert int(keep[0,0]) == len(parents_expected)
    assert int(result.error[0,0]) == fatal and int(outputs[10][0,0]) == fatal
    np.testing.assert_array_equal(stream.a[0],bank_a)
    np.testing.assert_array_equal(stream.b[0],bank_b)
    np.testing.assert_array_equal(stream.controls,controls)

    current = PublishedBeamDepth(0,(jnp.zeros((128,160),jnp.uint8),),(7,),
                                 RankHistoryStore(world_size=1))
    updated = commit_final_epoch_states(current,states_by_rank=(result,),
        target_counts=target_counts,move_count=1,interpret=True)
    if fatal:
        assert updated is current
    else:
        assert updated.counts == (len(parents_expected),)
        np.testing.assert_array_equal(updated.frontiers[0][:len(parents_expected),0],
                                      np.asarray(parents_expected)+1)
        for i,parent in enumerate(parents_expected):
            assert updated.history.read_entry(0,0,i) == HistoryEntry(parent,0)


def test_sharded_final_publish_exports_history_inside_rank_map():
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_final_depth import make_sharded_final_depth_call
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore

    mesh=Mesh(np.asarray(jax.devices()[:1],dtype=object),('core',))
    current=PublishedBeamDepth(0,(jnp.zeros((128,160),jnp.uint8),),(1,),
                               RankHistoryStore(world_size=1))
    frontier=jnp.zeros((1,128,160),jnp.uint8).at[0,0,:3].set(
        jnp.array([1,2,3],jnp.uint8))
    history=np.zeros((1,1,5,128),np.uint32)
    history[0,0,:,0]=[0,0,1,0,1]
    zero1=jnp.zeros((1,1,128),jnp.uint32)
    state=FinalMaterializationState(frontier,jnp.asarray(history),zero1,
        jnp.zeros((1,2,128),jnp.uint32),zero1,
        jnp.zeros((1,2,128),jnp.uint32),zero1)
    outputs=(state,jnp.array([1],jnp.uint32),jnp.array([1],jnp.uint32),
             jnp.zeros((1,128),jnp.uint32),zero1,zero1)
    final=make_sharded_final_depth_call(mesh,None,state_specs=P(),state_len=8,
        move_count=2,interpret=True)
    published=final.publish(current,outputs)
    assert published.depth==1 and published.counts==(1,)
    assert published.history.read_entry(0,0,0)==HistoryEntry(0,1)
