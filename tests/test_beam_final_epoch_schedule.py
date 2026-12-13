from types import SimpleNamespace
import numpy as np
import jax.numpy as jnp
import jax
import pytest


@pytest.mark.parametrize('request_count,history_count,want',[(0,0,0),(128,1,1),(129,128,2),(1,257,3)])
def test_schedule_covers_both_channels_including_partial_tail(request_count,history_count,want):
    from tpu_beam_search.beam_final_epoch_schedule import make_final_epoch_schedule
    ri=jnp.zeros((3,128),jnp.uint32).at[1,0].set(request_count).at[1,7].set(0xffffffff)
    hi=jnp.zeros((3,128),jnp.uint32).at[1,0].set(history_count)
    rounds,error=make_final_epoch_schedule(SimpleNamespace(size=1),request_capacity=256,
        history_capacity=512,interpret=True)(ri,hi,jnp.zeros((1,128),jnp.uint32))
    assert int(rounds[0])==want and not np.asarray(error).any()


def test_schedule_uses_4096_record_chunks_for_both_streams():
    from tpu_beam_search.beam_final_epoch_schedule import make_final_epoch_schedule

    requests=jnp.zeros((3,128),jnp.uint32).at[1,0].set(4097)
    history=jnp.zeros((3,128),jnp.uint32).at[1,0].set(8193)
    rounds,error=make_final_epoch_schedule(
        SimpleNamespace(size=1),request_capacity=16384,
        history_capacity=16384,chunk_width=4096,interpret=True)(
            requests,history,jnp.zeros((1,128),jnp.uint32))
    assert int(rounds[0]) == 3
    assert not np.asarray(error).any()


@pytest.mark.parametrize('fault',['offset','count','route','prior'])
def test_bad_interval_rejects_schedule_instead_of_running_unbounded_epochs(fault):
    from tpu_beam_search.beam_final_epoch_schedule import make_final_epoch_schedule
    ri=jnp.zeros((3,128),jnp.uint32).at[1,0].set(1)
    hi=jnp.zeros((3,128),jnp.uint32)
    prior=jnp.zeros((1,128),jnp.uint32)
    if fault=='offset': ri=ri.at[0,0].set(256)
    if fault=='count': ri=ri.at[1,0].set(0xffffffff)
    if fault=='route': hi=hi.at[2,0].set(1)
    if fault=='prior': prior=prior.at[0,0].set(7)
    rounds,error=make_final_epoch_schedule(SimpleNamespace(size=1),request_capacity=256,
        history_capacity=512,interpret=True)(ri,hi,prior)
    assert int(rounds[0])==0 and int(error[0,0])==1


def test_eight_rank_schedule_traces_two_uniform_agreements():
    from tpu_beam_search.beam_final_epoch_schedule import make_final_epoch_schedule
    call=make_final_epoch_schedule(SimpleNamespace(size=8),
        request_capacity=1024,history_capacity=1024)
    shape=jax.ShapeDtypeStruct((3,128),jnp.uint32)
    trace=jax.make_jaxpr(call,axis_env=[('core',8)])(
        shape,shape,jax.ShapeDtypeStruct((1,128),jnp.uint32))
    assert [value.shape for value in trace.out_avals]==[(1,),(1,128)]
    assert sum(eqn.primitive.name == 'pmax' for eqn in trace.jaxpr.eqns) == 2


def test_epoch_count_control_stays_out_of_small_pallas_kernels():
    from tpu_beam_search.beam_final_epoch_schedule import make_final_epoch_schedule
    call=make_final_epoch_schedule(SimpleNamespace(size=1),
        request_capacity=256,history_capacity=512)
    shape=jax.ShapeDtypeStruct((3,128),jnp.uint32)
    trace=jax.make_jaxpr(call)(shape,shape,
        jax.ShapeDtypeStruct((1,128),jnp.uint32))
    pallas_names={eq.params.get('name') for eq in trace.jaxpr.eqns
        if eq.primitive.name=='pallas_call'}
    assert 'beam_final_epoch_local' not in pallas_names
    assert 'beam_final_epoch_gate' not in pallas_names
