from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from test_beam_stream_round import inputs
from test_beam_k1_neighborhood import inputs as puzzle_inputs


def fixture():
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    stream,*_,beam,force,neutral = inputs()
    state = CandidateRoundState(stream,jnp.zeros((10,128),jnp.uint32),
        jnp.zeros((4,128),jnp.uint32),jnp.zeros((1,128),jnp.uint32),
        jnp.zeros((1,128),jnp.uint32))
    central,g,z = puzzle_inputs()
    parents = np.tile(central,(2,1))
    parents[0,:3] = [1,0,2]
    return state,tuple(map(jnp.asarray,(parents,g,central,z)))+(
        jnp.array([2],jnp.uint32),jnp.ones((1,128),jnp.uint32),
        jnp.array([0xffffffff,2],jnp.uint32),jnp.array([0],jnp.uint32),
        jnp.array([8],jnp.uint32),beam,force,neutral)


def factory(mesh=1,interpret=True):
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    return make_candidate_round_call(SimpleNamespace(size=mesh),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,interpret=interpret)


def test_s2_solved_then_stop_blocks_new_parents_and_private_s3():
    state,args = fixture()
    call = factory()
    first,jobs = call(state,*args)
    assert int(first.error[0,0]) == 0 and int(first.stop[0,0]) == 1
    assert int(first.solved_control[0,0]) == 1
    assert int(first.solved_control[2,0]) == 1
    assert not np.asarray(jobs).any()
    for actual, original in zip(first.streams, state.streams, strict=True):
        np.testing.assert_array_equal(actual, original)
    second,_ = call(first,*args)
    np.testing.assert_array_equal(second.solved,first.solved)
    np.testing.assert_array_equal(second.solved_control,first.solved_control)
    np.testing.assert_array_equal(second.streams.a,first.streams.a)
    np.testing.assert_array_equal(second.streams.b,first.streams.b)
    assert int(second.stop[0,0]) == 1 and int(second.error[0,0]) == 0


def test_first_hit_does_not_reserve_next_frontier_banks():
    """A full private frontier cannot invalidate an already accepted first hit."""
    state, args = fixture()
    streams = state.streams._replace(
        controls=state.streams.controls.at[0, :2, 0].set(128))
    state = state._replace(streams=streams)
    result, jobs = factory()(state, *args)
    assert int(result.stop[0, 0]) == 1
    assert int(result.error[0, 0]) == 0
    assert int(result.solved_control[0, 0]) > 0
    for actual, original in zip(result.streams, streams, strict=True):
        np.testing.assert_array_equal(actual, original)
    assert not np.asarray(jobs).any()


def test_identity_failure_propagates_fatal_without_candidate_or_solution_write():
    state,args = fixture()
    args = list(args)
    args[6] = jnp.array([0xffffffff,0xffffffff],jnp.uint32)
    out,jobs = factory()(state,*args)
    assert int(out.error[0,0]) == 1 and int(out.stop[0,0]) == 1
    np.testing.assert_array_equal(out.solved,state.solved)
    np.testing.assert_array_equal(out.streams.a,state.streams.a)
    np.testing.assert_array_equal(out.streams.b,state.streams.b)
    assert not np.asarray(jobs).any()


def test_candidate_round_honors_configured_stream3_batch_before_metadata_append():
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    state,args = fixture()
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=False,
        stream3_batch_candidates=1,recv_slot_capacity=2,interpret=True)
    out,jobs = call(state,*args)
    assert int(out.error[0,0]) == int(out.stop[0,0]) == 1
    np.testing.assert_array_equal(out.streams.a,state.streams.a)
    np.testing.assert_array_equal(out.streams.b,state.streams.b)
    assert not np.asarray(jobs).any()


def test_eight_rank_candidate_round_traces_without_host_counts():
    state,args = fixture()
    trace = jax.make_jaxpr(factory(8,False),axis_env=[('core',8)])(state,*args)
    assert len(trace.out_avals) == 15


def test_candidate_round_with_s3_reservation_lowers_on_eight_v5e():
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    state, args = fixture()
    mesh = AbstractMesh((8,), ('core',), abstract_device=AbstractDevice('TPU v5 lite',1,'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _:part, state)
    with jax.sharding.use_abstract_mesh(mesh):
        run = make_candidate_round_call(mesh,bins=8,period=2,clean_ready_threshold=120,
            dirty_trigger=1,stop_on_found=True,stream3_batch_candidates=42,recv_slot_capacity=84)
        def local(*inputs):
            return jax.tree.map(lambda x:x[None], run(*jax.tree.map(lambda x:x[0], inputs)))
        mapped = jax.shard_map(local,mesh=mesh,in_specs=(state_specs,*(part,) * len(args)),
                               out_specs=(state_specs,part),check_vma=False)
        inputs = jax.tree.map(lambda x:jax.ShapeDtypeStruct((8,*x.shape),x.dtype,
                              sharding=NamedSharding(mesh,part)), (state,*args))
        ir = jax.jit(mapped).trace(*inputs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir
