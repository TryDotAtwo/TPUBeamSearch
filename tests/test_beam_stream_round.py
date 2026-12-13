from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def inputs(full=False, *, bank_capacity=256):
    from tpu_beam_search.beam_runner import StreamRoundState
    a = jnp.zeros((1,8,bank_capacity),jnp.uint32).at[:,6].set(0xffffffff)
    controls = jnp.zeros((1,8,128),jnp.uint32)
    if full:
        controls = controls.at[0,:2,0].set(bank_capacity)
        # Model a buffer still owned by an in-flight S4 writer: pressure must
        # fail closed rather than read or overwrite it.
        controls = controls.at[0,4,0].set(1)
    hist = jnp.zeros((2,128),jnp.uint32)
    state = StreamRoundState(a,a,controls,hist,hist,jnp.zeros((1,128),jnp.uint32),
        jnp.zeros((4,128),jnp.uint32),jnp.zeros((2,128),jnp.uint32),
        jnp.zeros((2,128),jnp.uint32),jnp.zeros((1,128),jnp.uint32))
    words = jnp.zeros((8,128),jnp.uint32).at[6].set(0xffffffff)
    words = words.at[0,:3].set(jnp.array([7,7,9],jnp.uint32))
    words = words.at[4,:3].set(jnp.array([8,3,5],jnp.uint32))
    words = words.at[6,:3].set(jnp.array([2,1,2],jnp.uint32))
    neutral = jnp.zeros((8,128),jnp.uint32).at[6].set(0xffffffff)
    return (state,words,jnp.arange(128,dtype=jnp.uint32)[None],jnp.array([3],jnp.uint32),
        jnp.zeros((2,128),jnp.uint32).at[0,0].set(1),jnp.zeros((1,),jnp.uint32),neutral)


@pytest.mark.parametrize('full',[False,True])
def test_actual_local_s3_collector_s4_s5_round(full):
    from tpu_beam_search.beam_runner import make_stream_round_call
    args = inputs(full)
    fn = make_stream_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,interpret=True)
    state,error,jobs = fn(*args)
    assert int(error[0,0]) == int(full)
    if full:
        np.testing.assert_array_equal(state.a,args[0].a)
        np.testing.assert_array_equal(state.b,args[0].b)
        assert int(state.controls[0,7,0]) == 1
        assert not np.asarray(jobs).any()
        np.testing.assert_array_equal(state.epoch,args[0].epoch)
    else:
        np.testing.assert_array_equal(np.asarray(state.a)[0,[0,4,6],:2],[[7,9],[3,5],[1,2]])
        assert int(state.controls[0,0,0]) == 2
        assert not np.asarray(state.controls[0,2:6]).any()
        np.testing.assert_array_equal(state.threshold_b[:,0],[1,1])
        np.testing.assert_array_equal(state.epoch[:,0],[0,1,0,0])
        assert int(jobs[0,0,0]) == 1


def test_physical_eight_rank_stream_round_traces_expected_state_abi():
    from tpu_beam_search.beam_runner import make_stream_round_call
    bank_capacity = 8 * 128
    fn = make_stream_round_call(SimpleNamespace(size=8),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,max_live_candidates=128,
        bank_capacity=bank_capacity)
    shapes = jax.tree.map(lambda x:jax.ShapeDtypeStruct(x.shape,x.dtype),
                         inputs(bank_capacity=bank_capacity))
    trace = jax.make_jaxpr(fn,axis_env=[('core',8)])(*shapes)
    assert len(trace.out_avals) == 12


def test_round_scalar_control_values_are_plain_device_jax_ops():
    from tpu_beam_search.beam_runner import (
        _admit_round_count, _select_round_threshold)
    threshold_a = jnp.zeros((2,128),jnp.uint32).at[:,0].set(jnp.array([17,1],jnp.uint32))
    threshold_b = jnp.zeros_like(threshold_a).at[:,0].set(jnp.array([29,1],jnp.uint32))
    active = jnp.zeros((1,128),jnp.uint32)
    assert int(_select_round_threshold(threshold_a,threshold_b,active)[0]) == 17
    np.testing.assert_array_equal(
        _select_round_threshold(threshold_a,threshold_b,active.at[0,0].set(1)),[29])

    controls = jnp.zeros((2,8,128),jnp.uint32)
    count = jnp.array([7],jnp.uint32)
    proposed = jnp.array([7],jnp.uint32)
    assert int(_admit_round_count(controls,count,proposed)[0]) == 7
    controls = controls.at[1,7,0].set(1)
    assert int(_admit_round_count(controls,count,proposed)[0]) == 0

    threshold_jaxpr = jax.make_jaxpr(_select_round_threshold)(
        jax.ShapeDtypeStruct((2,128),jnp.uint32),
        jax.ShapeDtypeStruct((2,128),jnp.uint32),
        jax.ShapeDtypeStruct((1,128),jnp.uint32))
    admission_jaxpr = jax.make_jaxpr(_admit_round_count)(
        jax.ShapeDtypeStruct((2,8,128),jnp.uint32),
        jax.ShapeDtypeStruct((1,),jnp.uint32),
        jax.ShapeDtypeStruct((1,),jnp.uint32))
    assert 'pallas_call[' not in str(threshold_jaxpr)
    assert 'pallas_call[' not in str(admission_jaxpr)


def test_next_round_consumes_published_threshold_and_dedups_old_and_new_records():
    from tpu_beam_search.beam_runner import make_stream_round_call
    args = inputs()
    fn = make_stream_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,interpret=True)
    first,_,_ = fn(*args)
    second,error,jobs = fn(first,*args[1:])
    assert not np.asarray(error).any()
    # Ready reservation leaves the sibling writable. The second batch therefore
    # enters B; cross-sibling duplicates remain until the separate final merge.
    np.testing.assert_array_equal(second.controls[0,:2,0],[2,1])
    np.testing.assert_array_equal(second.a,first.a)
    np.testing.assert_array_equal(np.asarray(second.b)[0,[0,4,6],0],[7,3,1])
    np.testing.assert_array_equal(second.threshold_a[:,0],[1,1])
    np.testing.assert_array_equal(second.epoch[:,0],[0,2,0,0])
    assert int(jobs[0,0,0]) == 1
    third,error,_ = fn(second,*args[1:])
    assert not np.asarray(error).any()
    np.testing.assert_array_equal(third.controls[0,:2,0],[1,1])
    np.testing.assert_array_equal(np.asarray(third.a)[0,[0,4,6],0],[7,3,1])


def test_multirank_round_defers_periodic_refresh_until_pressure_admission(monkeypatch):
    from tpu_beam_search import (
        beam_runner, beam_s4_s5_service, beam_s5_epoch, beam_stream3_preflight,
    )
    from tpu_beam_search.beam_types import pack_candidates

    # Exercise multi-rank orchestration with real local kernels. The CPU can
    # execute the local endpoints only, so replace the three ICI boundaries.
    local_mesh = SimpleNamespace(size=1)
    for module, name in (
        (beam_runner, 'make_stream3_collect_call'),
        (beam_s4_s5_service, 'make_s5_request_call'),
        (beam_stream3_preflight, 'make_s5_request_call'),
        (beam_stream3_preflight, 'make_s5_histogram_call'),
        (beam_s5_epoch, 'make_s5_request_call'),
        (beam_s5_epoch, 'make_s5_histogram_call'),
    ):
        original = getattr(module, name)
        monkeypatch.setattr(module, name,
                            lambda mesh, _call=original, **kwargs: _call(local_mesh, **kwargs))
    exact_threshold = beam_stream3_preflight.distributed_exact_threshold
    monkeypatch.setattr(beam_stream3_preflight, 'distributed_exact_threshold',
        lambda histogram, beam, prior, *, bins, ranks:
            exact_threshold(histogram, beam, prior, bins=bins, ranks=1))

    state, words, payload, count, beam, force, neutral = inputs()
    resident = pack_candidates([101], [0], [0], [0], capacity=256)
    sibling = pack_candidates([102, 103], [0, 0], [6, 6], [0, 0], capacity=256)
    state = state._replace(
        a=jnp.asarray(resident[None]),
        b=jnp.asarray(sibling[None]),
        controls=state.controls.at[0, :2, 0].set(jnp.array([1, 2], jnp.uint32)),
        hist_a=state.hist_a.at[0, 0].set(1),
        epoch=state.epoch.at[0, 0].set(127),
    )
    fn = beam_runner.make_stream_round_call(
        SimpleNamespace(size=2), bins=8, period=128,
        clean_ready_threshold=240, dirty_trigger=1, receive_capacity=128,
        max_live_candidates=127, bank_capacity=256, interpret=True)

    first, error, jobs = fn(state, words, payload, count, beam, force, neutral)
    assert not np.asarray(error).any()
    np.testing.assert_array_equal(first.controls[0, :4, 0], [3, 2, 0, 0])
    np.testing.assert_array_equal(jobs[0, :, 0], [1, 0])
    assert int(first.controls[0, 6, 0]) == 1
    np.testing.assert_array_equal(first.epoch[:2, 0], [128, 0])
    assert not np.asarray(first.threshold_b).any()

    # Both banks now have less than 255 free. Pressure takes precedence over
    # the due periodic update, and one exact refresh releases the credit.
    second, error, jobs = fn(first, neutral, payload, jnp.zeros_like(count),
                             beam, force, neutral)
    assert not np.asarray(error).any()
    assert not np.asarray(jobs).any()
    np.testing.assert_array_equal(second.controls[0, :4, 0], [1, 0, 0, 0])
    assert int(second.controls[0, 6, 0]) == 1
    np.testing.assert_array_equal(second.epoch[:2, 0], [0, 1])
    np.testing.assert_array_equal(second.threshold_b[:, 0], [0, 1])
    assert int(second.threshold_active[0, 0]) == 1


def test_preexisting_fatal_admits_no_new_s3_records(monkeypatch):
    import tpu_beam_search.beam_runner as runner
    args = inputs()
    state = args[0]._replace(controls=args[0].controls.at[0,7,0].set(1))
    observed = []
    class ReachedCollector(Exception): pass
    def boundary(*call_args,**kwargs):
        observed.append(np.asarray(call_args[5]))
        raise ReachedCollector
    monkeypatch.setattr(runner,'make_stream3_collect_call',lambda *a,**k:boundary)
    fn = runner.make_stream_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,interpret=True)
    with pytest.raises(ReachedCollector):
        fn(state,*args[1:])
    np.testing.assert_array_equal(observed[0],[0])
