from types import SimpleNamespace
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize('late_history_error',[False,True])
def test_final_round_delivers_children_and_matching_history_then_checks_coverage(late_history_error):
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState,make_final_materialization_round
    from tpu_beam_search.beam_final_delivery import pallas_final_delivery_plan
    from tpu_beam_search.beam_final_delivery_exchange import pallas_prepare_delivery_exchange
    from tpu_beam_search.beam_final_streaming_agreement import make_final_streaming_agreement
    mesh=SimpleNamespace(size=1)
    zero=jnp.zeros((1,128),jnp.uint32)
    state=FinalMaterializationState(jnp.full((3,160),99,jnp.uint8),
        jnp.zeros((1,5,128),jnp.uint32),zero,jnp.zeros((2,128),jnp.uint32),
        zero,jnp.zeros((2,128),jnp.uint32),zero)
    packed=np.zeros((11,128),np.uint32)
    packed[4,:2]=[1,0]
    packed[7,:2]=[1,0]
    packed[8,:2]=[0,1]
    packed[10,:2]=1
    plan=pallas_final_delivery_plan(jnp.asarray(packed),
        jnp.zeros((2,128),jnp.uint32).at[0,0].set(2),zero,world_size=1,interpret=True)
    prepared=pallas_prepare_delivery_exchange(plan,world_size=1,interpret=True)
    if late_history_error:
        prepared=(*prepared[:3],prepared[3].at[2,0].set(1),prepared[4])
    parents=np.zeros((2,256),np.uint8)
    parents[:,:3]=[[1,2,3],[4,5,6]]
    generators=np.tile(np.arange(256,dtype=np.int32),(2,1))
    generators[1,:3]=[1,2,0]
    call=make_final_materialization_round(mesh,state_len=150,move_count=2,interpret=True)
    state=call(state,jnp.asarray(parents),jnp.asarray(generators),prepared,
        plan.target_counts[0,:mesh.size],jnp.array([0],jnp.uint32))
    if late_history_error:
        assert np.all(np.asarray(state.frontier)==99)
        assert not np.asarray(state.history).any()
        assert not np.asarray(state.response_marks).any()
        assert int(state.error[0,0])==1
        return
    expected=np.full((3,160),99,np.uint8)
    expected[:2]=0
    expected[0,:3]=[5,6,4]
    expected[1,:3]=[1,2,3]
    np.testing.assert_array_equal(state.frontier,expected)
    np.testing.assert_array_equal(np.asarray(state.history)[0,:,:2],[[1,0],[0,0],[1,0],[0,1],[1,1]])
    common,_,_=make_final_streaming_agreement(mesh,interpret=True)(state.response_marks,
        state.response_control,state.history_marks,state.history_control,jnp.array([2],jnp.uint32),state.error)
    assert not np.asarray(common).any()


def test_eight_rank_materialization_round_traces_uniform_subepochs():
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState,make_final_materialization_round
    shape=lambda s:jax.ShapeDtypeStruct(s,jnp.uint32)
    state=FinalMaterializationState(jax.ShapeDtypeStruct((128,160),jnp.uint8),
        shape((1,5,128)),shape((1,128)),shape((2,128)),shape((1,128)),
        shape((2,128)),shape((1,128)))
    prepared=(shape((4,128)),shape((3,128)),shape((5,128)),shape((3,128)),shape((1,128)))
    call=make_final_materialization_round(SimpleNamespace(size=8),state_len=150,move_count=2)
    trace=jax.make_jaxpr(call,axis_env=[('core',8)])(state,
        jax.ShapeDtypeStruct((128,256),jnp.uint8),jax.ShapeDtypeStruct((2,256),jnp.int32),
        prepared,shape((8,)),shape((1,)))
    assert [v.shape for v in trace.out_avals]==[
        (128,160),(1,5,128),(1,128),(2,128),(1,128),(2,128),(1,128)]


@pytest.mark.parametrize('scenario',[
    'asymmetric','empty','empty_plan_error','invalid_offset','oversized',
])
def test_response_subepoch_bound_is_common_and_carries_fatal(monkeypatch,scenario):
    import tpu_beam_search.beam_final_materialization_round as round_module

    ranks=3
    chunk_width=128
    zero=jnp.zeros((1,128),jnp.uint32)
    coverage=jnp.zeros((2,128),jnp.uint32)
    history=jnp.zeros((1,5,128),jnp.uint32)
    state=round_module.FinalMaterializationState(
        jnp.full((2,),99,jnp.uint32),history,zero,coverage,zero,coverage,zero)

    def delivery(requests,request_intervals,history,history_intervals,error,chunk):
        return request_intervals,requests,history,history_intervals,error

    def history_consumer(history,marks,coverage,records,status,count,error):
        return history,marks,coverage,error

    def response_plan(parents,generators,intervals,plan_error,error,counts,**kwargs):
        # Three ranks can generate at most 384 live responses; the response
        # planner's power-of-two storage shape nevertheless has 512 columns.
        grouped=jnp.zeros((1,512),jnp.uint32)
        return grouped,intervals,error | plan_error

    def exchange(grouped,intervals,error,chunk):
        offset=chunk[0]*chunk_width
        counts=intervals[1,:ranks]
        sends=jnp.minimum(counts-jnp.minimum(counts,offset),chunk_width)
        received=lax.psum(sends,'core')[lax.axis_index('core')]
        return jnp.stack((jnp.uint32(1),received)),error

    def response_consumer(frontier,marks,coverage,wire,status,count,error):
        return frontier+wire,marks,coverage,error

    monkeypatch.setattr(round_module,'make_delivery_chunk_call',lambda *a,**k:delivery)
    monkeypatch.setattr(round_module,'make_final_history_consumer',lambda *a,**k:history_consumer)
    monkeypatch.setattr(round_module,'pallas_final_response_plan',response_plan)
    monkeypatch.setattr(round_module,'make_final_response_chunk_call',lambda *a,**k:exchange)
    monkeypatch.setattr(round_module,'make_final_response_consumer',lambda *a,**k:response_consumer)

    intervals=np.zeros((ranks,3,128),np.uint32)
    plan_errors=np.zeros((ranks,1,128),np.uint32)
    if scenario in ('asymmetric','invalid_offset','oversized'):
        intervals[0,1,1]=129
        intervals[1,1,0]=5
    if scenario=='empty_plan_error':
        plan_errors[2,0,0]=7
    if scenario=='invalid_offset':
        intervals[2,0,0]=513
    if scenario=='oversized':
        intervals[2,1,0]=385

    call=round_module.make_final_materialization_round(
        SimpleNamespace(size=ranks),state_len=150,move_count=1,interpret=True)

    def run(intervals,plan_error):
        prepared=(plan_error,intervals,zero,zero,zero)
        return call(state,jnp.zeros((1,256),jnp.uint8),jnp.zeros((1,256),jnp.int32),
            prepared,jnp.zeros((ranks,),jnp.uint32),jnp.zeros((1,),jnp.uint32))

    result=jax.jit(jax.vmap(run,axis_name='core'))(intervals,plan_errors)
    expected=np.array([[101,104],[101,228],[101,99]],np.uint32)
    if scenario!='asymmetric':
        expected.fill(99)
    np.testing.assert_array_equal(result.frontier,expected)
    fatal=scenario not in ('asymmetric','empty')
    np.testing.assert_array_equal(result.error[:,0,0],np.full(ranks,fatal,np.uint32))


def test_direct_local_and_remote_children_share_target_coverage(monkeypatch):
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    import tpu_beam_search.beam_final_materialization_round as round_module
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_publication
    from tpu_beam_search.beam_history import RankHistoryStore

    devices = jax.devices('cpu')[:2]
    if len(devices) < 2:
        pytest.skip('requires two CPU devices for interpreted TPU DMA')
    mesh = Mesh(np.asarray(devices), ('core',))
    ranks = mesh.size
    state_len, wire_width, frontier_width = 150, 256, 160
    first_target, second_target = 41605, 107141
    capacity = (second_target // 128 + 1) * 128
    targets = jnp.array([second_target + 1, 0], jnp.uint32)
    count = jnp.array([0], jnp.uint32)
    zero = np.zeros((ranks, 1, 128), np.uint32)
    control = np.zeros((ranks, 2, 128), np.uint32)
    marks = np.zeros((ranks, 1, capacity), np.uint32)
    state = round_module.FinalMaterializationState(
        np.full((ranks, capacity, frontier_width), 99, np.uint8),
        np.zeros((ranks, capacity // 128, 5, 128), np.uint32),
        marks, control, marks, control, zero,
    )
    parents = np.full((ranks, 2, wire_width), 231, np.uint8)
    for source in range(ranks):
        for parent in range(2):
            parents[source, parent, :state_len] = (
                np.arange(state_len) * (source + 3) + 41 * source + 13 * parent
            ).astype(np.uint8)
    generators = np.tile(np.arange(wire_width, dtype=np.int32), (2, 1))
    generators[1, :state_len] = np.roll(generators[1, :state_len], -7)

    calls = []
    materialize = round_module.pallas_materialize_final
    make_exchange = round_module.make_final_response_chunk_call

    def record_call(kind, rank, value):
        calls.append((kind, int(rank), int(value)))

    def count_remote_materialization(*args, **kwargs):
        jax.debug.callback(
            lambda rank, n: record_call('materialize', rank, n),
            lax.axis_index('core'), args[3][0], partitioned=True,
        )
        return materialize(*args, **kwargs)

    def count_response_exchanges(*args, **kwargs):
        exchange = make_exchange(*args, **kwargs)

        def call(grouped, intervals, error, chunk):
            rank = lax.axis_index('core')
            jax.debug.callback(
                lambda rank, n: record_call('exchange', rank, n),
                rank, intervals[1, rank], partitioned=True,
            )
            return exchange(grouped, intervals, error, chunk)

        return call

    monkeypatch.setattr(round_module, 'pallas_materialize_final', count_remote_materialization)
    monkeypatch.setattr(round_module, 'make_final_response_chunk_call', count_response_exchanges)
    round_call = round_module.make_final_materialization_round(
        mesh, state_len=state_len, move_count=2, direct_local=True,
        interpret=pltpu.InterpretParams(detect_races=True),
    )

    @jax.jit
    @jax.shard_map(
        mesh=mesh, in_specs=(P('core'), P('core'), P('core'), P(), P(), P()),
        out_specs=P('core'), check_vma=False,
    )
    def run(state, parents, prepared, generators, target_counts, chunk):
        local_state = jax.tree.map(lambda value: value[0], state)
        local_delivery = jax.tree.map(lambda value: value[0], prepared)
        result = round_call(local_state, parents[0], generators,
                            local_delivery, target_counts, chunk)
        return jax.tree.map(lambda value: value[None], result)

    def paired_delivery(second_source, *, duplicate=False):
        requests = np.zeros((ranks, 4, 128), np.uint32)
        request_intervals = np.zeros((ranks, 3, 128), np.uint32)
        history = np.zeros((ranks, 5, 128), np.uint32)
        history_intervals = np.zeros((ranks, 3, 128), np.uint32)
        # The first winner is owned by rank 1, but its parent and final slot
        # are on rank 0. Its request crosses ranks even in the all-local case.
        requests[1, :4, 0] = [0, 0, first_target, 1 << 16]
        requests[0, :4, 0] = [1, 0, first_target if duplicate else second_target, 0]
        request_intervals[1, 1, 0] = 1
        request_intervals[0, 1, second_source] = 1
        history[1, :5, 0] = [0, 0, (1 << 8) | 1, first_target, 1]
        # Preserve unique history in the negative case, isolating a duplicate
        # response against the mark written by direct local materialization.
        history[0, :5, 0] = [1, 0, second_source << 16, second_target, 1]
        history_intervals[:, 1, 0] = 1
        return requests, request_intervals, history, history_intervals, zero

    for second_source in (0, 1):
        calls.clear()
        result = jax.block_until_ready(run(
            state, parents, paired_delivery(second_source), generators, targets, count))
        jax.effects_barrier()
        expected = np.zeros((2, frontier_width), np.uint8)
        expected[0, :state_len] = parents[0, 0, generators[1, :state_len]]
        expected[1, :state_len] = parents[second_source, 1, :state_len]
        np.testing.assert_array_equal(result.frontier[0, [first_target, second_target]], expected)
        np.testing.assert_array_equal(result.frontier[:, 0], 99)
        np.testing.assert_array_equal(
            result.response_marks[0, 0, [first_target, second_target]], [1, 1])
        np.testing.assert_array_equal(result.response_control[:, 0, 0], [2, 0])
        np.testing.assert_array_equal(result.history_control[:, 0, 0], [2, 0])
        for target, record in (
            (first_target, [0, 0, (1 << 8) | 1, first_target, 1]),
            (second_target, [1, 0, second_source << 16, second_target, 1]),
        ):
            np.testing.assert_array_equal(result.history[0, target // 128, :, target % 128], record)
        assert not np.asarray(result.error).any()
        if second_source == 0:
            assert not calls
        else:
            assert sorted(calls) == [
                ('exchange', 0, 0), ('exchange', 1, 0),
                ('materialize', 0, 0), ('materialize', 1, 1),
            ]

    result = jax.block_until_ready(run(
        state, parents, paired_delivery(1, duplicate=True), generators, targets, count))
    jax.effects_barrier()
    np.testing.assert_array_equal(result.error[:, 0, 0], [1, 1])
    assert int(result.response_control[0, 1, 3]) == 7
    assert int(result.response_control[0, 1, 2]) == first_target
    old_frontiers = tuple(jnp.asarray(rank[:, :frontier_width]) for rank in parents)
    old_history = RankHistoryStore(world_size=ranks)
    current = PublishedBeamDepth(0, old_frontiers, (2, 2), old_history)
    retained = commit_final_publication(
        current, frontier_by_rank=tuple(result.frontier), history_by_rank=tuple(result.history),
        target_counts=targets, common_error=result.error, completed_work=result, move_count=2,
    )
    assert retained is current
    assert retained.history is old_history
    np.testing.assert_array_equal(retained.frontiers, parents[:, :, :frontier_width])


@pytest.mark.parametrize('response_fault, history_fields, deferred', [
    ('none', 5, False), ('duplicate', 5, False), ('out-of-range', 5, False),
    ('none', 1, False), ('duplicate', 1, False),
    pytest.param('none', 1, True, id='deferred-success'),
    pytest.param('duplicate', 1, True, id='deferred-duplicate'),
])
def test_request_history_preserves_owner_birth_and_destination(monkeypatch, response_fault,
                                                               history_fields, deferred):
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    import tpu_beam_search.beam_final_materialization_round as round_module
    from tpu_beam_search.beam_checked_history_export import make_sharded_checked_history_export
    from tpu_beam_search.beam_final_depth import _rank_local_array
    from tpu_beam_search.beam_final_materialization_epochs import make_final_materialization_epochs
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states
    from tpu_beam_search.beam_final_streaming_agreement import make_final_streaming_agreement
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore, reconstruct_history
    from tpu_beam_search.beam_solution import replay_move_sequence

    devices = jax.devices('cpu')[:3]
    if len(devices) < 3:
        pytest.skip('requires three CPU devices for interpreted TPU DMA')
    mesh = Mesh(np.asarray(devices), ('core',))
    ranks, capacity = mesh.size, 128
    state_len, wire_width, frontier_width = 150, 256, 160
    interpret = pltpu.InterpretParams(detect_races=True)
    target_counts = jnp.array([0, 0, 2], jnp.uint32)
    zero = np.zeros((ranks, 1, 128), np.uint32)
    controls = np.zeros((ranks, 2, 128), np.uint32)
    marks = np.zeros((ranks, 1, capacity), np.uint32)
    state = round_module.FinalMaterializationState(
        np.full((ranks, capacity, frontier_width), 99, np.uint8),
        np.zeros((ranks, 1, history_fields, 128), np.uint32),
        marks, controls, marks, controls, zero,
    )
    parents = np.full((ranks, 2, wire_width), 231, np.uint8)
    for birth in range(ranks):
        for parent in range(2):
            parents[birth, parent, :state_len] = (
                np.arange(state_len) * (birth + 3) + 41 * birth + 13 * parent
            ).astype(np.uint8)
    generators = np.tile(np.arange(wire_width, dtype=np.int32), (2, 1))
    generators[1, :state_len] = np.roll(generators[1, :state_len], -7)

    requests = np.zeros((ranks, 4, 128), np.uint32)
    intervals = np.zeros((ranks, 3, 128), np.uint32)
    # Owner 0 requests birth rank 1 to return a child to rank 2, slot 0.
    requests[0, :, 0] = [1, 0, 0, 2 | (1 << 16)]
    intervals[0, 1, 1] = 1
    # Owner 1 requests a child whose birth and destination are both rank 2.
    requests[1, :, 0] = [0, 0, 1, 2]
    intervals[1, 1, 2] = 1
    # No precomputed history is available: both records must come from requests.
    prepared = (requests, intervals, None, np.zeros_like(intervals), zero)

    if response_fault != 'none':
        make_exchange = round_module.make_final_response_chunk_call
        bad_target = 1 if response_fault == 'duplicate' else 2

        def corrupt_response_exchange(*args, **kwargs):
            exchange = make_exchange(*args, **kwargs)

            def call(grouped, intervals, error, chunk):
                wire, status = exchange(grouped, intervals, error, chunk)
                # Corrupt only the returned target after actual interpreted
                # RDMA and request validation. Keep the history footer intact.
                encoded = ((jnp.uint32(bad_target)
                            >> (jnp.arange(4, dtype=jnp.uint32) * 8)) & 255).astype(jnp.uint8)
                changed = wire.at[0, state_len:state_len + 4].set(encoded)
                wire = jnp.where((lax.axis_index('core') == 2) & (status[0, 0] != 0),
                                 changed, wire)
                return wire, status

            return call

        monkeypatch.setattr(round_module, 'make_final_response_chunk_call',
                            corrupt_response_exchange)

    if deferred:
        def unexpected_epoch_materialization(*args, **kwargs):
            raise AssertionError('compact delivery must defer local materialization')

        monkeypatch.setattr(round_module, 'pallas_materialize_local_final',
                            unexpected_epoch_materialization)
        epochs = make_final_materialization_epochs(
            mesh, state_len=state_len, move_count=2, direct_local=True,
            history_from_requests=True, request_capacity=128, history_capacity=128,
            interpret=interpret)
    else:
        round_call = round_module.make_final_materialization_round(
            mesh, state_len=state_len, move_count=2, direct_local=True,
            history_from_requests=True, interpret=interpret)
        finish = make_final_streaming_agreement(mesh, interpret=interpret)

    @jax.jit
    @jax.shard_map(
        mesh=mesh, in_specs=(P('core'), P('core'), P('core'), P(), P()),
        out_specs=(P('core'), P('core')), check_vma=False,
    )
    def run(state, parents, prepared, generators, target_counts):
        local_state = jax.tree.map(lambda value: value[0], state)
        local_prepared = jax.tree.map(lambda value: value[0], prepared)
        local_count = target_counts[lax.axis_index('core')][None]
        if deferred:
            result, _, _ = epochs(local_state, parents[0], generators, local_prepared,
                                  target_counts, local_count)
            common = result.error
        else:
            result = round_call(local_state, parents[0], generators, local_prepared,
                                target_counts, jnp.zeros((1,), jnp.uint32))
            common, _, _ = finish(result.response_marks, result.response_control,
                                  result.history_marks, result.history_control,
                                  local_count, result.error)
        return jax.tree.map(lambda value: value[None], result), common[None]

    result, common = jax.block_until_ready(run(
        state, parents, prepared, generators, target_counts))
    assert isinstance(result, round_module.FinalMaterializationState)
    export = make_sharded_checked_history_export(mesh, move_count=2)
    records, invalid = export(result.history, target_counts,
                              jnp.array([[2, 0]] * ranks, jnp.uint32))
    old_history = RankHistoryStore(world_size=ranks)
    current = PublishedBeamDepth(0,
        tuple(jnp.asarray(rank[:, :frontier_width]) for rank in parents),
        (2, 2, 2), old_history)
    published = commit_final_epoch_states(current,
        states_by_rank=tuple(jax.tree.map(lambda v: _rank_local_array(v, mesh, rank), result)
                             for rank in range(ranks)),
        target_counts=target_counts, move_count=2,
        history_by_rank=tuple(_rank_local_array(records, mesh, rank) for rank in range(ranks)),
        history_validation_error=invalid, mesh=mesh)
    expected_frontier = np.asarray(state.frontier).copy()
    expected_frontier[2, 1] = 0
    expected_frontier[2, 1, :state_len] = parents[2, 0, :state_len]

    if response_fault == 'none':
        expected_frontier[2, 0] = 0
        expected_frontier[2, 0, :state_len] = parents[1, 1, generators[1, :state_len]]
        expected_history = np.zeros_like(state.history)
        if history_fields == 1:
            expected_history[2, 0, 0, :2] = [0xA0400001, 0xC8000000]
        else:
            expected_history[2, 0, :, 0] = [1, 0, (1 << 16) | 1, 0, 1]
            expected_history[2, 0, :, 1] = [0, 0, (2 << 16) | (1 << 8), 1, 1]
        expected_marks = np.zeros_like(marks)
        expected_marks[2, 0, :2] = 1
        np.testing.assert_array_equal(result.frontier, expected_frontier)
        np.testing.assert_array_equal(result.history, expected_history)
        np.testing.assert_array_equal(result.response_marks, expected_marks)
        np.testing.assert_array_equal(result.history_marks, expected_marks)
        np.testing.assert_array_equal(result.response_control[:, 0, 0], [0, 0, 2])
        np.testing.assert_array_equal(result.history_control[:, 0, 0], [0, 0, 2])
        assert not np.asarray(result.error).any()
        assert not np.asarray(common).any()

        assert published.history.read_entry(2, 0, 0) == HistoryEntry(1, 0x10001)
        assert published.history.read_entry(2, 0, 1) == HistoryEntry(0, 0x20100)
        path = reconstruct_history(HistoryEntry(0, 0x20000), depth=2, world_size=ranks,
                                   move_count=2, read_entry=published.history.read_entry)
        assert path.parent_indices == (1, 0)
        assert replay_move_sequence(parents[1, 1, :state_len], generators[:, :state_len],
                                    path.moves, expected_frontier[2, 0, :state_len]).reached_goal
        stored_parents, stored_routes = published.history._layers[2][0]
        assert stored_parents.tobytes() == np.asarray([1, 0], np.uint64).tobytes()
        assert stored_routes.tobytes() == np.asarray([0x10001, 0x20100], np.uint32).tobytes()
        return

    np.testing.assert_array_equal(result.error[:, 0, 0], [1, 1, 1])
    np.testing.assert_array_equal(common[:, 0, 0], [1, 1, 1])
    # A late bad response prevents deferred writes. A direct local birth
    # may already exist in private scratch. Publication retains the old depth.
    np.testing.assert_array_equal(result.frontier, state.frontier if deferred else expected_frontier)
    reason = 7 if response_fault == 'duplicate' else 4
    witnesses = np.asarray([result.response_control[2, 1], result.history_control[2, 1]])
    assert np.any((witnesses[:, 2] == bad_target) & (witnesses[:, 3] == reason))
    assert bool(invalid)
    assert published is current and published.history is old_history
    np.testing.assert_array_equal(published.frontiers, parents[:, :, :frontier_width])
