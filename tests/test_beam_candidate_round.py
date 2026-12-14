from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_beam_stream_round import inputs
from test_beam_k1_neighborhood import inputs as puzzle_inputs


def fixture(bank_capacity=None):
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    stream,*_,beam,force,neutral = inputs()
    if bank_capacity is not None:
        a = jnp.zeros((stream.a.shape[0],stream.a.shape[1],bank_capacity),
                      stream.a.dtype)
        b = jnp.zeros((stream.b.shape[0],stream.b.shape[1],bank_capacity),
                      stream.b.dtype)
        stream = stream._replace(a=a,b=b)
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


def factory(mesh=1,interpret=True,**capacity_options):
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    return make_candidate_round_call(SimpleNamespace(size=mesh),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        score_scale=1,score_max_q=7.0,
        interpret=interpret,**capacity_options)


def test_s2_solved_and_streams_round_then_stop_blocks_new_parents():
    state,args = fixture()
    call = factory()
    first,jobs = call(state,*args)
    assert int(first.error[0,0]) == 0 and int(first.stop[0,0]) == 1
    assert int(first.solved_control[0,0]) == 1
    assert int(first.solved_control[2,0]) == 1
    assert int(jobs[0,0,0]) == 1
    assert int(first.streams.controls[0,0,0]) > 0
    second,_ = call(first,*args)
    np.testing.assert_array_equal(second.solved,first.solved)
    np.testing.assert_array_equal(second.solved_control,first.solved_control)
    np.testing.assert_array_equal(second.streams.a,first.streams.a)
    np.testing.assert_array_equal(second.streams.b,first.streams.b)
    assert int(second.stop[0,0]) == 1 and int(second.error[0,0]) == 0


def test_late_common_stream_error_discards_only_current_ring_solved_hits(monkeypatch):
    import tpu_beam_search.beam_candidate_round as candidate_round

    def fail_after_stream(state,words,payload,count,beam,force,neutral,
                          valid_mask=None,terminal_stop=None):
        error=jnp.zeros((1,128),jnp.uint32).at[0,0].set(1)
        jobs=jnp.zeros((state.controls.shape[0],2,128),jnp.uint32)
        return state,error,jobs

    monkeypatch.setattr(candidate_round,'make_stream_round_call',
                        lambda *args,**kwargs: fail_after_stream)
    state,args=fixture()
    prior_arena=state.solved.at[:,0].set(jnp.arange(10,dtype=jnp.uint32)+70)
    prior_control=state.solved_control.at[0,0].set(1).at[2,0].set(1)
    state=state._replace(solved=prior_arena,solved_control=prior_control)
    call=factory()
    batch=call.produce(*args[:8])

    failed,_=call.consume(state,batch,*args[8:])

    assert int(failed.error[0,0]) == 1 and int(failed.stop[0,0]) == 1
    np.testing.assert_array_equal(failed.solved,prior_arena)
    np.testing.assert_array_equal(failed.solved_control,prior_control)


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


def test_fixed_score_key_out_of_bins_fails_closed_before_s3_append():
    state,args = fixture()
    args = list(args)
    args[5] = jnp.zeros((1,128),jnp.uint32).at[0,0].set(8)
    out,jobs = factory()(state,*args)

    assert int(out.error[0,0]) == 1 and int(out.stop[0,0]) == 1
    assert int(out.streams.controls[0,7,0]) != 0
    np.testing.assert_array_equal(out.streams.a,state.streams.a)
    np.testing.assert_array_equal(out.streams.b,state.streams.b)
    assert not np.asarray(jobs).any()


def test_fixed_score_key_sentinel_in_empty_rank_is_not_a_live_range_error():
    call = factory()
    _,args = fixture()
    parents,generators,central,zobrist,_,_,parent_base,payload_base = args[:8]
    empty_count = jnp.asarray([0],jnp.uint32)
    keys = jnp.full((1,128),0xffffffff,jnp.uint32)

    batch = call.produce_slot(
        parents,generators,central,zobrist,empty_count,keys,
        parent_base,payload_base)

    assert int(batch.count[0]) == 0
    assert int(batch.error[0,0]) == 0
    assert int(batch.error[1,0]) == 0xffffffff


def test_split_producer_consumer_matches_serial_candidate_round():
    state,args = fixture()
    call = factory()
    assert callable(getattr(call, 'produce', None))
    assert callable(getattr(call, 'consume', None))

    serial,jobs = call(state,*args)
    batch = call.produce(*args[:8])
    split,split_jobs = call.consume(state,batch,*args[8:])
    for actual,expected in zip(jax.tree.leaves(split),jax.tree.leaves(serial),strict=True):
        np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(split_jobs,jobs)


def test_split_consumer_drops_speculative_batch_after_stop():
    state,args = fixture()
    call = factory()
    stopped,_ = call(state,*args)
    speculative = call.produce(*args[:8])

    after,jobs = call.consume(stopped,speculative,*args[8:])
    for actual,expected in zip(jax.tree.leaves(after),jax.tree.leaves(stopped),strict=True):
        np.testing.assert_array_equal(actual,expected)
    assert not np.asarray(jobs).any()


def test_s2_batch_pads_to_bulk_capacity_with_neutral_tail():
    state,args = fixture()
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8192,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=256)

    batch = call.produce(*args[:8])
    assert batch.words.shape == (8,256)
    neutral = np.zeros((8,128),np.uint32)
    neutral[6] = np.uint32(0xffffffff)
    np.testing.assert_array_equal(batch.words[:,128:],neutral)
    np.testing.assert_array_equal(batch.payload[:,128:],0)
    np.testing.assert_array_equal(batch.found[:,128:],0)
    np.testing.assert_array_equal(batch.solution_hashes[:,128:],0)
    np.testing.assert_array_equal(batch.suffix_ids[:,128:],0)


def test_candidate_round_consumes_a_bulk_s3_batch():
    state,args = fixture()
    args = list(args)
    args[0] = jnp.tile(args[2],(128,1))
    args[4] = jnp.array([128],jnp.uint32)
    args[5] = jnp.ones((1,256),jnp.uint32)
    args[11] = jnp.zeros((8,256),jnp.uint32).at[6].set(0xffffffff)
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=256)

    batch = call.produce(*args[:8])
    assert batch.words.shape == (8,256)
    assert int(batch.count[0]) == 256
    updated,_ = call.consume(state,batch,*args[8:])
    assert int(updated.error[0,0]) == 0


def test_ring_validity_error_reaches_common_fatal_before_s3_writes():
    state,args = fixture()
    call = factory()
    batch = call.produce(*args[:8])
    valid_mask = jnp.ones((1,batch.words.shape[1]),jnp.uint32)
    validity_error = jnp.zeros((2,128),jnp.uint32)
    validity_error = validity_error.at[0,0].set(1).at[1,0].set(17)

    failed,_ = call.consume(
        state,batch,*args[8:],valid_mask=valid_mask,
        validity_error=validity_error)

    assert int(failed.error[0,0]) == 1 and int(failed.stop[0,0]) == 1
    np.testing.assert_array_equal(failed.streams.a,state.streams.a)
    np.testing.assert_array_equal(failed.streams.b,state.streams.b)


def _ring_producer_inputs(payload_ring_base=0):
    _,args = fixture()
    _,generators,central,zobrist = args[:4]
    move_count = generators.shape[0]
    parents_per_slot = 128//move_count
    parents = jnp.tile(central[None,None,:],(2,parents_per_slot,1))
    counts = jnp.array([[2],[3]],jnp.uint32)
    scores = jnp.full((2,parents_per_slot,move_count),1.5/1024.0,jnp.float32)
    bases = jnp.array([[0,0],[2,0]],jnp.uint32)
    payload_base = jnp.array([payload_ring_base],jnp.uint32)
    return parents,generators,central,zobrist,counts,scores,bases,payload_base


def test_per_slot_producer_builds_one_globally_scanned_candidate_ring():
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=256,score_max_q=7/1024)

    producer_inputs = _ring_producer_inputs()
    moves = producer_inputs[1].shape[0]
    ring = call.produce_ring(*producer_inputs)
    assert ring.batch.words.shape == (8,256)
    assert int(ring.batch.count[0]) == 256
    assert int(ring.live_count[0,0]) == 5*moves
    assert int(ring.error[0,0]) == 0
    expected = list(range(2*moves))+list(range(128,128+3*moves))
    np.testing.assert_array_equal(np.flatnonzero(np.asarray(ring.valid_mask)[0]),expected)
    np.testing.assert_array_equal(
        np.asarray(ring.batch.payload)[0,128:128+3*moves],
        np.arange(128,128+3*moves,dtype=np.uint32))

    implicit = call.produce_ring(*producer_inputs, emit_payload=False)
    expected_implicit = ring._replace(batch=ring.batch._replace(payload=None))
    assert implicit.batch.payload is None
    for actual, expected in zip(jax.tree.leaves(implicit),
                                jax.tree.leaves(expected_implicit), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_uint32_replay_keys_flow_through_fixed_ring_slots_unchanged():
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8192,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=256)
    inputs = list(_ring_producer_inputs())
    parents, generators, central, zobrist, counts, _, bases, payload_base = inputs
    moves = generators.shape[0]
    keys = jnp.arange(
        parents.shape[0] * parents.shape[1] * moves,
        dtype=jnp.uint32).reshape(parents.shape[0], parents.shape[1], moves) + 10
    inputs[5] = keys

    ring = call.produce_ring(*inputs)
    positions = np.flatnonzero(np.asarray(ring.valid_mask)[0])
    expected = np.concatenate((
        np.asarray(keys[0, :2]).reshape(-1),
        np.asarray(keys[1, :3]).reshape(-1),
    ))
    np.testing.assert_array_equal(np.asarray(ring.batch.words)[6, positions], expected)
    assert int(ring.error[0, 0]) == 0


def test_stream1_scorer_is_called_for_each_slot_before_ring_s2():
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=256,score_max_q=7/1024)
    inputs = _ring_producer_inputs()
    parents,generators,central,zobrist,counts,_,bases,payload_base = inputs
    move_count = generators.shape[0]
    scorer_calls = []

    def score_slot(states,weight):
        scorer_calls.append(states.shape)
        return jnp.full((states.shape[0],move_count),weight,jnp.float32)

    ring = call.produce_scored_ring(
        parents,score_slot,jnp.asarray(1.5/1024.0,jnp.float32),
        generators,central,zobrist,counts,bases,payload_base)

    assert scorer_calls == [parents.shape[1:],parents.shape[1:]]
    np.testing.assert_array_equal(
        np.asarray(ring.batch.words)[6,:4],np.full(4,2,np.uint32))
    assert int(ring.live_count[0,0]) == 5*move_count


def test_frontier_ring_adapter_preserves_partial_slot_parent_and_payload_bases():
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    from tpu_beam_search.beam_external_sort import pallas_external_stream3_dedup

    _,args = fixture()
    _,generators,central,zobrist = args[:4]
    move_count = generators.shape[0]
    parents_per_slot = 128//move_count
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=256,score_max_q=7/1024)
    frontier = jnp.tile(central[None, :], (4 * parents_per_slot, 1))

    def produce(**options):
        ring, inputs = call.produce_frontier_ring(
            frontier, jnp.asarray([3 * parents_per_slot + 1], jnp.uint32),
            jnp.asarray([1], jnp.uint32), lambda states, _: jnp.zeros(
                (states.shape[0], move_count), jnp.float32), jnp.zeros((), jnp.float32),
            generators, central, zobrist, parents_per_slot=parents_per_slot,
            slot_count=2, **options)
        np.testing.assert_array_equal(inputs.parent_counts[:, 0], [parents_per_slot, 1])
        np.testing.assert_array_equal(inputs.parent_bases,
                                      [[2 * parents_per_slot, 0], [3 * parents_per_slot, 0]])
        assert int(ring.live_count[0, 0]) == 128 + move_count
        assert int(ring.error[0, 0]) == 0
        return ring

    absolute = produce()
    relative = produce(ring_relative_payload=True)
    live = np.asarray(relative.valid_mask[0], dtype=bool)
    np.testing.assert_array_equal(absolute.batch.words, relative.batch.words)
    np.testing.assert_array_equal(relative.batch.payload[0, live], np.flatnonzero(live))
    np.testing.assert_array_equal(absolute.batch.payload[0, live], np.flatnonzero(live) + 256)

    def dedup(ring):
        return pallas_external_stream3_dedup(
            ring.batch.words, ring.batch.payload, ring.batch.count, jnp.array([7], jnp.uint32),
            valid_mask=ring.valid_mask, interpret=True)

    winners, count = dedup(relative)
    absolute_winners, absolute_count = dedup(absolute)
    np.testing.assert_array_equal(winners, absolute_winners)
    np.testing.assert_array_equal(count, absolute_count)
    assert int(count[0, 0]) == move_count
    np.testing.assert_array_equal(winners[4, :move_count], [2 * parents_per_slot] * move_count)
    np.testing.assert_array_equal(winners[5, :move_count], [0] * move_count)
    np.testing.assert_array_equal(np.sort(winners[7, :move_count]), np.arange(move_count))


def test_real_pallas_stream1_scores_flow_into_s2_and_one_candidate_ring():
    from test_stream1_inference import tiny_architecture,tiny_weights
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    from tpu_beam_search.stream1_inference import (
        make_jitted_stream1_inference,
        stream1_reference_inference,
    )

    architecture = tiny_architecture()
    weights = tiny_weights()
    infer = make_jitted_stream1_inference(
        architecture,backend='pallas',interpret=True,bm=128,
        bk_input=2,bn_input=2,bk_hidden=2,bn_hidden=2,
        bk_residual=2,bn_residual=2,bk_output=2,bn_output=2)
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=300*1024+1,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=1024)

    central = jnp.asarray([0,1,2,0],jnp.uint8)
    generators = jnp.asarray(
        [[1,0,2,3],[0,2,1,3],[0,1,3,2]],jnp.int32)
    zobrist = jnp.zeros((4,12),jnp.uint32)
    parents = jnp.tile(central[None,None,:],(2,128,1))
    parents = parents.at[0,0,:].set(jnp.asarray([0,2,1,0],jnp.uint8))
    parents = parents.at[0,1,:].set(jnp.asarray([2,1,0,0],jnp.uint8))
    parents = parents.at[1,0,:].set(jnp.asarray([1,0,2,0],jnp.uint8))
    counts = jnp.asarray([[2],[1]],jnp.uint32)
    bases = jnp.asarray([[0,0],[2,0]],jnp.uint32)
    payload_base = jnp.asarray([0],jnp.uint32)

    ring = call.produce_scored_ring(
        parents,infer,weights,generators,central,zobrist,counts,bases,payload_base)

    expected_indices = np.asarray(list(range(6))+list(range(384,387)))
    np.testing.assert_array_equal(
        np.flatnonzero(np.asarray(ring.valid_mask)[0]),expected_indices)
    assert int(ring.live_count[0,0]) == 9
    expected_scores = []
    for slot,parent_count in enumerate((2,1)):
        scores = stream1_reference_inference(parents[slot],weights,architecture)
        keys = np.rint(np.clip(np.asarray(scores,dtype=np.float32),0,300)*1024).astype(np.uint32)
        expected_scores.extend(keys[:parent_count].reshape(-1).tolist())
    actual_scores = np.asarray(ring.batch.words)[6,expected_indices]
    np.testing.assert_array_equal(actual_scores,np.asarray(expected_scores,np.uint32))


def test_per_slot_producer_catches_payload_base_wrap_before_any_ring_admission():
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=256,score_max_q=7/1024)

    for emit_payload in (True, False):
        ring = call.produce_ring(*_ring_producer_inputs(0xFFFFFFF7),
                                 emit_payload=emit_payload)
        assert int(ring.error[0,0]) != 0
        assert int(ring.live_count[0,0]) == 0
        assert int(ring.batch.count[0]) == 256
        assert not np.asarray(ring.valid_mask).any()
        assert not np.asarray(ring.batch.found).any()


def test_ring_consumer_admits_the_completed_ring_through_one_candidate_round():
    from dataclasses import replace
    from test_stream1_inference import tiny_architecture,tiny_weights
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    from tpu_beam_search.stream1_inference import make_jitted_stream1_inference
    state,args = fixture()
    architecture=replace(tiny_architecture(),MOVE_COUNT=2)
    weights=tiny_weights()._replace(output=tiny_weights().output._replace(
        weight=tiny_weights().output.weight[:,:2],
        bias=tiny_weights().output.bias[:2]))
    infer=make_jitted_stream1_inference(architecture,backend='pallas',
        interpret=True,bm=64,bk_input=2,bn_input=2,bk_hidden=2,bn_hidden=2,
        bk_residual=2,bn_residual=2,bk_output=2,bn_output=2)
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,candidate_capacity=256,score_max_q=7/1024)
    pool = call.make_outer_ring_pool(1)
    central=jnp.asarray([0,1,2,0],jnp.uint8)
    generators=jnp.asarray(
        [[1,0,2,3],[0,2,1,3]],jnp.int32)
    zobrist=jnp.asarray(np.random.default_rng(4201).integers(
        0,2**32,size=(4,12),dtype=np.uint32))
    frontier=jnp.tile(central[None,:],(256,1))
    frontier=frontier.at[0,:].set(jnp.asarray([0,2,1,0],jnp.uint8))
    frontier=frontier.at[1,:].set(jnp.asarray([2,1,0,0],jnp.uint8))
    frontier=frontier.at[64,:].set(jnp.asarray([1,0,2,0],jnp.uint8))
    frontier=frontier.at[128,:].set(jnp.asarray([2,1,0,0],jnp.uint8))
    neutral = jnp.zeros((8,256),jnp.uint32).at[6].set(jnp.uint32(0xffffffff))

    updated,ring_jobs = call.run_frontier_depth(
        pool,state,frontier,(129,),0,infer,weights,generators,central,zobrist,
        parents_per_slot=64,slot_count=2,depth=args[8],beam=args[9],
        force=args[10],neutral=neutral)

    assert int(updated.error[0,0]) == 0
    inserted = int(np.asarray(updated.streams.controls[:,0:4,0]).sum())
    assert 0 < inserted <= 258
    assert len(ring_jobs)==2
    assert all(slot_state=='Free' for _,slot_state in pool.snapshot())


def test_candidate_round_quantizes_float_scores_before_s2_and_rejects_nonfinite():
    state,args = fixture()
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    call = make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        interpret=True,score_max_q=7/1024)

    moves = args[1].shape[0]
    raw = np.zeros((args[0].shape[0],moves),np.float32)
    raw.reshape(-1)[:] = [-1.0,0.0,1.5/1024.0,2.5/1024.0]
    valid = call.produce(*args[:5],jnp.asarray(raw),*args[6:8])
    np.testing.assert_array_equal(np.asarray(valid.words[6,:4]),
                                  np.array([0,0,2,2],np.uint32))
    assert int(valid.error[0,0]) == 0 and int(valid.count[0]) == 2*moves

    raw[0,1] = np.nan
    invalid = call.produce(*args[:5],jnp.asarray(raw),*args[6:8])
    assert int(invalid.error[0,0]) == 1
    assert int(invalid.error[1,0]) == 1
    assert int(invalid.count[0]) == 0
    rejected,_ = call.consume(state,invalid,*args[8:12])
    assert int(rejected.error[0,0]) == 1 and int(rejected.stop[0,0]) == 1
    np.testing.assert_array_equal(rejected.streams.a,state.streams.a)
    np.testing.assert_array_equal(rejected.streams.b,state.streams.b)


def test_eight_rank_candidate_round_traces_without_host_counts():
    # Reserve 128 local candidates plus the full 7-peer incoming envelope.
    state,args = fixture(bank_capacity=1024)
    trace = jax.make_jaxpr(
        factory(8,False,max_live_candidates=128,bank_capacity=1024),
        axis_env=[('core',8)])(state,*args)
    assert len(trace.out_avals) == 15
    # One shared solved/admission vote, followed by the independent append
    # transaction and S4-completion votes. Pressure-path votes stay nested.
    votes = [eqn.invars[0].aval.shape for eqn in trace.jaxpr.eqns
             if eqn.primitive.name == 'pmax']
    assert votes == [(2,), (), ()]


def test_fused_solved_admission_matches_scalar_votes_across_cpu_ranks(monkeypatch):
    from jax.sharding import Mesh, PartitionSpec as P
    import tpu_beam_search.beam_candidate_round as candidate_round
    from tpu_beam_search.beam_stream3_preflight import make_stream3_preflight_call
    from tpu_beam_search.beam_types import pack_candidates

    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('requires two CPU ranks for the common admission vote')
    mesh = Mesh(np.asarray(devices), ('core',))
    state, args = fixture()
    state = state._replace(
        solved=state.solved.at[:, 0].set(jnp.arange(10, dtype=jnp.uint32) + 70))
    preflight = make_stream3_preflight_call(
        mesh, bins=8, candidate_capacity=128, receive_capacity=128,
        max_live_candidates=128, bank_capacity=256, shard_count=1,
        clean_ready_threshold=120, dirty_trigger=1, period=1, interpret=True)

    def stream_boundary(state, words, payload, count, beam, force, neutral,
                        valid_mask=None, terminal_stop=None, agreed_request=None):
        # Retain the production solved and full pressure/periodic preflight.
        # ICI and S4 are outside this two-vote boundary fixture.
        state, admitted, error = preflight(
            state, beam, terminal_stop, force=force, agreed_request=agreed_request)
        jobs = jnp.zeros((1, 2, 128), jnp.uint32).at[0, 0, 0].set(admitted)
        return state, error, jobs

    def make_run(fused):
        def streams(*values, **options):
            return stream_boundary(*values, **options)

        if fused:
            streams.preflight_request = preflight.local_request
        monkeypatch.setattr(candidate_round, 'make_stream_round_call',
                            lambda *values, **options: streams)
        call = candidate_round.make_candidate_round_call(
            mesh, bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stop_on_found=True, candidate_capacity=128, receive_capacity=128,
            max_live_candidates=128, bank_capacity=256, shard_count=1,
            score_scale=1, score_max_q=7, interpret=True)

        def local(states, batches, beam):
            local_state = jax.tree.map(lambda x: x[0], states)
            local_batch = jax.tree.map(lambda x: x[0], batches)
            result = call.consume(local_state, local_batch, args[8], beam,
                                  args[10], args[11])
            return jax.tree.map(lambda x: x[None], result)

        return call, jax.jit(jax.shard_map(
            local, mesh=mesh, in_specs=(P('core'), P('core'), P()),
            out_specs=(P('core'), P('core')), check_vma=False))

    _, scalar_run = make_run(False)
    call, fused_run = make_run(True)
    batch = call.produce(*args[:8])
    batches = jax.tree.map(lambda x: jnp.stack((x, x)), batch)
    batches = batches._replace(found=batches.found.at[0].set(0))
    states = jax.tree.map(lambda x: jnp.stack((x, x)), state)
    beam = args[9].at[0, 0].set(10)

    for case in ('goal', 'periodic', 'peer-fatal', 'pressure', 'refused'):
        current, current_batch, current_beam = states, batches, beam
        if case in ('peer-fatal', 'refused'):
            current = current._replace(solved_control=(
                current.solved_control.at[:, 0, 0].set(1).at[:, 2, 0].set(1)))
        if case == 'periodic':
            current = current._replace(streams=current.streams._replace(
                epoch=current.streams.epoch.at[:, 0, 0].set(1)))
        elif case == 'peer-fatal':
            current_batch = batches._replace(error=batches.error.at[0, 0, 0].set(1))
        elif case in ('pressure', 'refused'):
            scores = [0] * (256 if case == 'refused' else 10)
            scores += [7] * (256 - len(scores))
            bank_a = pack_candidates(range(256), range(256), scores, [0] * 256,
                                     capacity=256)
            bank_b = pack_candidates(range(256, 512), range(256, 512),
                                     [0 if case == 'refused' else 7] * 256,
                                     [0] * 256, capacity=256)
            current = current._replace(streams=current.streams._replace(
                a=current.streams.a.at[0, 0].set(bank_a),
                b=current.streams.b.at[0, 0].set(bank_b),
                controls=current.streams.controls.at[0, 0, :2, 0].set(256)))
            if case == 'refused':
                current_beam = beam.at[0, 0].set(512)
        expected = scalar_run(current, current_batch, current_beam)
        actual = fused_run(current, current_batch, current_beam)
        for value, reference in zip(jax.tree.leaves(actual),
                                    jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(value, reference, err_msg=case)
        result, jobs = actual
        fatal = case in ('peer-fatal', 'refused')
        np.testing.assert_array_equal(result.error[:, 0, 0], [fatal, fatal])
        np.testing.assert_array_equal(result.stop[:, 0, 0], [1, 1])
        if fatal:
            np.testing.assert_array_equal(result.solved, current.solved)
            np.testing.assert_array_equal(result.solved_control, current.solved_control)
        else:
            # The newly found goal does not reject this already-admitted ring.
            np.testing.assert_array_equal(jobs[:, 0, 0, 0], [1, 1])
            np.testing.assert_array_equal(result.solved_control[:, 0, 0], [0, 1])
        if case == 'pressure':
            np.testing.assert_array_equal(result.streams.threshold_b[:, :, 0],
                                          [[0, 1], [0, 1]])
            np.testing.assert_array_equal(result.streams.controls[:, 0, :2, 0],
                                          [[10, 0], [0, 0]])


def test_eight_rank_float_score_path_traces_without_host_counts():
    state,args = fixture(bank_capacity=1024)
    args = list(args)
    args[5] = jnp.ones((args[0].shape[0],args[1].shape[0]),jnp.bfloat16)
    trace = jax.make_jaxpr(
        factory(8,False,max_live_candidates=128,bank_capacity=1024),
        axis_env=[('core',8)])(state,*args)
    assert len(trace.out_avals) == 15


def test_frontier_depth_schedules_common_ring_epochs_and_reuses_after_consumer():
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call
    from tpu_beam_search.beam_candidate_ring import CandidateRingBatch
    from tpu_beam_search.beam_stream2_batch import Stream2Batch

    call=make_candidate_round_call(SimpleNamespace(size=1),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        candidate_capacity=256,interpret=False)
    assert callable(call.run_frontier_depth)
    pool=call.make_outer_ring_pool(2)
    ring=CandidateRingBatch(Stream2Batch(
        jnp.zeros((8,256),jnp.uint32),jnp.zeros((1,256),jnp.uint32),
        jnp.asarray([256],jnp.uint32),jnp.zeros((2,128),jnp.uint32),
        jnp.zeros((1,256),jnp.uint32),jnp.zeros((4,256),jnp.uint32),
        jnp.zeros((1,256),jnp.uint32)),jnp.ones((1,256),jnp.uint32),
        jnp.zeros((1,128),jnp.uint32),jnp.zeros((2,128),jnp.uint32))
    produced=[]
    consumed=[]

    def produce(frontier,frontier_count,ring_index,*args,**kwargs):
        produced.append((int(np.asarray(frontier_count)[0]),
                         int(np.asarray(ring_index)[0])))
        return ring,None

    def consume_outer(actual_pool,state,epoch,*args):
        actual_pool.begin_stream3(epoch=epoch)
        jobs=jnp.asarray([epoch],jnp.uint32)
        actual_pool.release_after_consumer(epoch=epoch,completion=(state,jobs))
        consumed.append(epoch)
        return state,jobs

    call.produce_frontier_ring=produce
    call.consume_outer_ring=consume_outer
    frontier=jnp.zeros((600,8),jnp.uint8)
    state=jnp.zeros((1,),jnp.uint32)
    beam=jnp.zeros((2,128),jnp.uint32).at[0,0].set(1)
    force=jnp.zeros((1,),jnp.uint32)
    neutral=jnp.zeros((8,256),jnp.uint32).at[6].set(0xffffffff)
    final,jobs=call.run_frontier_depth(
        pool,state,frontier,(600,),0,lambda states,weights:states,
        jnp.zeros((1,),jnp.float32),jnp.zeros((1,4),jnp.int32),
        jnp.zeros((4,),jnp.uint8),jnp.zeros((4,3),jnp.uint32),
        parents_per_slot=128,slot_count=2,depth=jnp.asarray([0],jnp.uint32),
        beam=beam,force=force,neutral=neutral)

    assert final is state
    assert produced==[(600,0),(600,1),(600,2)]
    assert consumed==[0,1,2]
    assert [int(np.asarray(job)[0]) for job in jobs]==[0,1,2]
    assert all(slot_state=='Free' for _,slot_state in pool.snapshot())


def test_local_frontier_depth_rejects_multi_rank_host_orchestration():
    from tpu_beam_search.beam_candidate_round import make_candidate_round_call

    call = make_candidate_round_call(SimpleNamespace(size=2),bins=8,period=1,
        clean_ready_threshold=120,dirty_trigger=1,stop_on_found=True,
        candidate_capacity=256,interpret=False)
    with np.testing.assert_raises_regex(ValueError, 'sharded frontier scheduler'):
        call.run_frontier_depth(
            None,None,None,None,None,None,None,None,None,None,
            parents_per_slot=128,slot_count=1,depth=None,beam=None,
            force=None,neutral=None)
