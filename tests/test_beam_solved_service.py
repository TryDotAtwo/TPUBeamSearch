from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tpu_beam_search.beam_stream2_batch import Stream2Batch


def fixture():
    words = np.zeros((8,128),np.uint32)
    words[4,:2], words[5,:2] = [0xffffffff,0], [2,3]
    words[7,:2] = [1,0]
    solution = np.zeros((4,128),np.uint32)
    solution[:,:2] = np.array([[10,20],[11,21],[12,22],[13,23]],np.uint32)
    flags = np.zeros((1,128),np.uint32)
    flags[0,:2] = 1
    ids = np.zeros_like(flags)
    ids[0,:2] = [0,7]
    batch = Stream2Batch(*map(jnp.asarray,(words,np.zeros((1,128),np.uint32),
        np.array([2],np.uint32),np.zeros((2,128),np.uint32),flags,solution,ids)))
    return batch, jnp.full((10,128),99,jnp.uint32), jnp.zeros((4,128),jnp.uint32)


def test_solved_service_stores_projected_hash_parent_suffix_and_common_stop():
    from tpu_beam_search.beam_solved_service import make_solved_batch_service
    batch,arena,control = fixture()
    call = make_solved_batch_service(SimpleNamespace(size=1),local_rank=3,
                                    stop_on_found=True,interpret=True)
    out,ctl,error,stop = call(arena,control,batch,jnp.array([8],jnp.uint32),
                            jnp.zeros((1,128),jnp.uint32))
    expected = np.full((10,128),99,np.uint32)
    expected[:,:2] = np.array([[10,20],[11,21],[12,22],[13,23],
        [0xffffffff,0],[2,3],[0,0],[0x30301,0x30300],[8,8],[0,7]],np.uint32)
    np.testing.assert_array_equal(out,expected)
    np.testing.assert_array_equal(np.asarray(ctl)[:,0],[2,0,1,1])
    assert int(error[0,0]) == 0 and int(stop[0,0]) == 1


def test_solved_service_immediate_hits_reuse_candidate_hash_and_zero_suffix():
    from tpu_beam_search.beam_solved_service import make_solved_batch_service

    batch, arena, control = fixture()
    batch = batch._replace(words=batch.words.at[:4].set(batch.solution_hashes),
                           suffix_ids=jnp.zeros_like(batch.suffix_ids))
    compact = batch._replace(solution_hashes=None, suffix_ids=None)
    depth = jnp.array([8], jnp.uint32)
    prior = jnp.zeros((1, 128), jnp.uint32)
    call = make_solved_batch_service(SimpleNamespace(size=1), local_rank=3,
                                    stop_on_found=True, interpret=True)
    expected = call(arena, control, batch, depth, prior)
    actual = call(arena, control, compact, depth, prior)
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, reference)
    np.testing.assert_array_equal(actual[0][:4, :2], batch.words[:4, :2])
    np.testing.assert_array_equal(actual[0][9, :2], [0, 0])


@pytest.mark.parametrize('missing', ['solution_hashes', 'suffix_ids'])
def test_solved_service_requires_solution_planes_as_a_pair(missing):
    from tpu_beam_search.beam_solved_service import make_solved_batch_service

    batch, arena, control = fixture()
    call = make_solved_batch_service(SimpleNamespace(size=1), local_rank=3,
                                    stop_on_found=True, interpret=True)
    with pytest.raises(ValueError, match='must be supplied together'):
        call(arena, control, batch._replace(**{missing: None}),
             jnp.array([8], jnp.uint32), jnp.zeros((1, 128), jnp.uint32))


@pytest.mark.parametrize('immediate', [False, True])
@pytest.mark.parametrize('fault',['counter','batch','prior'])
def test_solved_service_rejects_failed_batch_without_losing_old_records(fault, immediate):
    from tpu_beam_search.beam_solved_service import make_solved_batch_service
    batch,arena,control = fixture()
    if immediate:
        batch = batch._replace(solution_hashes=None, suffix_ids=None)
    prior = jnp.zeros((1,128),jnp.uint32)
    if fault == 'counter': control = control.at[0, :2].set(0xffffffff)
    if fault == 'batch': batch = batch._replace(error=batch.error.at[0,0].set(1))
    if fault == 'prior': prior = prior.at[0,0].set(1)
    call = make_solved_batch_service(SimpleNamespace(size=1),local_rank=0,
                                    stop_on_found=False,interpret=True)
    out,ctl,error,stop = call(arena,control,batch,jnp.array([8],jnp.uint32),prior)
    np.testing.assert_array_equal(out,arena)
    np.testing.assert_array_equal(ctl,control)
    assert int(error[0,0]) == 1 and int(stop[0,0]) == 1


def test_eight_rank_solved_service_traces_control_abi():
    from tpu_beam_search.beam_solved_service import make_solved_batch_service
    batch,arena,control = fixture()
    call = make_solved_batch_service(SimpleNamespace(size=8),local_rank=0,
                                    stop_on_found=True)
    trace = jax.make_jaxpr(call,axis_env=[('core',8)])(
        arena,control,batch,jnp.array([8],jnp.uint32),jnp.zeros((1,128),jnp.uint32))
    assert tuple(a.shape for a in trace.out_avals) == ((10,128),(4,128),(1,128),(1,128))
    assert sum(eqn.primitive.name == 'pmax' for eqn in trace.jaxpr.eqns) == 1


def test_solved_service_prioritizes_peer_fatal_over_local_stop():
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_solved_service import make_solved_batch_service

    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('requires two host devices')
    mesh = Mesh(np.asarray(devices), ('core',))
    call = make_solved_batch_service(mesh, local_rank=None, stop_on_found=True, interpret=True)
    batch, arena, control = fixture()
    rank_batches = jax.tree.map(lambda value: jnp.stack((value, value)), batch)
    rank_batches = rank_batches._replace(found=rank_batches.found.at[0].set(0))
    depth = jnp.array([8], jnp.uint32)

    def local(records, controls, batches):
        rank_batch = jax.tree.map(lambda value: value[0], batches)
        return tuple(value[None] for value in call(
            records[0], controls[0], rank_batch, depth, jnp.zeros((1, 128), jnp.uint32)))

    run = jax.jit(jax.shard_map(
        local, mesh=mesh, in_specs=(P('core'), P('core'), P('core')),
        out_specs=(P('core'),) * 4, check_vma=False))
    arenas, controls = jnp.stack((arena, arena)), jnp.stack((control, control))
    for peer_fatal in (0, 1):
        batches = rank_batches._replace(error=rank_batches.error.at[0, 0, 0].set(peer_fatal))
        records, state, error, stop = run(arenas, controls, batches)
        np.testing.assert_array_equal(records[0], arena)
        np.testing.assert_array_equal(records[1, 7, :2], [0x10101, 0x10100])
        np.testing.assert_array_equal(state[:, 0, 0], [0, 2])
        expected = np.zeros((2, 1, 128), np.uint32)
        expected[:, 0, 0] = peer_fatal
        np.testing.assert_array_equal(error, expected)
        expected[:, 0, 0] = 1
        np.testing.assert_array_equal(stop, expected)


def test_empty_saturated_counter_is_not_wrap_and_inflight_stop_is_preserved():
    from tpu_beam_search.beam_solved_service import make_solved_batch_service
    batch,arena,control = fixture()
    batch = batch._replace(found=jnp.zeros_like(batch.found))
    control = control.at[0, :2].set(0xffffffff).at[3,0].set(1)
    call = make_solved_batch_service(SimpleNamespace(size=1),local_rank=0,
                                    stop_on_found=False,interpret=True)
    out,ctl,error,stop = call(arena,control,batch,jnp.array([8],jnp.uint32),
                            jnp.zeros((1,128),jnp.uint32))
    np.testing.assert_array_equal(out,arena)
    np.testing.assert_array_equal(ctl,control)
    assert int(error[0,0]) == 0 and int(stop[0,0]) == 1


@pytest.mark.parametrize('reduce_first', [True, False])
def test_solved_attempts_carry_without_reusing_prior_slots(reduce_first):
    from tpu_beam_search.beam_depth_driver import extract_solved_records
    from tpu_beam_search.beam_solved_service import make_solved_batch_service

    batch, arena, control = fixture()
    batch = batch._replace(solution_hashes=None, suffix_ids=None)
    retained = jnp.zeros_like(arena).at[8].set(2)
    # A drained graph depth may have many parallel arcs to the goal. Only
    # bounded collection reports storage overflow. Both modes count attempts.
    control = control.at[:, 0].set(jnp.asarray(
        [0xfffffffe, int(not reduce_first), 1, 0], jnp.uint32))
    call = make_solved_batch_service(SimpleNamespace(size=1), local_rank=0,
                                     stop_on_found=False, reduce_first=reduce_first,
                                     interpret=True)
    arena = retained
    for low in (0, 2):
        arena, control, error, stop = call(
            arena, control, batch, jnp.array([2], jnp.uint32), jnp.zeros((1, 128), jnp.uint32))
        assert int(error[0, 0]) == int(stop[0, 0]) == 0
        np.testing.assert_array_equal(arena, retained)
        np.testing.assert_array_equal(control[0, :2], [low, 1])
        solved = extract_solved_records(
            SimpleNamespace(solved=arena[None], solved_control=control[None]),
            max_solution_depth=2, move_count=256, reduce_first=reduce_first)
        assert solved.attempted_by_rank == ((1 << 32) + low,)
        assert solved.overflow_by_rank == (not reduce_first,)
        assert len(solved.hits) == (1 if reduce_first else retained.shape[1])


def test_storage_overflow_counts_inflight_hits_without_overwriting_old_results():
    from tpu_beam_search.beam_solved_service import make_solved_batch_service
    batch,arena,control = fixture()
    control = control.at[0,0].set(127).at[2,0].set(1).at[3,0].set(1)
    call = make_solved_batch_service(SimpleNamespace(size=1),local_rank=0,
                                    stop_on_found=False,interpret=True)
    out,ctl,error,stop = call(arena,control,batch,jnp.array([8],jnp.uint32),
                            jnp.zeros((1,128),jnp.uint32))
    np.testing.assert_array_equal(np.asarray(out)[:,:127],np.asarray(arena)[:,:127])
    np.testing.assert_array_equal(np.asarray(out)[:,127],
        [10,11,12,13,0xffffffff,2,0,1,8,0])
    np.testing.assert_array_equal(np.asarray(ctl)[:,0],[129,1,1,1])
    assert int(error[0,0]) == 0 and int(stop[0,0]) == 1
