from types import SimpleNamespace
import numpy as np
import jax.numpy as jnp
import pytest


def test_history_epochs_preserve_parent64_and_reject_duplicate_batch():
    from tpu_beam_search.beam_final_history_consumer import make_final_history_consumer
    call=make_final_history_consumer(SimpleNamespace(size=1),move_count=24,interpret=True)
    history=jnp.zeros((2,5,128),jnp.uint32)
    seen=jnp.zeros((1,256),jnp.uint32)
    coverage=jnp.zeros((2,128),jnp.uint32)
    common=jnp.zeros((1,128),jnp.uint32)
    status=jnp.zeros((2,128),jnp.uint32).at[0,0].set(3)
    records=np.zeros((5,128),np.uint32)
    records[:,:3]=np.asarray([[0xffffffff,17,23,128,1],
                             [4,0x80000000,0xab07,127,1],
                             [55,23,9,255,1]],np.uint32).T
    records[:,3:]=np.asarray([[119,27,1,128,1]],np.uint32).T
    history,seen,coverage,common=call(history,seen,coverage,jnp.asarray(records),
        status,jnp.array([256],jnp.uint32),common)
    expected=np.zeros((2,5,128),np.uint32)
    for target,row in zip((128,127,255),records[:,:3].T,strict=True):
        expected[target//128,:,target%128]=row
    np.testing.assert_array_equal(history,expected)
    assert not np.asarray(common).any()
    records[:,0]=[37,19,23,1,1]
    history,seen,coverage,common=call(history,seen,coverage,jnp.asarray(records),
        status.at[0,0].set(1),jnp.array([256],jnp.uint32),common)
    expected[0,:,1]=records[:,0]
    np.testing.assert_array_equal(history,expected)
    assert int(coverage[0,0])==4 and not np.asarray(common).any()

    records[:,0]=[99,0,2,0,1]
    records[:,1]=[88,0,1,128,1]
    history,seen,coverage,common=call(history,seen,coverage,jnp.asarray(records),
        status.at[0,0].set(2),jnp.array([256],jnp.uint32),common)
    np.testing.assert_array_equal(history,expected)
    assert int(common[0,0])==1
    np.testing.assert_array_equal(coverage[1,:4],[1,1,128,7])


@pytest.mark.parametrize('route,valid',[(24,1),(1<<16,1),(0,0),(0,2)])
def test_invalid_history_metadata_cannot_mark_or_store(route,valid):
    from tpu_beam_search.beam_final_history_consumer import make_final_history_consumer
    call=make_final_history_consumer(SimpleNamespace(size=1),move_count=24,interpret=True)
    records=jnp.zeros((5,128),jnp.uint32).at[2,0].set(route).at[4,0].set(valid)
    history,seen,coverage,common=call(jnp.zeros((1,5,128),jnp.uint32),
        jnp.zeros((1,128),jnp.uint32),jnp.zeros((2,128),jnp.uint32),records,
        jnp.zeros((2,128),jnp.uint32).at[0,0].set(1),
        jnp.array([1],jnp.uint32),jnp.zeros((1,128),jnp.uint32))
    assert not np.asarray(history).any() and not np.asarray(seen).any()
    assert int(common[0,0])==1 and int(coverage[1,0])==1


def test_compact_history_write_rejects_unrepresentable_parent_without_partial_store():
    from tpu_beam_search.beam_final_history_consumer import make_final_history_consumer

    call = make_final_history_consumer(SimpleNamespace(size=1), move_count=30, interpret=True)
    scratch = jnp.zeros((1, 1, 128), jnp.uint32)
    seen = jnp.zeros((1, 128), jnp.uint32)
    coverage = jnp.zeros((2, 128), jnp.uint32)
    status = coverage.at[0, 0].set(2)
    records = jnp.zeros((5, 128), jnp.uint32)
    records = records.at[:, 0].set(jnp.array([0, 0, 0, 0, 1], jnp.uint32))
    for low, high in ((1 << 22, 0), (0, 1), (0x80000000, 0)):
        invalid = records.at[:, 1].set(jnp.array([low, high, 29, 1, 1], jnp.uint32))
        history, marks, _, common = call(scratch, seen, coverage, invalid, status,
                                        jnp.array([2], jnp.uint32), seen)
        assert int(common[0, 0]) == 1
        assert not np.asarray(history).any() and not np.asarray(marks).any()

    records = records.at[:, 1].set(jnp.array([(1 << 22) - 1, 0, 29, 1, 1], jnp.uint32))
    history, _, _, common = call(scratch, seen, coverage, records, status,
                                  jnp.array([2], jnp.uint32), seen)
    assert not np.asarray(common).any()
    np.testing.assert_array_equal(history[0, 0, :3], [0x80000000, 0x877FFFFF, 0])


def test_tiled_history_exports_target_order_without_narrowing_parent():
    from tpu_beam_search.beam_final_history_consumer import pallas_history_tiles_to_soa
    history=np.zeros((2,5,128),np.uint32)
    history[0,:,127]=[1,9,23,127,1]
    history[1,:,0]=[0xffffffff,17,7,128,1]
    actual=pallas_history_tiles_to_soa(jnp.asarray(history),interpret=True)
    expected=np.zeros((5,256),np.uint32)
    expected[:,127]=[1,9,23,127,1]
    expected[:,128]=[0xffffffff,17,7,128,1]
    np.testing.assert_array_equal(actual,expected)


def test_sharded_history_export_wraps_each_rank_local_pallas_copy():
    import jax
    from jax.sharding import Mesh
    from tpu_beam_search.beam_final_history_consumer import (
        make_sharded_history_tiles_to_soa,
    )

    mesh=Mesh(np.asarray(jax.devices()[:1],dtype=object),('core',))
    history=np.zeros((1,2,5,128),np.uint32)
    history[0,0,:,127]=[1,9,23,127,1]
    history[0,1,:,0]=[0xffffffff,17,7,128,1]
    actual=make_sharded_history_tiles_to_soa(mesh,interpret=True)(
        jnp.asarray(history))
    expected=np.zeros((1,5,256),np.uint32)
    expected[0,:,127]=[1,9,23,127,1]
    expected[0,:,128]=[0xffffffff,17,7,128,1]
    np.testing.assert_array_equal(actual,expected)
