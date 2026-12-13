import numpy as np
import jax.numpy as jnp
import pytest


def test_final_compaction_keeps_phase_order_metadata_and_indices():
    from tpu_beam_search.beam_final_compact import pallas_final_compact
    meta = np.arange(8*128,dtype=np.uint32).reshape(8,1,128)
    indices = np.zeros((2,2,1,128),np.uint32)
    valid = np.zeros((2,1,128),np.uint32)
    for phase,slot,index in ((0,9,0xfffffffe),(0,127,0xffffffff),(1,2,0x100000001)):
        valid[phase,0,slot]=1
        indices[phase,:,0,slot]=index&0xffffffff,index>>32
    prior=jnp.zeros((1,128),jnp.uint32)
    packed,error = pallas_final_compact(*map(jnp.asarray,(meta,indices,valid)),
        max_live_count=3,runtime_keep=jnp.zeros((2,128),jnp.uint32).at[0,0].set(3),
        prior_error=prior,interpret=True)
    packed=np.asarray(packed)
    assert not np.asarray(error).any()
    np.testing.assert_array_equal(packed[:8,:3],meta[:,0,[9,127,2]])
    np.testing.assert_array_equal(packed[8:10,:3],[[0xfffffffe,0xffffffff,1],[0,0,1]])
    np.testing.assert_array_equal(packed[10,:3],1)
    np.testing.assert_array_equal(packed[:,3:],0)


def test_three_shards_padding_and_empty_compaction():
    from tpu_beam_search.beam_final_compact import pallas_final_compact
    meta=np.arange(8*3*128,dtype=np.uint32).reshape(8,3,128)
    indices=np.zeros((2,2,3,128),np.uint32)
    valid=np.zeros((2,3,128),np.uint32)
    picks=[(0,2,127,5),(0,0,0,1),(1,1,128-1,9),(1,2,1,10)]
    for phase,shard,slot,index in picks:
        valid[phase,shard,slot]=1
        indices[phase,0,shard,slot]=index
    for empty in (False,True):
        mask=np.zeros_like(valid) if empty else valid
        prior=jnp.zeros((1,128),jnp.uint32)
        packed,error=pallas_final_compact(*map(jnp.asarray,(meta,indices,mask)),
            max_live_count=len(picks),
            runtime_keep=jnp.zeros((2,128),jnp.uint32).at[0,0].set(len(picks)),
            prior_error=prior,interpret=True)
        packed=np.asarray(packed)
        assert packed.shape==(11,1024)
        assert int(error[0,0])==0
        expected=np.zeros_like(packed)
        if not empty:
            for out,(phase,shard,slot,index) in enumerate(sorted(picks,key=lambda x:x[3])):
                expected[:8,out]=meta[:,shard,slot]
                expected[8,out]=index
                expected[10,out]=1
        np.testing.assert_array_equal(packed,expected)


def test_final_compaction_uses_stable_prefix_order_without_global_sort():
    import tpu_beam_search.beam_final_compact as compact

    assert not hasattr(compact, 'pallas_external_bitonic_sort')
    shards, capacity = 3, 128
    meta = np.arange(8 * shards * capacity, dtype=np.uint32).reshape(
        8, shards, capacity)
    candidate_count = 2 * shards * capacity
    # Cross the low-word rollover while preserving the production traversal
    # order: less phase, equal phase, then shard-major slot order.
    ids = np.arange(0xFFFFFF80, 0xFFFFFF80 + candidate_count,
                    dtype=np.uint64)
    indices = np.zeros((2, 2, shards, capacity), np.uint32)
    by_phase = ids.reshape(2, shards, capacity)
    indices[:, 0] = by_phase.astype(np.uint32)
    indices[:, 1] = (by_phase >> np.uint64(32)).astype(np.uint32)

    valid = np.zeros((2, shards, capacity), np.uint32)
    selected_positions = np.asarray([0, 127, 128, 255, 256, 511, 512, 767])
    valid.reshape(-1)[selected_positions] = 1

    packed,error=compact.pallas_final_compact(
        *map(jnp.asarray, (meta, indices, valid)),selection_capacity=128,
        max_live_count=len(selected_positions),
        runtime_keep=jnp.zeros((2,128),jnp.uint32).at[0,0].set(len(selected_positions)),
        prior_error=jnp.zeros((1,128),jnp.uint32),
        interpret=True)
    packed=np.asarray(packed)
    assert not np.asarray(error).any()
    assert packed.shape==(11,128)
    expected = np.zeros_like(packed)
    for output, flat_position in enumerate(selected_positions):
        phase, shard, slot = np.unravel_index(
            int(flat_position), (2, shards, capacity))
        expected[:8, output] = meta[:, shard, slot]
        expected[8:10, output] = indices[phase, :, shard, slot]
        expected[10, output] = 1
    np.testing.assert_array_equal(packed, expected)


def test_bounded_final_compaction_rejects_overflow_before_any_scatter():
    from tpu_beam_search.beam_final_compact import pallas_final_compact

    meta=np.arange(8*128,dtype=np.uint32).reshape(8,1,128)
    indices=np.zeros((2,2,1,128),np.uint32)
    valid=np.zeros((2,1,128),np.uint32)
    valid.reshape(-1)[:129]=1
    packed,error=pallas_final_compact(
        *map(jnp.asarray,(meta,indices,valid)),selection_capacity=128,
        max_live_count=128,runtime_keep=jnp.zeros((2,128),jnp.uint32).at[0,0].set(128),
        prior_error=jnp.zeros((1,128),jnp.uint32),
        interpret=True)

    assert int(error[0,0])==1
    assert not np.asarray(packed).any()


def test_bounded_final_compaction_rejects_runtime_keep_above_capacity():
    from tpu_beam_search.beam_final_compact import pallas_final_compact

    meta=np.arange(8*128,dtype=np.uint32).reshape(8,1,128)
    indices=np.zeros((2,2,1,128),np.uint32)
    valid=np.zeros((2,1,128),np.uint32)
    valid[0,0,0]=1
    runtime_keep=jnp.zeros((2,128),jnp.uint32).at[0,0].set(129)
    packed,error=pallas_final_compact(
        *map(jnp.asarray,(meta,indices,valid)),selection_capacity=128,
        max_live_count=128,runtime_keep=runtime_keep,
        prior_error=jnp.zeros((1,128),jnp.uint32),interpret=True)

    assert int(error[0,0])==1
    assert not np.asarray(packed).any()


def test_bounded_final_compaction_accepts_rank_local_count_below_global_k():
    from tpu_beam_search.beam_final_compact import pallas_final_compact

    meta=np.arange(8*128,dtype=np.uint32).reshape(8,1,128)
    indices=np.zeros((2,2,1,128),np.uint32)
    valid=np.zeros((2,1,128),np.uint32)
    valid[0,0,:2]=1
    packed,error=pallas_final_compact(
        *map(jnp.asarray,(meta,indices,valid)),selection_capacity=128,
        max_live_count=3,runtime_keep=jnp.zeros((2,128),jnp.uint32).at[0,0].set(3),
        prior_error=jnp.zeros((1,128),jnp.uint32),
        interpret=True)

    assert int(error[0,0])==0
    assert int(np.asarray(packed)[10].sum())==2


def test_bounded_final_compaction_rejects_local_count_above_kmax_without_partial_output():
    from tpu_beam_search.beam_final_compact import pallas_final_compact

    meta=np.arange(8*128,dtype=np.uint32).reshape(8,1,128)
    indices=np.zeros((2,2,1,128),np.uint32)
    valid=np.zeros((2,1,128),np.uint32)
    valid[0,0,:2]=1
    packed,error=pallas_final_compact(
        *map(jnp.asarray,(meta,indices,valid)),selection_capacity=128,
        max_live_count=1,runtime_keep=jnp.zeros((2,128),jnp.uint32).at[0,0].set(3),
        prior_error=jnp.zeros((1,128),jnp.uint32),
        interpret=True)

    assert int(error[0,0])==1
    assert not np.asarray(packed).any()


@pytest.mark.parametrize(
    'selection_capacity,max_live_count',
    [(8192,4097),(1_048_576,1_000_000)],
)
def test_production_compaction_does_not_build_full_bank_record_matrix(
    selection_capacity,max_live_count,
):
    import jax
    from tpu_beam_search.beam_final_compact import pallas_final_compact

    meta = jax.ShapeDtypeStruct((8,128,32768),jnp.uint32)
    indices = jax.ShapeDtypeStruct((2,2,128,32768),jnp.uint32)
    valid = jax.ShapeDtypeStruct((2,128,32768),jnp.uint32)
    keep = jax.ShapeDtypeStruct((2,128),jnp.uint32)
    prior_error = jax.ShapeDtypeStruct((1,128),jnp.uint32)
    traced = jax.make_jaxpr(lambda m,i,v,k,e: pallas_final_compact(
        m,i,v,selection_capacity=selection_capacity,
        max_live_count=max_live_count,runtime_keep=k,prior_error=e))(
            meta,indices,valid,keep,prior_error)

    shapes = {
        tuple(int(d) for d in var.aval.shape)
        for eqn in traced.jaxpr.eqns
        for var in eqn.outvars
        if hasattr(var, 'aval') and hasattr(var.aval, 'shape')
    }
    assert (11,selection_capacity) in shapes
    assert (selection_capacity,11) not in shapes
    assert (8,selection_capacity) in shapes
    assert (8,8_388_608) not in shapes
    assert (8_388_608,11) not in shapes
    assert (11,8_388_608) not in shapes
