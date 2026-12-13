import numpy as np
import jax.numpy as jnp
import pytest
from tpu_beam_search import beam_collector as module


@pytest.mark.parametrize('n,valid,shards,all_same',[
    (128,128,1,True),(256,201,4,False),(256,0,3,False),(256,256,3,True),
    (8192,7680,64,False),(8192,8192,64,True),(512,295,256,False),
    (256,129,13,False),
])
def test_partition_keeps_stable_shard_groups_and_excludes_padding(n,valid,shards,all_same):
    assert hasattr(module,'pallas_collector_partition')
    words = np.arange(8*n,dtype=np.uint32).reshape(8,n)
    ids = (np.arange(n,dtype=np.uint32)*3)%shards
    if all_same:
        ids[:] = shards-1
    ids[valid:] = np.uint32(0xffffffff)
    count = np.zeros((1,128),np.uint32)
    count[0,0] = valid
    grouped, counts, offsets = module.pallas_collector_partition(
        jnp.asarray(words),jnp.asarray(ids[None]),jnp.asarray(count),
        shard_count=shards,interpret=True)
    order = sorted(range(valid),key=lambda i:(int(ids[i]),i))
    expected = np.zeros_like(words)
    expected[6] = np.uint32(0xffffffff)
    expected[:,:valid] = words[:,order]
    np.testing.assert_array_equal(grouped,expected)
    totals = np.zeros((1,((shards+128)//128)*128),np.uint32)
    totals[0,:shards] = np.bincount(ids[:valid],minlength=shards)
    starts = np.zeros_like(totals)
    starts[0,1:shards+1] = np.cumsum(totals[0,:shards])
    np.testing.assert_array_equal(counts,totals)
    np.testing.assert_array_equal(offsets,starts)


def test_invalid_live_shard_rejects_complete_receive_group_before_writes(monkeypatch):
    from tpu_beam_search import beam_hash

    shard_count = 13
    route = jnp.zeros((2,128),jnp.uint32).at[1,1].set(shard_count)
    monkeypatch.setattr(beam_hash,'pallas_route_hashes',lambda *args, **kwargs: route)
    segments = jnp.arange(8*128,dtype=jnp.uint32).reshape(1,8,128)
    counts = jnp.zeros((1,128),jnp.uint32).at[0,0].set(2)
    a = jnp.full((shard_count,8,128),7,jnp.uint32)
    b = jnp.full_like(a,19)
    controls = jnp.zeros((shard_count,8,128),jnp.uint32)

    next_a,next_b,next_controls,error = module.pallas_collect_segments(
        a,b,segments,counts,controls,interpret=True)

    np.testing.assert_array_equal(next_a,a)
    np.testing.assert_array_equal(next_b,b)
    np.testing.assert_array_equal(next_controls,controls.at[:,7,0].set(1))
    assert int(error[0,0]) == 1
