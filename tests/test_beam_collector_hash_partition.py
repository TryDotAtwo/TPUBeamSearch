import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search import beam_collector as module
from test_beam_hash import oracle


def test_hash_partition_uses_shard_salt_not_owner_and_preserves_metadata():
    assert hasattr(module, 'pallas_collector_hash_partition')
    n, valid, shard_count = 256, 213, 3
    words = np.random.default_rng(128).integers(0, 2**32, (8,n), dtype=np.uint32)
    ids, owners = [], []
    for i in range(valid):
        lo = int(words[0,i]) | (int(words[1,i]) << 32)
        hi = int(words[2,i]) | (int(words[3,i]) << 32)
        ids.append(oracle(lo,hi,0x13198a2e03707344) % shard_count)
        owners.append(oracle(lo,hi,0x243f6a8885a308d3) % shard_count)
    assert ids != owners
    count = np.zeros((1,128),np.uint32)
    count[0,0] = valid
    actual, counts, offsets = module.pallas_collector_hash_partition(
        jnp.asarray(words),jnp.asarray(count),shard_count=shard_count,interpret=True)
    order = sorted(range(valid),key=lambda i:(ids[i],i))
    expected = np.zeros_like(words)
    expected[6] = np.uint32(0xffffffff)
    expected[:,:valid] = words[:,order]
    np.testing.assert_array_equal(actual,expected)
    totals = np.zeros((1,128),np.uint32)
    totals[0,:shard_count] = np.bincount(ids,minlength=shard_count)
    starts = np.zeros_like(totals)
    starts[0,1:shard_count+1] = np.cumsum(totals[0,:shard_count])
    np.testing.assert_array_equal(counts,totals)
    np.testing.assert_array_equal(offsets,starts)


def test_production_hash_partition_only_routes_the_live_prefix(monkeypatch):
    from tpu_beam_search import beam_hash

    capacity, shard_count = 8192, 64
    words = np.random.default_rng(417).integers(
        0, 2**32, (8,capacity), dtype=np.uint32)
    shards = np.empty(capacity,dtype=np.uint32)
    for slot in range(capacity):
        lo = int(words[0,slot]) | (int(words[1,slot]) << 32)
        hi = int(words[2,slot]) | (int(words[3,slot]) << 32)
        shards[slot] = oracle(lo,hi,0x13198a2e03707344) % shard_count

    routed_widths = []
    route = beam_hash.pallas_route_hashes

    def route_and_record_width(prefix, **options):
        jax.debug.callback(routed_widths.append,jnp.int32(prefix.shape[1]),ordered=True)
        return route(prefix,**options)

    monkeypatch.setattr(beam_hash,'pallas_route_hashes',route_and_record_width)
    partition = jax.jit(lambda records,count: module.pallas_collector_hash_partition(
        records,count,shard_count=shard_count,interpret=True))
    for valid in (0,1,128,129,1024,1025,4096,4097,8192):
        count = np.zeros((1,128),dtype=np.uint32)
        count[0,0] = valid
        grouped,counts,offsets = partition(words,count)

        order = np.argsort(shards[:valid],kind='stable')
        expected = np.zeros_like(words)
        expected[6] = np.uint32(0xffffffff)
        expected[:,:valid] = words[:,order]
        expected_counts = np.zeros_like(count)
        expected_counts[0,:shard_count] = np.bincount(shards[:valid],minlength=shard_count)
        expected_offsets = np.zeros_like(count)
        expected_offsets[0,1:shard_count+1] = np.cumsum(expected_counts[0,:shard_count])
        np.testing.assert_array_equal(grouped,expected)
        np.testing.assert_array_equal(counts,expected_counts)
        np.testing.assert_array_equal(offsets,expected_offsets)

    jax.effects_barrier()
    assert list(map(int,routed_widths)) == [128,128,1024,1024,4096,4096,8192,8192]
