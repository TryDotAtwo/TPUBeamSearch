import numpy as np
import jax.numpy as jnp


def test_final_group_sorts_routes_stably_without_promoting_padding():
    from tpu_beam_search.beam_final_group import pallas_group_final_records
    payload=np.arange(4*128,dtype=np.uint32).reshape(4,128)
    ranks=np.zeros((1,128),np.uint32)
    ranks[0,:5]=[2,0,2,1,0]
    valid=np.zeros((1,128),np.uint32)
    valid[0,:5]=1
    got=np.asarray(pallas_group_final_records(*map(jnp.asarray,(payload,ranks,valid)),world_size=4,interpret=True))
    order=[1,4,3,0,2]
    np.testing.assert_array_equal(got[:4,:5],payload[:,order])
    np.testing.assert_array_equal(got[4,:5],[0,0,1,2,2])
    np.testing.assert_array_equal(got[5,:5],order)
    np.testing.assert_array_equal(got[6],np.arange(128)<5)


def test_final_group_cross_tile_sparse_and_empty():
    from tpu_beam_search.beam_final_group import pallas_group_final_records
    payload=np.arange(5*256,dtype=np.uint32).reshape(5,256)
    ranks=(np.arange(256,dtype=np.uint32)%8)[None,:]
    for slots in ([0,127,128,129,255],[]):
        valid=np.zeros((1,256),np.uint32)
        valid[0,slots]=1
        got=np.asarray(pallas_group_final_records(*map(jnp.asarray,(payload,ranks,valid)),world_size=8,interpret=True))
        order=sorted(slots,key=lambda i:(int(ranks[0,i]),i))
        np.testing.assert_array_equal(got[:5,:len(order)],payload[:,order])
        np.testing.assert_array_equal(got[6,:len(order)],order)
        np.testing.assert_array_equal(got[7],np.arange(256)<len(order))


def test_final_group_preserves_stable_bucket_order_without_global_bitonic(monkeypatch):
    import tpu_beam_search.beam_final_group as grouping

    def forbidden_sort(*args, **kwargs):
        raise AssertionError('final route grouping must not bitonic-sort all records')

    monkeypatch.setattr(grouping, 'pallas_external_bitonic_sort',
                        forbidden_sort, raising=False)
    payload = np.arange(3 * 256, dtype=np.uint32).reshape(3, 256)
    ranks = np.full((1, 256), 3, np.uint32)
    ranks[0, :8] = [2, 0, 2, 1, 3, 0, 1, 3]
    valid = np.zeros((1, 256), np.uint32)
    valid[0, [0, 1, 2, 3, 5, 6, 7]] = 1

    grouped = np.asarray(grouping.pallas_group_final_records(
        *map(jnp.asarray, (payload, ranks, valid)), world_size=4,
        interpret=True))
    order = [1, 5, 3, 6, 0, 2, 7]
    np.testing.assert_array_equal(grouped[:3, :7], payload[:, order])
    np.testing.assert_array_equal(grouped[3, :7], ranks[0, order])
    np.testing.assert_array_equal(grouped[4, :7], order)
    np.testing.assert_array_equal(grouped[5], np.arange(256) < 7)


def test_final_group_keeps_invalid_live_route_visible_to_interval_check():
    from tpu_beam_search.beam_final_group import pallas_group_final_records
    from tpu_beam_search.beam_final_intervals import pallas_final_rank_intervals

    payload = np.arange(2 * 128, dtype=np.uint32).reshape(2, 128)
    ranks = np.full((1, 128), 0, np.uint32)
    ranks[0, :3] = [1, 4, 2]
    valid = np.zeros((1, 128), np.uint32)
    valid[0, :3] = 1
    grouped = pallas_group_final_records(
        *map(jnp.asarray, (payload, ranks, valid)), world_size=4,
        interpret=True)
    intervals = pallas_final_rank_intervals(
        grouped[2:3], grouped[4:5], world_size=4, interpret=True)
    assert int(np.asarray(intervals)[2, 0]) == 1


def test_final_group_prefix_width_scales_with_world_size_not_fixed_128():
    from tpu_beam_search.beam_final_group import _rank_bucket_capacity

    assert _rank_bucket_capacity(4) == 4
    assert _rank_bucket_capacity(8) == 8
    assert _rank_bucket_capacity(10) == 16
