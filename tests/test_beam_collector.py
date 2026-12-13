import importlib.util
import pytest


@pytest.mark.parametrize('used,busy,current,amount,expected', [
    ((3,0),(False,False),0,5,0),
    ((7,0),(False,False),0,2,1),
    ((0,3),(True,False),0,5,1),
    ((7,7),(False,False),0,2,None),
    ((0,0),(True,True),0,1,None),
])
def test_reserve_group_prefers_current_but_never_busy_or_overflow(used,busy,current,amount,expected):
    assert importlib.util.find_spec('tpu_beam_search.beam_collector') is not None
    from tpu_beam_search.beam_collector import reserve_group
    before = (used,busy)
    result = reserve_group(capacity=8,clean=used,dirty=(0,0),processing=busy,
                           current=current,amount=amount)
    assert (used,busy) == before
    assert result.buffer == expected
    assert result.fatal_overflow == (expected is None)
    if expected is not None:
        assert result.offset == used[expected]
        assert result.dirty[expected] == amount
        assert result.dirty[1-expected] == 0
    else:
        assert result.dirty == (0,0)


def test_empty_arrival_does_not_overflow_full_busy_buffers():
    assert importlib.util.find_spec('tpu_beam_search.beam_collector') is not None
    from tpu_beam_search.beam_collector import reserve_group
    result = reserve_group(capacity=8,clean=(4,4),dirty=(4,4),
                           processing=(True,True),current=0,amount=0)
    assert result.buffer is None
    assert not result.fatal_overflow
    assert result.dirty == (4,4)


def test_partition_scatter_updates_only_reserved_tiles_across_alignment_boundaries():
    import jax.numpy as jnp
    import numpy as np
    from tpu_beam_search.beam_collector import pallas_collector_scatter

    a = np.arange(4*8*512,dtype=np.uint32).reshape(4,8,512)
    b = a+np.uint32(50000)
    grouped = np.arange(8*512,dtype=np.uint32).reshape(8,512)+np.uint32(100000)
    controls = np.zeros((4,8,128),dtype=np.uint32)
    controls[0,0,0] = 250
    controls[1,1,0],controls[1,3,0],controls[1,4,0] = 90,31,1
    controls[2,0,0] = 128
    controls[3,4:6,0] = 1
    counts = np.zeros((1,128),dtype=np.uint32)
    offsets = np.zeros_like(counts)
    counts[0,:3] = [5,140,120]
    offsets[0,:4] = [0,5,145,265]

    device_a,device_b = jnp.asarray(a),jnp.asarray(b)
    next_a,next_b,next_controls,error = pallas_collector_scatter(
        device_a,device_b,jnp.asarray(grouped),jnp.asarray(controls),
        jnp.asarray(counts),jnp.asarray(offsets),interpret=True)

    expected_a,expected_b = a.copy(),b.copy()
    expected_a[0,:,250:255] = grouped[:,:5]
    expected_b[1,:,121:261] = grouped[:,5:145]
    expected_a[2,:,128:248] = grouped[:,145:265]
    expected_controls = controls.copy()
    expected_controls[[0,2],2,0] = [5,120]
    expected_controls[1,3,0],expected_controls[1,6,0] = 171,1
    np.testing.assert_array_equal(next_a,expected_a)
    np.testing.assert_array_equal(next_b,expected_b)
    np.testing.assert_array_equal(next_controls,expected_controls)
    np.testing.assert_array_equal(error,0)
    np.testing.assert_array_equal(device_a,a)
    np.testing.assert_array_equal(device_b,b)


def _segments_for_collector(counts):
    import numpy as np
    values = np.zeros((len(counts),8,128),dtype=np.uint32)
    values[:,6,:] = np.uint32(0xffffffff)
    for segment,count in enumerate(counts):
        start = segment*1000+1
        values[segment,0,:count] = np.arange(start,start+count,dtype=np.uint32)
        values[segment,6,:count] = np.arange(count,dtype=np.uint32)
        values[segment,7,:count] = np.uint32(segment)
    return values


def test_aggregate_segments_reserve_one_sibling_for_the_whole_group():
    import jax.numpy as jnp
    import numpy as np
    from tpu_beam_search.beam_collector import pallas_collect_segments
    segments = jnp.asarray(_segments_for_collector((64,64)))
    counts = jnp.zeros((2,128),jnp.uint32).at[:,0].set(jnp.uint32(64))
    a = jnp.full((1,8,256),jnp.uint32(77))
    b = jnp.zeros((1,8,256),jnp.uint32)
    controls = jnp.zeros((1,8,128),jnp.uint32).at[0,0,0].set(jnp.uint32(192))

    next_a,next_b,next_controls,error = pallas_collect_segments(
        a,b,segments,counts,controls,interpret=True)

    np.testing.assert_array_equal(next_a,a)
    expected = np.concatenate((np.arange(1,65),np.arange(1001,1065))).astype(np.uint32)
    np.testing.assert_array_equal(np.asarray(next_b[0,0,:128]),expected)
    assert int(next_controls[0,0,0]) == 192
    assert int(next_controls[0,3,0]) == 128
    assert int(next_controls[0,6,0]) == 1
    assert int(error[0,0]) == 0


def test_aggregate_segments_admits_records_when_hash_shard_zero_is_empty():
    import jax.numpy as jnp
    import numpy as np
    from tpu_beam_search.beam_collector import pallas_collect_segments

    # These Hash128 values independently route to logical shards 38, 45, and 2.
    # The receive segment is nonempty, but shard 0 has no records.
    hashes = np.asarray([
        [2314510277, 559854251, 3430396608, 3189571371],
        [2640924143, 2560328731, 1466987382, 2070887813],
        [3039779450, 853695152, 3577476704, 2761342876],
    ], dtype=np.uint32)
    bucket_ids = (38, 45, 2)
    segments = np.zeros((3, 8, 128), dtype=np.uint32)
    segments[:, 6, :] = np.uint32(0xffffffff)
    expected_records = np.zeros((3, 8), dtype=np.uint32)
    expected_records[:, :4] = hashes
    expected_records[:, 4] = [101, 102, 103]
    expected_records[:, 6] = [17, 29, 41]
    expected_records[:, 7] = [4, 5, 6]
    segments[1, :, :3] = expected_records.T
    counts = jnp.zeros((3, 128), jnp.uint32).at[1, 0].set(3)
    a = jnp.zeros((64, 8, 128), jnp.uint32).at[:, 6, :].set(
        jnp.uint32(0xffffffff))
    b = jnp.zeros_like(a).at[:, 6, :].set(jnp.uint32(0xffffffff))
    controls = jnp.zeros((64, 8, 128), jnp.uint32)

    got_a, got_b, got_controls, error = pallas_collect_segments(
        a, b, jnp.asarray(segments), counts, controls,
        max_total_count=3, interpret=True)

    expected_counts = np.zeros((64,), dtype=np.uint32)
    expected_counts[list(bucket_ids)] = 1
    np.testing.assert_array_equal(np.asarray(got_controls)[:, 2, 0], expected_counts)
    np.testing.assert_array_equal(np.asarray(got_controls)[:, 3, 0], 0)
    np.testing.assert_array_equal(np.asarray(got_b), np.asarray(b))
    for record, bucket in zip(expected_records, bucket_ids):
        np.testing.assert_array_equal(np.asarray(got_a)[bucket, :, 0], record)
    assert int(error[0, 0]) == 0


def test_aggregate_segments_preserve_nonzero_shard_offsets_across_peers():
    import jax.numpy as jnp
    import numpy as np
    from tpu_beam_search.beam_collector import pallas_collect_segments

    hashes = np.asarray([
        [3289554598, 975237762, 1740872548, 1939623842],  # shard 0
        [2314510277, 559854251, 3430396608, 3189571371],  # shard 38
        [743628825, 897329069, 758231549, 1966097175],  # shard 38
    ], dtype=np.uint32)
    bucket_ids = (0, 38, 38)
    segments = np.zeros((3, 8, 128), dtype=np.uint32)
    segments[:, 6, :] = np.uint32(0xffffffff)
    expected_records = np.zeros((3, 8), dtype=np.uint32)
    expected_records[:, :4] = hashes
    expected_records[:, 4] = [201, 202, 203]
    expected_records[:, 6] = [7, 11, 13]
    expected_records[:, 7] = [21, 22, 23]
    segments[0, :, :2] = expected_records[:2].T
    segments[2, :, 0] = expected_records[2]
    counts = jnp.zeros((3, 128), jnp.uint32)
    counts = counts.at[0, 0].set(2).at[2, 0].set(1)
    a = jnp.zeros((64, 8, 128), jnp.uint32).at[:, 6, :].set(
        jnp.uint32(0xffffffff))
    b = jnp.zeros_like(a).at[:, 6, :].set(jnp.uint32(0xffffffff))
    controls = jnp.zeros((64, 8, 128), jnp.uint32)

    got_a, got_b, got_controls, error = pallas_collect_segments(
        a, b, jnp.asarray(segments), counts, controls,
        max_total_count=3, interpret=True)

    expected_counts = np.zeros((64,), dtype=np.uint32)
    expected_counts[0], expected_counts[38] = 1, 2
    np.testing.assert_array_equal(np.asarray(got_controls)[:, 2, 0], expected_counts)
    np.testing.assert_array_equal(np.asarray(got_controls)[:, 3, 0], 0)
    np.testing.assert_array_equal(np.asarray(got_b), np.asarray(b))
    np.testing.assert_array_equal(np.asarray(got_a)[0, :, 0], expected_records[0])
    np.testing.assert_array_equal(
        np.asarray(got_a)[38, :, :2].T, expected_records[1:])
    assert int(error[0, 0]) == 0


def test_aggregate_segments_reject_non_lane_zero_wire_count_before_writes():
    import jax.numpy as jnp
    import numpy as np
    from tpu_beam_search.beam_collector import pallas_collect_segments

    segments = np.zeros((1, 8, 128), dtype=np.uint32)
    segments[0, 0, 0] = 19
    segments[0, 4, 0] = 7
    segments[0, 6, 0] = 3
    segments[0, 7, 0] = 5
    counts = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(1).at[0, 1].set(1)
    a = jnp.full((1, 8, 128), jnp.uint32(77))
    b = jnp.full((1, 8, 128), jnp.uint32(91))
    controls = jnp.zeros((1, 8, 128), jnp.uint32)

    got_a, got_b, got_controls, error = pallas_collect_segments(
        a, b, jnp.asarray(segments), counts, controls,
        max_total_count=1, interpret=True)

    np.testing.assert_array_equal(np.asarray(got_a), np.asarray(a))
    np.testing.assert_array_equal(np.asarray(got_b), np.asarray(b))
    assert int(got_controls[0, 7, 0]) == 1
    assert int(got_controls[0, 2, 0] + got_controls[0, 3, 0]) == 0
    assert int(error[0, 0]) == 1


def test_aggregate_segments_overflow_rolls_back_every_buffer():
    import jax.numpy as jnp
    import numpy as np
    from tpu_beam_search.beam_collector import pallas_collect_segments
    segments = jnp.asarray(_segments_for_collector((80,80)))
    counts = jnp.zeros((2,128),jnp.uint32).at[:,0].set(jnp.uint32(80))
    a = jnp.full((1,8,256),jnp.uint32(17))
    b = jnp.full((1,8,256),jnp.uint32(29))
    controls = jnp.zeros((1,8,128),jnp.uint32)
    controls = controls.at[0,0,0].set(jnp.uint32(192))
    controls = controls.at[0,1,0].set(jnp.uint32(192))

    next_a,next_b,next_controls,error = pallas_collect_segments(
        a,b,segments,counts,controls,interpret=True)

    np.testing.assert_array_equal(next_a,a)
    np.testing.assert_array_equal(next_b,b)
    assert int(next_controls[0,2,0]) == 0
    assert int(next_controls[0,3,0]) == 0
    assert int(next_controls[0,7,0]) == 1
    assert int(error[0,0]) == 1


def test_aggregate_segments_reject_count_above_segment_capacity():
    import jax.numpy as jnp
    import numpy as np
    from tpu_beam_search.beam_collector import pallas_collect_segments
    segments = jnp.asarray(_segments_for_collector((128,)))
    counts = jnp.zeros((1,128),jnp.uint32).at[0,0].set(jnp.uint32(129))
    a = jnp.full((1,8,256),jnp.uint32(31))
    b = jnp.full((1,8,256),jnp.uint32(47))
    controls = jnp.zeros((1,8,128),jnp.uint32)

    next_a,next_b,next_controls,error = pallas_collect_segments(
        a,b,segments,counts,controls,interpret=True)

    np.testing.assert_array_equal(next_a,a)
    np.testing.assert_array_equal(next_b,b)
    assert int(next_controls[0,7,0]) == 1
    assert int(error[0,0]) == 1
