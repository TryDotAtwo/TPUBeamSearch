import numpy as np


def test_adapters_match_complete_recorded_v5e_fixture_in_both_directions():
    from functools import partial

    import jax
    from benchmarks.beam_external_dedup_probe import digest
    from benchmarks.beam_response_boundary_probe import host_inputs
    from tpu_beam_search.beam_final_transport import pallas_wire_to_planes, pallas_planes_to_wire

    wire, expected, ranks, valid = host_inputs()
    # These hashes and the first differing word are from the physical
    # boundary.json at 1c1e9d8. Include all padding and inactive rows.
    assert digest((wire, expected, ranks, valid)) == '5fc9e10a3bb576e8e49a35a6f358a39afbf54737570dd8daae568e7238a8cc33'
    assert expected[0, 0, 1] == 0x5a666564
    for byte in range(4):
        np.testing.assert_array_equal(np.unique(wire[:, :, byte::4]), np.arange(256))
    encode = jax.jit(partial(pallas_wire_to_planes, interpret=True))
    decode = jax.jit(partial(pallas_planes_to_wire, interpret=True))
    actual = np.stack([encode(rank_wire) for rank_wire in wire])
    assert actual.dtype == np.uint32
    assert digest((actual,)) == '7385744862fb7ae664be3646cc4441253dccf88215c7417acf8673db690fcfcc'
    np.testing.assert_array_equal(actual, expected)
    restored = np.stack([decode(rank_planes) for rank_planes in expected])
    assert restored.dtype == np.uint8
    np.testing.assert_array_equal(restored, wire)


def test_host_adapter_and_group_oracles_preserve_129_shuffled_records():
    from benchmarks.beam_response_boundary_probe import host_inputs, host_grouped
    wire, planes, ranks, valid = host_inputs()
    assert wire.shape == (8, 2048, 128)
    assert planes.shape == (8, 32, 2048)
    np.testing.assert_array_equal(planes[0, :, :129].T,
        wire[0, :129].copy().view('<u4').reshape(129, 32))
    expected = host_grouped(planes, ranks, valid)
    assert expected.shape == (8, 35, 2048)
    for device in range(8):
        assert valid[device, 0].sum() == 129
        np.testing.assert_array_equal(expected[device, :32, :129], planes[device, :, :129])
        np.testing.assert_array_equal(expected[device, 32, :129], device)
        np.testing.assert_array_equal(expected[device, 33], np.arange(2048))
        np.testing.assert_array_equal(expected[device, 34, :129], 1)
        np.testing.assert_array_equal(expected[device, 34, 129:], 0)


def test_boundary_assessment_requires_shape_dtype_hash_and_per_device_exactness():
    from benchmarks.beam_response_boundary_probe import assess
    expected = np.zeros((8, 32, 128), np.uint32)
    assert assess(expected, expected)['exact']
    corrupted = expected.copy()
    corrupted[5, 2, 9] = np.uint32(0x00ff0000)
    result = assess(corrupted, expected)
    assert not result['exact']
    assert result['mismatches'] == [0, 0, 0, 0, 0, 1, 0, 0]
    assert result['first_mismatches'] == [[5, 2, 9, 16711680, 0]]
    assert not assess(expected.astype(np.int32), expected)['exact']
    assert not assess(expected[:, :, :1], expected)['exact']
    wire = np.zeros((8, 128, 128), np.uint8)
    assert assess(wire, wire, dtype=np.uint8)['exact']
    assert not assess(wire.astype(np.uint32), wire, dtype=np.uint8)['exact']
