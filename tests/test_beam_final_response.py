import numpy as np
import jax.numpy as jnp
import pytest


@pytest.mark.parametrize('state_len', [124, 125, 126, 127, 128])
def test_target_at_each_byte_offset_and_across_a_tile_boundary(state_len):
    from tpu_beam_search.beam_final_response import pallas_unpack_response

    wire = np.random.default_rng(421).integers(0, 256, (256, 256), dtype=np.uint8)
    wire[0, state_len:state_len + 4] = [0x64, 0x65, 0x66, 0x5a]
    wire[1, state_len:state_len + 4] = [0x81, 0xb2, 0xc3, 0xf4]
    expected = np.array([int.from_bytes(row[state_len:state_len + 4], 'little')
                         for row in wire], dtype=np.uint32)
    clean, targets = pallas_unpack_response(wire, state_len=state_len, interpret=True)
    np.testing.assert_array_equal(targets, expected[None, :])
    np.testing.assert_array_equal(clean[:, :state_len], wire[:, :state_len])
    assert not np.any(clean[:, state_len:])


@pytest.mark.parametrize('state_len,width',[(120,128),(150,256)])
def test_response_round_trip_preserves_logical_state_and_clears_padding(state_len,width):
    from tpu_beam_search.beam_final_response import pallas_pack_response,pallas_unpack_response
    states = np.full((128,width),239,np.uint8)
    states[:,:state_len] = np.arange(state_len,dtype=np.uint8)
    targets = np.arange(128,dtype=np.uint32)[None,:]+0xffeedd00
    wire = pallas_pack_response(jnp.asarray(states),jnp.asarray(targets),state_len=state_len,interpret=True)
    expected = states.copy()
    expected[:,state_len:] = 0
    for byte in range(4):
        expected[:,state_len+byte] = ((targets[0]>>(byte*8))&255).astype(np.uint8)
    np.testing.assert_array_equal(wire,expected)
    clean,decoded = pallas_unpack_response(wire,state_len=state_len,interpret=True)
    expected[:,state_len:] = 0
    np.testing.assert_array_equal(clean,expected)
    np.testing.assert_array_equal(decoded,targets)
