"""FinalResponse byte packing at logical STATE_LEN; no frontier scatter yet."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_final_transport import pallas_wire_to_planes


def final_response_history_offset(state_len):
    """First whole uint32 after state bytes and the existing target index."""
    return (state_len + 7) // 4


def _check(states,state_len):
    if (states.ndim != 2 or states.dtype != jnp.uint8 or not states.shape[0]
            or states.shape[0]%128 or states.shape[1]%128
            or not isinstance(state_len,int) or not 0 < state_len <= states.shape[1]-4):
        raise ValueError('invalid aligned final response state ABI')


def pallas_pack_response(states,targets,*,state_len,interpret=False):
    """Use TPU tile-padded rows; compact persistent/transport width is separate."""
    _check(states,state_len)
    if targets.shape != (1,states.shape[0]) or targets.dtype != jnp.uint32:
        raise ValueError('invalid response target ABI')
    width = states.shape[1]
    def kernel(s,t,out):
        positions = jnp.arange(width)[None,:]
        value = jnp.where(positions < state_len,s[...],jnp.uint8(0))
        for byte in range(4):
            encoded = ((t[0]>>jnp.uint32(byte*8))&jnp.uint32(255)).astype(jnp.uint8)
            value = jnp.where(positions == state_len+byte,encoded[:,None],value)
        out[...] = value
    tile = pl.BlockSpec((128,width),lambda i:(i,0))
    return pl.pallas_call(kernel,out_shape=jax.ShapeDtypeStruct(states.shape,jnp.uint8),
        in_specs=(tile,pl.BlockSpec((1,128),lambda i:(0,i))),out_specs=tile,
        grid=(states.shape[0]//128,),interpret=interpret,name='beam_final_response_pack')(states,targets)


def pallas_unpack_response(wire,*,state_len,interpret=False):
    _check(wire,state_len)
    width = wire.shape[1]
    # Read the packed target from complete uint32 words. TPU Pallas scalar
    # column extracts at the unaligned STATE_LEN=150 boundary dropped byte 2
    # on physical v5e, even though the byte adapter and interpreter were exact.
    planes = pallas_wire_to_planes(wire,interpret=interpret)
    word_index, byte_offset = divmod(state_len,4)
    first = planes[word_index,:]
    if byte_offset:
        second = planes[word_index+1,:]
        targets = ((first >> jnp.uint32(byte_offset*8))
                   | (second << jnp.uint32((4-byte_offset)*8)))[None,:]
    else:
        targets = first[None,:]

    def kernel(s,out):
        out[...] = jnp.where(jnp.arange(width)[None,:] < state_len,s[...],jnp.uint8(0))
    tile = pl.BlockSpec((128,width),lambda i:(i,0))
    clean = pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct(wire.shape,jnp.uint8),
        in_specs=(tile,),out_specs=tile,
        grid=(wire.shape[0]//128,),interpret=interpret,
        name='beam_final_response_unpack')(wire)
    return clean,targets
