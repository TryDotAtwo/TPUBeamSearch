"""FinalRequest wire words in aligned SoA; selection and exchange are separate."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def pallas_final_requests(meta,target_local,return_rank,*,interpret=False):
    """Return request4xN and source_rank1xN.

    Request words: parent low/high, target local, return_rank16|move8<<16.
    Last byte is zero. Caller validates return ranks fit16 bits, moves are
    legal, parents/targets are in range; only selected valid rows may be sent.
    No parent cast/truncation or source/owner/return conflation is permitted.
    Metadata is either the full record or its parent low/high and route
    projection used by joint request/history delivery.
    """
    if (meta.ndim != 2 or meta.shape[0] not in (3, 8) or not meta.shape[1]
            or meta.shape[1]%128 or target_local.shape != (1,meta.shape[1])
            or return_rank.shape != target_local.shape
            or any(x.dtype != jnp.uint32 for x in (meta,target_local,return_rank))):
        raise ValueError('invalid final request SoA ABI')
    parent_low, parent_high, route = (0, 1, 2) if meta.shape[0] == 3 else (4, 5, 7)
    def kernel(m,t,r,out,source):
        out[0,:],out[1,:] = m[parent_low,:],m[parent_high,:]
        out[2,:] = t[0,:]
        out[3,:] = r[0,:] | ((m[route,:]&jnp.uint32(255))<<jnp.uint32(16))
        source[...] = (m[route,:]>>jnp.uint32(16))[None,:]
    return pl.pallas_call(kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((r,meta.shape[1]),jnp.uint32) for r in (4,1)),
        in_specs=tuple(pl.BlockSpec((r,128),lambda i:(0,i)) for r in (meta.shape[0],1,1)),
        out_specs=tuple(pl.BlockSpec((r,128),lambda i:(0,i)) for r in (4,1)),
        grid=(meta.shape[1]//128,),interpret=interpret,
        name='beam_final_request_words')(meta,target_local,return_rank)


def pallas_reuse_final_request_rows(packed, target_local, return_rank, live, *, interpret=False):
    """Replace a private owned selection with the four wire request words."""
    planes, width = packed.shape
    # Keep one physical row per plane when the rank-local carrier aliases.
    request_tile = pl.BlockSpec((planes, 1, 128), lambda tile: (0, 0, tile))
    control_tile = pl.BlockSpec((1, 128), lambda tile: (0, tile))

    def kernel(selection, target, destination, valid, output):
        used = valid[0, :] != 0
        route = selection[2, 0, :]
        output[0, 0, :] = jnp.where(used, selection[0, 0, :], jnp.uint32(0))
        output[1, 0, :] = jnp.where(used, selection[1, 0, :], jnp.uint32(0))
        output[2, 0, :] = jnp.where(used, target[0, :], jnp.uint32(0))
        route_word = destination[0, :] | ((route & jnp.uint32(255)) << jnp.uint32(16))
        output[3, 0, :] = jnp.where(used, route_word, jnp.uint32(0))
        if planes == 6:
            output[4, 0, :] = jnp.zeros((128,), jnp.uint32)
            output[5, 0, :] = jnp.zeros((128,), jnp.uint32)

    return pl.pallas_call(kernel,
        out_shape=jax.ShapeDtypeStruct((planes, 1, width), jnp.uint32),
        in_specs=(request_tile, control_tile, control_tile, control_tile),
        out_specs=request_tile, grid=(width // 128,), input_output_aliases={0: 0},
        interpret=interpret, name='beam_final_request_reuse_selection')(
            packed[:, None, :], target_local, return_rank, live)[:, 0, :]
