"""Final phase-count gather in rank-major all-gather order."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_s5_histogram_exchange import make_s5_histogram_call


def pallas_rank_order_final_counts(wire, *, rank=None, interpret=False):
    """Extract rank-major ``[rank, phase]`` pairs into ``[phase, rank]``.

    Production ``lax.all_gather(..., tiled=True)`` returns immutable rank-major
    pairs to every participant. The wire has no local-rank-relative offset, so
    no rotation is valid here. This is NOT a low/high histogram sum. Padding
    is ignored and cleared. Synthetic wire tests do not establish remote DMA.
    """
    if (wire.ndim != 2 or wire.shape[1] != 128 or wire.shape[0]%2
            or not 2 <= wire.shape[0] <= 256 or wire.dtype != jnp.uint32):
        raise ValueError('invalid final count wire ABI')
    world = wire.shape[0]//2
    if rank is not None and (type(rank) is not int or not 0 <= rank < world):
        raise ValueError('rank outside count exchange world')
    def reorder(w,out):
        lanes = jnp.arange(128)
        out[...] = jnp.zeros((2,128),jnp.uint32)
        for source in range(world):
            out[0,:] = jnp.where(lanes == source,w[2*source,0],out[0,:])
            out[1,:] = jnp.where(lanes == source,w[2*source+1,0],out[1,:])
    return pl.pallas_call(reorder,
        out_shape=jax.ShapeDtypeStruct((2,128),jnp.uint32),
        interpret=interpret,name='beam_final_rank_order_counts')(wire)


def make_final_count_exchange(mesh, *, interpret=False):
    """All ranks enter with frozen local phase counts, including zero counts.

    The S5 helper returns a rank-major ``lax.all_gather`` snapshot. The Pallas
    projection exposes source-rank indexed pairs needed by final prefixes. No
    local conditional skips a collective. Caller separately agrees errors and
    supplies phase counts from the same final epoch.
    """
    exchange = make_s5_histogram_call(mesh,width=128,interpret=interpret,return_wire=True)
    def call(counts):
        return pallas_rank_order_final_counts(exchange(counts),
            rank=0 if mesh.size == 1 else None,interpret=interpret)
    return call
