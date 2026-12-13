"""Rank-local validation summary shared by the producer and finalizer."""
import jax.numpy as jnp


def pallas_final_error_summary(reasons,*,interpret=False):
    """Output lane0: invalid count, first index (UINT32_MAX if none).

    Input reasons must already mask padding. Capacity fits signed32 for both
    reductions. The native reductions use the same path in interpret mode.
    """
    if (reasons.ndim != 2 or reasons.shape[0] != 1 or not reasons.shape[1]
            or reasons.shape[1]%128 or reasons.shape[1] > 0x7fffffff
            or reasons.dtype != jnp.uint32):
        raise ValueError('invalid final error reason ABI')
    bad = reasons[0] != 0
    count = jnp.sum(bad, dtype=jnp.int32).astype(jnp.uint32)
    sentinel = jnp.int32(0x7fffffff)
    indices = jnp.arange(reasons.shape[1], dtype=jnp.int32)
    first = jnp.min(jnp.where(bad, indices, sentinel))
    first = jnp.where(first == sentinel, jnp.uint32(0xffffffff),
                      first.astype(jnp.uint32))
    return jnp.pad(jnp.stack((count, first))[:, None], ((0, 0), (0, 127)))
