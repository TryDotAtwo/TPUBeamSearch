"""Prepare K2 composed source-index permutations for Pallas Stream2."""
import jax
import jax.numpy as jnp


def pallas_suffix_projection(generators,words,*,count,interpret=False):
    """Return int32 [state_width,suffix_capacity], valid suffixes in columns.

    Input must be a validated K2 table (length<=3, move IDs in range) and valid
    source-index generators. This composes only the suffix; Stream2 applies
    the immediate move afterwards. Padding columns are zero, not valid entries.
    XLA lowers the wide generator-table gather on either backend.
    """
    del interpret
    if (generators.ndim != 2 or not 1 <= generators.shape[0] <= 32
            or not generators.shape[1] or generators.shape[1]%128
            or generators.dtype != jnp.int32 or words.ndim != 2
            or words.shape[0] != 3 or not words.shape[1] or words.shape[1]%128
            or words.dtype != jnp.uint32 or not 1 <= count <= words.shape[1]):
        raise ValueError('invalid aligned K2 projection ABI')
    width, capacity = generators.shape[1], words.shape[1]
    with jax.named_scope('beam_k2_suffix_projection'):
        lanes = jnp.arange(capacity, dtype=jnp.int32)
        packed = words[0:1, :]
        length = words[2:3, :].astype(jnp.int32)
        flat = generators.reshape(-1)
        source = jnp.arange(width, dtype=jnp.int32)[:, None]
        for reverse_index in range(3):
            step = jnp.maximum(length - 1 - reverse_index, 0)
            move = ((packed >> (5 * step).astype(jnp.uint32)) & jnp.uint32(31)).astype(jnp.int32)
            projected = jnp.take(flat, move * width + source, mode='clip')
            source = jnp.where(reverse_index < length, projected, source)
        return jnp.where(lanes < count, source, jnp.int32(0))
