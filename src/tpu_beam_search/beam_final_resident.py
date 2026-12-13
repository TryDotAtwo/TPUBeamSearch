"""Merge the frozen physical A/B prefixes of each logical FINAL shard."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_external_sort import pallas_sort_unique_candidates


def pallas_final_resident_view(a, b, controls, prior_error, *, interpret=False):
    """Return merged metadata [2*S,8,C], physical prefix counts and local error.

    C is the physical bank capacity in the CUDA comparison, in multiples of
    128 slots. Each live count may take any value from zero to C.
    The caller drains resident writers and DMA before entry. Dirty, busy,
    fatal, prior error or an over-capacity count rejects every local prefix.
    Within a shard, sort Hash128 by unsigned high/low words and choose the
    minimum (score, uint64 parent, packed route) per hash. The CUDA S4
    invalid-score sentinel is UINT32_MAX. Refill A first, then B, without
    applying an online cutoff. Logical shards have independent hash domains.
    """
    if (a.ndim != 3 or not 1 <= a.shape[0] <= 64 or a.shape[1] != 8
            or not a.shape[2] or a.shape[2] % 128 or b.shape != a.shape
            or controls.shape != (a.shape[0], 8, 128)
            or prior_error.shape != (1, 128)
            or any(x.dtype != jnp.uint32 for x in (a, b, controls, prior_error))):
        raise ValueError('invalid frozen resident ABI')
    shards, _, capacity = a.shape
    padded = 1 << (2 * capacity - 1).bit_length()
    if padded >= 1 << 31:
        raise ValueError('final union sort exceeds signed tile indexing')
    tiles = capacity // 128

    def check(control, prior, error):
        bad = prior[0, 0] != 0
        for shard in range(shards):
            bad |= (control[shard, 0, 0] > capacity) | (control[shard, 1, 0] > capacity)
            for row in (2, 3, 4, 5, 7):
                bad |= control[shard, row, 0] != 0
        error[0, :] = jnp.where(jnp.arange(128) == 0, bad.astype(jnp.uint32), jnp.uint32(0))

    error = pl.pallas_call(check, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
        interpret=interpret, name='beam_final_frozen_prefix_gate')(controls, prior_error)

    def prepare(ar, br, control, fault, records):
        tile = pl.program_id(0)
        first_bank = tile < tiles
        words = jnp.where(first_bank, ar[...], br[...])
        count = jnp.where(first_bank, control[0, 0], control[1, 0])
        slot = (tile % tiles * 128 + jnp.arange(128)).astype(jnp.uint32)
        live = ((tile < 2 * tiles) & (slot < count) & (fault[0, 0] == 0)
                & (words[6] != jnp.uint32(0xffffffff)))
        position = (tile * 128 + jnp.arange(128)).astype(jnp.uint32)
        records[...] = jnp.concatenate((words, jnp.zeros((1, 128), jnp.uint32),
            live[None, :].astype(jnp.uint32), position[None, :]))

    bank_tile = pl.BlockSpec((8, 128), lambda t: (0, t % tiles))
    record_tile = pl.BlockSpec((11, 128), lambda t: (0, t))
    pack = pl.pallas_call(prepare, out_shape=jax.ShapeDtypeStruct((11, padded), jnp.uint32),
        in_specs=(bank_tile, bank_tile, pl.BlockSpec((8, 128)), pl.BlockSpec((1, 128))),
        out_specs=record_tile, grid=(padded // 128,), interpret=interpret,
        name='beam_final_union_prepare')

    def split(records, banks, clean):
        tile = pl.program_id(1)
        live = records[9, :] != 0
        neutral = jnp.where(jnp.arange(8)[:, None] == 6, jnp.uint32(0xffffffff), jnp.uint32(0))
        banks[0, :, :] = jnp.where(live[None, :], records[:8, :], neutral)
        # Each bank owns a consecutive run of tiles and its own count window.
        @pl.when(tile == 0)
        def initialize():
            clean[...] = jnp.zeros((1, 1, 128), jnp.uint32)
        count = clean[0, 0, 0] + jnp.sum(live.astype(jnp.int32)).astype(jnp.uint32)
        clean[0, 0, :] = jnp.where(jnp.arange(128) == 0, count, jnp.uint32(0))

    unpack = pl.pallas_call(split,
        out_shape=(jax.ShapeDtypeStruct((2, 8, capacity), jnp.uint32),
                   jax.ShapeDtypeStruct((2, 1, 128), jnp.uint32)),
        in_specs=(pl.BlockSpec((11, 128), lambda bank, t: (0, bank * tiles + t)),),
        out_specs=(pl.BlockSpec((1, 8, 128), lambda bank, t: (bank, 0, t)),
                   pl.BlockSpec((1, 1, 128), lambda bank, t: (bank, 0, 0))),
        grid=(2, tiles), interpret=interpret, name='beam_final_split_logical_union')

    def merge(pair):
        ar, br, control = pair
        records = pack(ar, br, control, error)
        winners = pallas_sort_unique_candidates(records, mode='stream4', interpret=interpret)
        banks, counts = unpack(winners)
        return banks, counts[:, 0, 0]

    # Schedule one logical union at a time; the temporary sort geometry is 2*C
    # rounded up to a power of two, independent of the number of logical shards.
    meta, counts = jax.lax.map(merge, (a, b, controls))
    clean = jnp.pad(counts.reshape(1, 2 * shards), ((0, 0), (0, 128 - 2 * shards)))
    return meta.reshape(2 * shards, 8, capacity), clean, error
