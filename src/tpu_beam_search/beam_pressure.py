"""Request 2: clean both physical banks, publish their exact union cutoff, clean again."""
from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_final_threshold import make_final_threshold_call
from .beam_s4_commit import pallas_run_reserved_s4
from .beam_s4_s5_service import capture_service_threshold
from .beam_s5_epoch_state import pallas_s5_complete_epoch
from .beam_threshold_publish import pallas_publish_periodic_threshold


_INVALID = 0xffffffff


def _union_scores(own, other, control, *, bank, interpret):
    """One score per hash across two hash-sorted, independently unique physical prefixes."""
    capacity = own.shape[1]

    def kernel(rows, sibling, c, scores):
        target = rows[...]
        other_count = c[1 - bank, 0].astype(jnp.int32)
        low = jnp.zeros(128, jnp.int32)
        high = jnp.full(128, other_count, jnp.int32)

        def lookup(index):
            # TPU dynamic_gather can select within one 128-lane register, but
            # not across the registers of an entire physical bank. Visit only
            # tiles requested by at least one lane and gather within each tile.
            clipped = jnp.minimum(index, capacity - 1)
            tile_ids = clipped // 128
            positions = jnp.broadcast_to((clipped % 128)[None], (8, 128))

            def visit(tile, result):
                selected = tile_ids == tile

                def gather(previous):
                    window = sibling[:, pl.ds(tile * 128, 128)]
                    values = jnp.take_along_axis(window, positions, axis=1)
                    return jnp.where(selected[None], values, previous)

                return jax.lax.cond(jnp.any(selected), gather, lambda previous: previous, result)

            return jax.lax.fori_loop(0, capacity // 128, visit, jnp.zeros((8, 128), jnp.uint32))

        def bisect(_, bounds):
            lo, hi = bounds
            mid = (lo + hi) // 2
            probe = lookup(mid)
            # Little-endian uint32 ABI, CUDA orders by (uint64 hi, uint64 lo).
            less = probe[0] < target[0]
            for word in (1, 2, 3):
                less = (probe[word] < target[word]) | ((probe[word] == target[word]) & less)
            right = (lo < hi) & less
            return jnp.where(right, mid + 1, lo), jnp.where((lo < hi) & ~right, mid, hi)

        found, _ = jax.lax.fori_loop(0, capacity.bit_length(), bisect, (low, high))
        match = lookup(found)
        same = (found < other_count) & jnp.all(match[:4] == target[:4], axis=0)
        # A contributes min(A,B) for shared hashes. B contributes only B-only hashes.
        # Mosaic TPU does not lower unsigned arith.minui for vector registers.
        shared_score = jnp.where(target[6] <= match[6], target[6], match[6]) if bank == 0 else jnp.uint32(_INVALID)
        value = jnp.where(same, shared_score, target[6])
        valid = pl.program_id(0) * 128 + jnp.arange(128) < c[bank, 0]
        scores[0, :] = jnp.where(valid, value, jnp.uint32(_INVALID))

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((1, capacity), jnp.uint32),
        in_specs=(pl.BlockSpec((8, 128), lambda t: (0, t)), pl.BlockSpec((8, capacity)),
                  pl.BlockSpec((8, 128))), out_specs=pl.BlockSpec((1, 128), lambda t: (0, t)),
        grid=(capacity // 128,), interpret=interpret, name='beam_pressure_exact_union_scores'
    )(own, other, control)


def _make_physical_flush(*, bins, interpret, experimental_scatter_histogram=False):
    """Run one ordered physical S4 job per bank, including empty prefixes."""
    run_reserved = jax.jit(partial(pallas_run_reserved_s4, bins=bins, interpret=interpret,
                                   experimental_scatter_histogram=experimental_scatter_histogram))

    @jax.jit
    def flush_pair(pair, epoch, threshold):
        a, b, control, ha, hb, active = pair
        residents, hist_a, hist_b = [], [], []
        for bank, resident in enumerate((a, b)):
            def reserve(c, h, e, out):
                # The preceding completed physical commit owns the epoch token.
                ready = e[0, 0] < jnp.uint32(_INVALID)
                state = jnp.stack((c[bank, 0], c[bank + 2, 0], ready.astype(jnp.uint32), h[0, bank]))
                out[...] = jnp.where(jnp.arange(128)[None] == 0, state[:, None], jnp.uint32(0))
            physical = pl.pallas_call(reserve, out_shape=jax.ShapeDtypeStruct((4, 128), jnp.uint32),
                interpret=interpret, name='beam_pressure_claim_physical')(control, active, epoch)
            records, ah, bh, done = run_reserved(resident, ha[bank], hb[bank], physical, threshold)
            residents.append(records)
            hist_a.append(ah)
            hist_b.append(bh)

            def release(c, h, e, completed, co, ho, eo):
                rows, lanes = jnp.arange(8)[:, None], jnp.arange(128)[None]
                values = jnp.where(rows == bank, completed[0, 0],
                    jnp.where(rows == bank + 2, completed[1, 0],
                    jnp.where(rows == bank + 4, completed[2, 0], c[...])))
                co[...] = jnp.where(lanes == 0, values, c[...])
                ho[...] = jnp.where(lanes == bank, completed[3, 0], h[...])
                eo[...] = jnp.where((jnp.arange(4)[:, None] == 0) & (lanes == 0),
                                    e[0, 0] + jnp.uint32(1), e[...])
            control, active, epoch = pl.pallas_call(release,
                out_shape=tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (control, active, epoch)),
                interpret=interpret, name='beam_pressure_release_physical')(control, active, epoch, done)
        return (*residents, control, tuple(hist_a), tuple(hist_b), active), epoch

    def flush(pairs, epoch, slots):
        threshold = capture_service_threshold(slots, interpret=interpret)
        cleaned = []
        for pair in pairs:
            pair, epoch = flush_pair(pair, epoch, threshold)
            cleaned.append(pair)
        return tuple(cleaned), epoch
    return flush


def make_pressure_service_call(mesh, *, bins, interpret=False, experimental_scatter_histogram=False):
    """Execute an already agreed pressure request on frozen S4 pairs.

    Caller drains pending jobs/writers and agrees on fatal, busy, capacity and
    counter bounds before entering. Each of 1..64 pairs uses the same S4
    physical capacity (power of two, 128..16384) and the ordinary S4/S5 ABIs.
    Every rank runs both sweeps even when all its physical prefixes are empty.
    The exact union uses only score scratch; each physical bank keeps its own
    winners, histogram versions and write selector. The trailing common error
    tile is zero after the caller's successful collective admission check.
    """
    if type(bins) is not int or not 0 < bins < _INVALID:
        raise ValueError('invalid pressure score range')
    flush = _make_physical_flush(bins=bins, interpret=interpret,
                                 experimental_scatter_histogram=experimental_scatter_histogram)
    exact = make_final_threshold_call(mesh, bins=bins, interpret=interpret)
    union_scores = jax.jit(partial(_union_scores, interpret=interpret), static_argnames=('bank',))

    def call(pairs, epoch, slots, beam):
        if not 1 <= len(pairs) <= 64 or pairs[0][0].ndim != 2:
            raise ValueError('pressure requires one to 64 logical resident pairs')
        capacity = pairs[0][0].shape[1]
        if not 128 <= capacity <= 16384 or capacity & (capacity - 1):
            raise ValueError('pressure S4 capacity must be a power of two in [128,16384]')
        width = (bins + 127) // 128 * 128
        for a, b, c, ha, hb, active in pairs:
            if (a.shape != (8, capacity) or b.shape != a.shape or c.shape != (8, 128)
                    or active.shape != (1, 128) or len(ha) != 2 or len(hb) != 2
                    or any(x.shape != (1, width) for x in (*ha, *hb))
                    or any(x.dtype != jnp.uint32 for x in (a, b, c, active, *ha, *hb))):
                raise ValueError('invalid pressure physical pair ABI')
        pairs, epoch = flush(pairs, epoch, slots)
        scores = []
        for a, b, control, *_ in pairs:
            scores.append(union_scores(a, b, control, bank=0))
            scores.append(union_scores(b, a, control, bank=1))
        # Both out-of-prefix lanes and duplicate B contributions carry UINT32_MAX.
        sizes = jnp.full((1, 128), capacity, jnp.uint32)
        cutoff = exact(jnp.concatenate(scores), sizes, beam)
        candidate = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(cutoff[0])
        candidate = candidate.at[1, 0].set((cutoff[0] != jnp.uint32(_INVALID)).astype(jnp.uint32))
        slots = pallas_publish_periodic_threshold(*slots, candidate, interpret=interpret)
        pairs, epoch = flush(pairs, epoch, slots)
        epoch = pallas_s5_complete_epoch(epoch, jnp.ones((1,), jnp.uint32), interpret=interpret)
        return pairs, epoch, slots, jnp.zeros((1, 128), jnp.uint32)

    return call
