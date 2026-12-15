"""Frozen A/B union for one logical final shard at a time."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_ab_union import bounded_bank_union
from .beam_external_sort import NATIVE_WINNER_SORT_LIMIT
from .beam_s4_commit import make_s4_winner_selector, switch_s4_sort_width
from .beam_stream3_capacity import MAX_BANK_CAPACITY, MAX_LOGICAL_SHARDS


def pallas_final_resident_view(a, b, controls, prior_error, *, prior_cutoff=None,
                               histogram_bins=None, include_dirty=False,
                               delivery_only=False, interpret=False):
    """Deduplicate each logical shard's frozen A/B prefixes before selection.

    Returns winner metadata ``[2*S,8,C]`` in CUDA sibling order
    ``A0,B0,A1,B1,...``, clean counts padded to 128 lanes, and one local
    error flag. Hash128 is the logical-shard deduplication key. For each hash,
    Stream4 keeps the minimum ``(score_key, uint64 parent_idx, route_packed)``
    record, then places the ordered winners in A followed by B. This is the
    same union used by exact request-2 thresholding and final selection.

    ``C`` is one physical bank capacity in records. The union
    span is chosen on device from the live prefix lengths of one logical
    shard. Inputs must be frozen after writer and DMA drains. Busy,
    fatal, prior-error, or over-capacity controls reject all prefixes.
    The final driver can include admitted dirty tails with ``include_dirty``
    after writers have drained. No bank or S4 state is updated.
    ``prior_cutoff`` prunes both siblings before the histogram and selection.

    With ``histogram_bins``, also return the low and high words of each
    bin, padded to 128 bins per tile. Only live winners below the bin limit
    contribute. Both words are zero on rejection.

    ``delivery_only`` returns ``[2*S,4,C]`` with parent low/high, score and
    route after deduplication and histogram accumulation.
    """
    if (a.ndim != 3 or not 1 <= a.shape[0] <= MAX_LOGICAL_SHARDS or a.shape[1] != 8
            or not a.shape[2] or a.shape[2] % 128 or a.shape[2] > MAX_BANK_CAPACITY
            or a.shape[2] & (a.shape[2] - 1) or b.shape != a.shape
            or controls.shape != (a.shape[0], 8, 128)
            or prior_error.shape != (1, 128)
            or any(x.dtype != jnp.uint32 for x in (a, b, controls, prior_error))):
        raise ValueError('invalid frozen resident ABI')
    shards, _, capacity = a.shape
    union_capacity = 2 * capacity
    # Histogram bins and downstream local phase counts are uint32. Ordinary
    # sessions impose the stricter distributed signed32 capacity plan.
    if shards * union_capacity > 0xffffffff:
        raise ValueError('frozen resident count can exceed uint32')
    planes = 4 if delivery_only else 8
    neutral = jnp.where(jnp.arange(planes)[:, None] == planes - 2,
                        jnp.uint32(0xffffffff), jnp.uint32(0))
    # The frozen view treats the sentinel as invalid even within a clean prefix.
    cutoff = jnp.array([0xfffffffe], jnp.uint32)
    if prior_cutoff is not None:
        if prior_cutoff.shape != (1,) or prior_cutoff.dtype != jnp.uint32:
            raise ValueError('invalid frozen prior cutoff')
        cutoff = jnp.minimum(cutoff, prior_cutoff)
    initial_histogram = None
    if histogram_bins is not None:
        if type(histogram_bins) is not int or not 0 < histogram_bins <= 0x7fffff80:
            raise ValueError('invalid frozen histogram bin count')
        width = ((histogram_bins + 127) // 128) * 128
        initial_histogram = jnp.zeros((width,), jnp.uint32)

    def check(control, prior, error):
        bad = prior[0, 0] != 0
        for shard in range(shards):
            for slot in (0, 1):
                clean, dirty = control[shard, slot, 0], control[shard, slot + 2, 0]
                bad |= clean > capacity
                if include_dirty:
                    bad |= dirty > capacity - jnp.minimum(clean, capacity)
                else:
                    bad |= dirty != 0
            for row in (4, 5, 7):
                bad |= control[shard, row, 0] != 0
        error[0, :] = jnp.where(
            jnp.arange(128) == 0, bad.astype(jnp.uint32), jnp.uint32(0))

    if shards <= 64:
        error = pl.pallas_call(
            check,
            out_shape=jax.ShapeDtypeStruct((1, 128), jnp.uint32),
            interpret=interpret,
            name='beam_final_frozen_prefix_gate',
        )(controls, prior_error)
    else:
        clean, dirty = controls[:, :2, 0], controls[:, 2:4, 0]
        bad_dirty = dirty > capacity - jnp.minimum(clean, capacity) if include_dirty else dirty != 0
        bad = ((prior_error[0, 0] != 0) | jnp.any(clean > capacity) | jnp.any(bad_dirty)
               | jnp.any(controls[:, 4:6, 0] != 0) | jnp.any(controls[:, 7, 0] != 0))
        error = jnp.zeros_like(prior_error).at[0, 0].set(bad.astype(jnp.uint32))

    # Small dirty pairs fit one native sort. Preserve the per-bank merge
    # for larger pairs, without writing new banks or publishing S4 controls.
    # The delivery projection can consume one bounded native sort across
    # both banks. Only larger pairs need their dirty tails prepared first.
    native_pair = delivery_only and include_dirty and capacity in (32768, 131072)
    pair_limit = 32768 if native_pair else NATIVE_WINNER_SORT_LIMIT
    prepare_dirty = include_dirty and union_capacity > pair_limit
    if prepare_dirty:
        select_winners = make_s4_winner_selector(interpret=interpret)

        @jax.jit
        def clean_bank(words, clean, live):
            def prepare_width(width, dirty_width):
                def prepare(records, count, clean_count, cutoff):
                    winners, unique = select_winners(
                        records[:, :width], count, clean_count, cutoff,
                        dirty_width=dirty_width)
                    return jnp.pad(winners, ((0, 0), (0, capacity - width))), unique[0, 0]

                return prepare

            return switch_s4_sort_width(capacity, live[None], prepare_width,
                                        words, live[None], clean, cutoff)

    def merge(histogram, pair):
        ar, br, control = pair
        clean_a, clean_b = control[:2, 0]
        amount_a, amount_b = clean_a, clean_b
        if include_dirty:
            amount_a, amount_b = control[:2, 0] + control[2:4, 0]
        if prepare_dirty:
            wide = amount_a + amount_b > pair_limit
            with jax.named_scope('final_prepare_dirty_bank'):
                ar, amount_a = jax.lax.cond(wide & (amount_a != clean_a),
                    lambda: clean_bank(ar, clean_a, amount_a), lambda: (ar, amount_a))
                br, amount_b = jax.lax.cond(wide & (amount_b != clean_b),
                    lambda: clean_bank(br, clean_b, amount_b), lambda: (br, amount_b))

        def finish(winners, total):
            next_histogram = histogram
            if histogram is not None:
                def count_winners():
                    scores = winners[6]
                    live = ((jnp.arange(scores.size, dtype=jnp.uint32) < total)
                            & (scores < jnp.uint32(histogram_bins)))
                    destinations = jnp.where(live, scores, jnp.uint32(width)).astype(jnp.int32)
                    return histogram.at[destinations].add(live.astype(jnp.uint32), mode='drop')

                with jax.named_scope('final_resident_histogram'):
                    next_histogram = jax.lax.cond(total != 0, count_winners, lambda: histogram)

            if delivery_only:
                winners = winners[4:]
            tail = jnp.broadcast_to(neutral, (planes, union_capacity - winners.shape[1]))
            padded = jnp.concatenate((winners, tail), axis=1)
            banks = padded.reshape((planes, 2, capacity)).transpose((1, 0, 2))
            first = jnp.minimum(total, jnp.uint32(capacity))
            return next_histogram, (banks, jnp.stack((first, total - first)))

        return bounded_bank_union(ar, br, amount_a, amount_b, cutoff, finish,
                                  interpret=interpret, native_pair_32k=native_pair)

    histogram, (meta, counts) = jax.lax.cond(
        error[0, 0] == 0,
        lambda: jax.lax.scan(merge, initial_histogram, (a, b, controls)),
        lambda: (initial_histogram, (jnp.broadcast_to(neutral, (shards, 2, planes, capacity)),
                                     jnp.zeros((shards, 2), jnp.uint32))),
    )
    clean = jnp.pad(
        counts.reshape((1, 2 * shards)),
        ((0, 0), (0, (-2 * shards) % 128)),
    )
    outputs = (meta.reshape((2 * shards, planes, capacity)), clean, error)
    if histogram is None:
        return outputs
    # One rank's admitted resident rows fit in the low histogram word.
    return (*outputs, jnp.stack((histogram, jnp.zeros_like(histogram))))
