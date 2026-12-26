"""Merge or sort an admitted logical A/B union over its live records."""
import jax
from jax import lax
import jax.numpy as jnp

from .beam_external_sort import pallas_external_stream4_dedup
from .beam_s4_merge import clean_prefix_is_sorted, merge_sorted_dirty, sort_s4_batch, sorted_union_score_mask


def short_union_span(capacity):
    """Largest ordinary short merge before full-bank and paired-bank passes."""
    return min(capacity, 32768)


def bounded_bank_union(a, b, amount_a, amount_b, cutoff, finish, *,
                       scores_only=False, interpret=False, assume_sorted=False,
                       on_unsorted=None, native_pair_32k=False):
    """Apply a fixed-shape consumer to the ordered unique A/B winners.

    The caller validates both clean counts against their bank capacity.
    `finish(records, count)` consumes a packed prefix. With `scores_only`,
    `finish(scores, keep)` can accumulate directly from the uncompressed
    winners. The result shape must agree across spans. Arbitrary clean
    prefixes still use full sort-and-reduce. ``assume_sorted`` instead checks
    strict hash order in the selected span and calls ``on_unsorted`` on failure;
    it omits the general repair sort from the compiled graph.
    """
    if assume_sorted and on_unsorted is None:
        raise ValueError('sorted-only union requires an invalid-order result')
    capacity = a.shape[1]
    span_base = short_union_span(capacity)
    widths = tuple(dict.fromkeys((max(128, span_base // 32),
                                 max(128, span_base // 4), span_base,
                                 capacity, 2 * capacity)))

    def union_span(width):
        bank_width = min(width, capacity)

        def union(ar, br, clean_a, clean_b):
            ar = ar[:, :bank_width]
            br = br[:, :bank_width]
            live = clean_a + clean_b
            a_prefix = jnp.pad(ar, ((0, 0), (0, width - bank_width)))

            def sort():
                # The leading pad allows B to start at any live A count.
                b_padded = jnp.pad(br, ((0, 0), (bank_width, width - bank_width)))
                b_prefix = lax.dynamic_slice_in_dim(b_padded, bank_width - clean_a.astype(jnp.int32),
                                                    width, axis=1)
                packed = jnp.where(jnp.arange(width) < clean_a, a_prefix, b_prefix)
                if native_pair_32k and width == 32768:
                    # Unsorted clean and dirty rows from both banks share
                    # one exact Hash128/score/parent64/route comparison.
                    with jax.named_scope('final_pair_native_32k'):
                        winners, count = sort_s4_batch(
                            packed[None], jnp.zeros_like(live[None]), live[None],
                            cutoff, eight_rank_routes=True, ordinal_sort=True)
                        return winners[0], count[0]
                return pallas_external_stream4_dedup(packed, live[None], cutoff,
                                                     interpret=interpret)

            def merge():
                def two_banks():
                    if scores_only:
                        return sorted_union_score_mask(a_prefix, clean_a, br, clean_b,
                                                       cutoff[0], interpret=interpret)
                    return merge_sorted_dirty(a_prefix, clean_a, cutoff[0], br, clean_b,
                                              interpret=interpret)

                if width > capacity:
                    return two_banks()

                def one_bank():
                    if scores_only:
                        scores = jnp.where(clean_a != 0, ar[6], br[6])
                        keep = (jnp.arange(width) < live) & (scores <= cutoff[0])
                        return scores, keep
                    records = jnp.where(clean_a != 0, ar, br)
                    return merge_sorted_dirty(records, live, cutoff[0])

                return lax.cond((clean_a == 0) | (clean_b == 0), one_bank, two_banks)

            sorted_unique = clean_prefix_is_sorted(ar, clean_a) & clean_prefix_is_sorted(br, clean_b)
            if assume_sorted:
                def finish_merge():
                    records, count = merge()
                    return finish(records, count) if scores_only else finish(records, count[0, 0])

                return lax.cond(sorted_unique, finish_merge, on_unsorted)
            if scores_only:
                def sort_scores():
                    records, count = sort()
                    return records[6], jnp.arange(width) < count[0, 0]

                return finish(*lax.cond(sorted_unique, merge, sort_scores))
            records, count = lax.cond(sorted_unique, merge, sort)
            return finish(records, count[0, 0])
        return union

    live = amount_a + amount_b
    branch = jnp.sum(live > jnp.array(widths[:-1], jnp.uint32), dtype=jnp.int32)
    return lax.switch(branch, tuple(map(union_span, widths)), a, b, amount_a, amount_b)
