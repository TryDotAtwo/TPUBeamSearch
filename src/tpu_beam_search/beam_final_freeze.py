"""One final A/B snapshot shared by the exact threshold and materialization."""

from functools import partial
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from .beam_final_resident import pallas_final_resident_view
from .beam_final_locators import compact_final_locators
from .beam_s5_request import make_s5_request_call
from .beam_threshold import distributed_exact_threshold


class FrozenFinalView(NamedTuple):
    records: jax.Array
    counts: jax.Array
    threshold: jax.Array
    error: jax.Array
    flush_error: jax.Array


def make_final_freeze_call(mesh, *, bins, interpret=False):
    """Freeze under the active cutoff, then choose a fresh final cutoff.

    Ring writers have drained. The final call can choose winners directly
    from the admitted bank prefixes because it never reopens the banks.
    """
    agree = make_s5_request_call(mesh, interpret=interpret)

    def admission(state, prior_error):
        # The factory can be built under an Auto mesh. Allocate controls in
        # the caller's Manual shard_map context, where the freeze is traced.
        no_error = jnp.zeros((1, 128), jnp.uint32)
        no_cutoff = jnp.full((1,), 0xffffffff, jnp.uint32)
        # Retain the final admission bound of one job per nonempty bank,
        # including cleaning now performed by the private frozen union.
        clean, dirty = state.controls[:, :2, 0], state.controls[:, 2:4, 0]
        capacity = jnp.uint32(state.a.shape[2])
        nonempty = (clean != 0) | (dirty != 0)
        jobs = jnp.sum(nonempty, dtype=jnp.uint32)
        invalid = (jnp.any((clean > capacity) | (dirty > capacity - jnp.minimum(clean, capacity)))
                   | jnp.any(state.controls[:, 4:6, 0] != 0)
                   | jnp.any(state.controls[:, 7, 0] != 0)
                   | (jobs > jnp.uint32(0xffffffff) - state.epoch[0, 0]))
        # Rank MAX gives priority to a bank fault over an earlier stage fault.
        status = jnp.where(invalid, jnp.uint32(2), (prior_error[0, 0] != 0).astype(jnp.uint32))
        status = agree(no_error.at[0, 0].set(status))[0, 0]
        active = state.threshold_active[0, 0] == 0
        value = jnp.where(active, state.threshold_a[0, 0], state.threshold_b[0, 0])
        initialized = jnp.where(active, state.threshold_a[1, 0], state.threshold_b[1, 0])
        cutoff = jnp.where(initialized != 0, value, no_cutoff[0])[None]

        return status, cutoff

    def freeze_view(a, b, controls, status, cutoff, beam, *, delivery_only, locators=False):
        no_error = jnp.zeros((1, 128), jnp.uint32)
        no_cutoff = jnp.full((1,), 0xffffffff, jnp.uint32)
        rejected = no_error.at[0, 0].set(jnp.uint32(status != 0))
        if locators:
            records, counts, local_error, histogram = compact_final_locators(
                a, b, controls, rejected, cutoff, bins=bins, preserve_positions=True)
        else:
            records, counts, local_error, histogram = pallas_final_resident_view(
                a, b, controls, rejected, prior_cutoff=cutoff, histogram_bins=bins,
                include_dirty=True, delivery_only=delivery_only, interpret=interpret)
        error = lax.cond(status == 0, lambda: agree(local_error), lambda: rejected)

        def choose_cutoff():
            # With no prior, the scan gives the donor's fresh Kth key or
            # UINT32_MAX underfill. Final selection consumes only the value.
            prior = jnp.zeros((2, 128), jnp.uint32)
            return distributed_exact_threshold(histogram, beam, prior, bins=bins,
                                               ranks=mesh.size)[0, :1]

        threshold = lax.cond(error[0, 0] == 0, choose_cutoff, lambda: no_cutoff)
        counts = jnp.where(error[0, 0] == 0, counts, jnp.zeros_like(counts))
        flush_error = jnp.where(status == 1, no_error, error)
        return FrozenFinalView(records, counts, threshold, error, flush_error)

    def freeze(state, beam, prior_error, *, delivery_only=False):
        status, cutoff = admission(state, prior_error)
        return freeze_view(state.a, state.b, state.controls, status, cutoff, beam,
                           delivery_only=delivery_only)

    def with_consumer(state, beam, prior_error, consume, *, compact_span, delivery_only=False,
                      consume_locators=None):
        """Run a fixed-shape consumer before releasing the shorter resident view."""
        status, cutoff = admission(state, prior_error)
        a, b, controls = state.a, state.b, state.controls
        capacity = a.shape[2]
        if (not isinstance(compact_span, int) or compact_span < 128
                or compact_span & (compact_span - 1) or compact_span >= capacity):
            raise ValueError('compact final span must be a power of two below bank capacity')

        def finish(span, locators=False):
            prefix_a, prefix_b = a[:, :, :span], b[:, :, :span]
            view = freeze_view(prefix_a, prefix_b, controls, status, cutoff, beam,
                               delivery_only=delivery_only, locators=locators)
            args = (view.records, view.counts, view.threshold, beam, view.error)
            result = (consume_locators(*args, prefix_a, prefix_b, controls) if locators
                      else consume(*args))
            return result, view.threshold, view.flush_error

        # Final selection issues collectives. Every rank must choose the same
        # storage geometry even when only one shard exceeds the compact span.
        totals = jnp.sum(controls[:, :4, 0], axis=1, dtype=jnp.uint32)
        required = jnp.where(status == 0, jnp.max(totals), jnp.uint32(0))
        wire = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(required)
        fits = agree(wire)[0, 0] <= compact_span
        locators = delivery_only and consume_locators is not None
        return lax.cond(fits, lambda: finish(compact_span, locators), lambda: finish(capacity))

    freeze.with_consumer = with_consumer
    freeze.for_delivery = partial(freeze, delivery_only=True)
    freeze.for_delivery.with_consumer = partial(with_consumer, delivery_only=True)
    return freeze
