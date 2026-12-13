"""Inject an S3 refusal after a pre-S3 S4 commit and verify rollback rows."""
import os
import sys

import jax
import jax.numpy as jnp

from tpu_beam_search import beam_ring_round
from tpu_beam_search.beam_s4_s5_service import _pack_histogram_rows
from validation import tpu_v5e4_s4_peer_dma_probe as peer_probe


_original_collect_factory = beam_ring_round.make_ring_stream3_collect_call


def _collect_factory(*factory_args, **factory_kwargs):
    collect = _original_collect_factory(*factory_args, **factory_kwargs)

    def checked_collect(*args, **kwargs):
        pre_value = kwargs.get('pre_collect_value')
        if pre_value is None:
            return collect(*args, **kwargs)

        base_pairs, base_epoch, _base_slots = pre_value
        before_a, before_b = _pack_histogram_rows(base_pairs, interpret=False)
        before_a, before_b = jax.lax.optimization_barrier((before_a, before_b))
        result = collect(*args, **kwargs)

        pre_index = 4 + int(kwargs.get('work_fn') is not None)
        _serviced_pairs, serviced_epoch, _service_error, _jobs = result[pre_index]
        after_a, after_b = _pack_histogram_rows(base_pairs, interpret=False)
        rows_unchanged = jnp.all(before_a == after_a) & jnp.all(before_b == after_b)
        prior_service = jnp.any(base_epoch != 0)
        committed_now = jnp.any(serviced_epoch != base_epoch)
        inject = prior_service & committed_now
        injected_error = jnp.where(rows_unchanged, jnp.uint32(1), jnp.uint32(2))
        rank = jax.lax.axis_index('core')
        jax.debug.print(
            'ROLLBACK-PROBE rank={} prior={} committed={} rows_unchanged={} inject={}',
            rank, prior_service, committed_now, rows_unchanged, inject)
        local_error = jnp.where(inject, jnp.full_like(result[3], injected_error), result[3])
        return (*result[:3], local_error, *result[4:])

    return checked_collect


def main():
    if len(sys.argv) != 2:
        raise ValueError('expected one JSON output path')
    output = sys.argv[1]
    os.environ['TPU_TEST_S4_PEER_DMA'] = '1'
    os.environ['TPU_TEST_S2_OVERLAP'] = '1'
    os.environ['TPU_TEST_BOUNDED_LIVE'] = '1'
    os.environ['TPU_TEST_SCORE_SPREAD'] = '0'
    beam_ring_round.make_ring_stream3_collect_call = _collect_factory
    sys.argv = [sys.argv[0], 'denied', output]
    peer_probe.main()


if __name__ == '__main__':
    main()
