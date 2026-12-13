"""Experimental independent S4-pair transactions, not the search dispatcher.

The caller owns all A/B pairs and their histograms exclusively until the result
has been agreed and committed. Pair work is independent in the JAX graph; this
does not establish simultaneous execution or safe overlap with S3/S5. Every
rank must enter the same calls in the same order, including empty ranks.
"""
import jax
import jax.numpy as jnp

from .beam_s4_ready import pallas_claim_ready
from .beam_s4_service import pallas_service_s4_pair
from .beam_s4_s5_service import _fatal, _with_fatal, capture_service_threshold, make_s4_service_call
from .beam_s5_request import make_s5_request_call


def make_parallel_s4_service_call(mesh, *, bins, clean_ready_threshold, dirty_trigger,
                                  force_dirty=False, force_clean=False, receive_reserve=0,
                                  interpret=False, experimental_scatter_histogram=False):
    """Service distinct pairs from a shared threshold, with an exact slow fallback.

    Claims are first computed without mutating any pair. If a rank has a prior
    fatal or the completed-job counter lacks room for all predicted jobs, all
    ranks use the original serial implementation. Otherwise each pair receives
    a distinct preassigned counter value and can execute independently. A
    post-commit all-rank check makes any unexpected claim, counter or control
    mismatch fatal; such an output must never be published as a valid depth.
    """
    agree = make_s5_request_call(mesh, interpret=interpret)
    serial = make_s4_service_call(mesh, bins=bins,
        clean_ready_threshold=clean_ready_threshold, dirty_trigger=dirty_trigger,
        force_dirty=force_dirty, force_clean=force_clean, receive_reserve=receive_reserve,
        interpret=interpret, experimental_scatter_histogram=experimental_scatter_histogram)

    def call(pairs, epoch, slots):
        pairs = tuple(pairs)
        if not 1 <= len(pairs) <= 64:
            raise ValueError('one to 64 logical S4 pairs required')
        threshold = capture_service_threshold(slots, interpret=interpret)
        predicted = tuple(pallas_claim_ready(pair[2], capacity=pair[0].shape[1],
            clean_ready_threshold=clean_ready_threshold, dirty_trigger=dirty_trigger,
            force_dirty=force_dirty, force_clean=force_clean,
            receive_reserve=receive_reserve, interpret=interpret)[1] for pair in pairs)
        enabled = jnp.stack(tuple(job[0, 0] for job in predicted))
        total = jnp.sum(enabled, dtype=jnp.uint32)
        prefix = jnp.cumsum(enabled, dtype=jnp.uint32) - enabled
        overflow = total > (jnp.uint32(0xffffffff) - epoch[0, 0])
        local = _fatal(tuple(pair[2] for pair in pairs), interpret=interpret)
        local = local.at[0, 0].max(overflow.astype(jnp.uint32))
        fallback = agree(local)

        def fast(_):
            updated, jobs = [], []
            mismatch = jnp.bool_(False)
            completed = jnp.uint32(0)
            for index, pair in enumerate(pairs):
                individual_epoch = epoch.at[0, 0].add(prefix[index])
                result = pallas_service_s4_pair(*pair, individual_epoch, threshold,
                    bins=bins, clean_ready_threshold=clean_ready_threshold,
                    dirty_trigger=dirty_trigger, force_dirty=force_dirty,
                    force_clean=force_clean, receive_reserve=receive_reserve,
                    interpret=interpret, experimental_scatter_histogram=experimental_scatter_histogram)
                updated.append(result[:6])
                jobs.append(result[7])
                expected_epoch = individual_epoch.at[0, 0].add(enabled[index])
                mismatch |= jnp.any(result[6] != expected_epoch) | jnp.any(result[7] != predicted[index])
                mismatch |= result[2][7, 0] != 0
                # The returned epoch depends on the physical record, histogram
                # and control commit; summing it joins every pair's completion.
                completed += result[6][0, 0] - individual_epoch[0, 0]
            local_error = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(mismatch.astype(jnp.uint32))
            common_error = agree(local_error)
            final_pairs = tuple((p[0], p[1], _with_fatal(p[2], common_error, interpret=interpret),
                                 p[3], p[4], p[5]) for p in updated)
            return final_pairs, epoch.at[0, 0].add(completed), common_error, tuple(jobs)

        return jax.lax.cond(fallback[0, 0] != 0, lambda _: serial(pairs, epoch, slots), fast, None)

    return call
