"""Compare the grouped score schedulers through the actual depth control flow."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_beam_fixed_score_depth import fixed_score_inputs


@pytest.mark.parametrize('fail_ring', [-1, 1])
def test_prefetch_matches_serial_depth_schedule_with_asymmetric_ranks(monkeypatch, fail_ring):
    import tpu_beam_search.beam_fixed_score_depth as module
    import tpu_beam_search.beam_ring_candidate as ring_module

    monkeypatch.setattr(module, 'make_s5_request_call',
        lambda mesh, **kw: lambda packet: jax.lax.pmax(packet, 'test_rank'))

    def candidate_factory(mesh, **options):
        def candidate(state, parents, generators, central, zobrist, counts, scores,
                      bases, depth, beam, force, neutral, **tables):
            index = bases[0, 0] // 2
            offsets = bases[:, 0]
            selected = jnp.where(counts[0, :2] != 0, scores[:, 0, 0], jnp.uint32(0))
            seen = state.solved.at[0, offsets].set(selected)
            local_fault = ((jax.lax.axis_index('test_rank') == 0) & (index == fail_ring)).astype(jnp.uint32)
            common_fault = jax.lax.pmax(local_fault, 'test_rank')
            error = state.error.at[0, 0].max(common_fault)
            stop = state.stop.at[0, 0].set(jnp.uint32(1))
            result = (state._replace(solved=seen, error=error, stop=stop), jnp.zeros((1,), jnp.uint32))
            work_fn, work_value = tables.get('work_fn'), tables.get('work_value')
            if work_fn is not None:
                # A ring that fails returns the original private score slot.
                work_result = jax.lax.cond(common_fault != 0, lambda _: work_value,
                                           lambda _: work_fn(work_value), None)
                return (*result, work_result)
            return result
        return candidate

    monkeypatch.setattr(ring_module, 'make_ring_candidate_round_call', candidate_factory)
    monkeypatch.setattr(module, 'make_s4_service_call', lambda mesh, **kw:
        lambda pairs, epoch, slots: (pairs, epoch, jnp.zeros((1, 128), jnp.uint32), None))
    monkeypatch.setattr(module, 'make_final_depth_call', lambda mesh, **kw:
        lambda a, b, controls, threshold, beam, error, parents, generators, destination: (
            destination, jnp.zeros((4,), jnp.uint32), jnp.zeros((2, 128), jnp.uint32),
            jnp.zeros((2, 128), jnp.uint32), jnp.zeros((1, 128), jnp.uint32),
            jnp.zeros((1, 128), jnp.uint32), jnp.zeros((1,), jnp.uint32)))
    monkeypatch.setattr(module, '_resident_pairs', lambda streams, **kw: streams)
    monkeypatch.setattr(module, '_bank_arrays', lambda pairs, **kw: (pairs.a, pairs.b, pairs.controls))
    monkeypatch.setattr(module, '_pack_histograms', lambda pairs, **kw:
                        (pairs.hist_a, pairs.hist_b, pairs.hist_active))
    monkeypatch.setattr(module, 'capture_service_threshold', lambda slots, **kw: slots[0])

    values = list(fixed_score_inputs())
    values[1] = jnp.zeros((10, 128), jnp.uint8).at[:, 0].set(jnp.arange(1, 11, dtype=jnp.uint8))
    values[5] = jnp.zeros((1,), jnp.uint32)
    counts = jnp.array([[10], [5], [0], [7]], jnp.uint32)

    def score(chunk, generators, weights):
        return jnp.zeros((4, 1, 128), jnp.uint32).at[:, 0, 0].set(chunk[:, 0])

    def evaluate(prefetch, overlap=False):
        depth = module.make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120,
            move_count=2, parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
            dirty_trigger=1, stream3_batch_candidates=4, recv_slot_capacity=12,
            interpret=not overlap, score_batch_fn=score, inference_batch=4, stop_on_found=True,
            experimental_live_schedule=True, experimental_depth_stop=True,
            experimental_ring_slots=2, experimental_prefetch_score_groups=prefetch,
            experimental_tiled_transport=overlap, experimental_split_peer_transport=overlap,
            experimental_split_peer_score_overlap=overlap)
        def rank(count):
            args = list(values)
            args[6] = count
            result = depth(*args)
            return result.candidates.solved[0, :10], result.candidates.error[0, 0]
        return jax.device_get(jax.jit(jax.vmap(rank, axis_name='test_rank'))(counts))

    serial, prefetched = evaluate(False), evaluate(True)
    interleaved = evaluate(True, overlap=True)
    for expected, actual in zip(serial, prefetched, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for expected, actual in zip(serial, interleaved, strict=True):
        np.testing.assert_array_equal(actual, expected)
    observed, error = prefetched
    expected = np.zeros((4, 10), np.uint32)
    admitted = 4 if fail_ring == 1 else 10
    for rank, count in enumerate((10, 5, 0, 7)):
        expected[rank, :min(admitted, count)] = np.arange(1, min(admitted, count) + 1)
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(error, int(fail_ring >= 0))
