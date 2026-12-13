"""A whole depth must schedule complete S3 rings on every rank."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_beam_fixed_score_depth import fixed_score_inputs


def test_fixed_depth_groups_partial_rings_and_empty_ranks(monkeypatch):
    import tpu_beam_search.beam_fixed_score_depth as module
    import tpu_beam_search.beam_ring_candidate as ring_module

    monkeypatch.setattr(module, 'make_s5_request_call',
                        lambda mesh, **kw: lambda packet: jax.lax.pmax(packet, 'test_rank'))

    def ring_factory(mesh, **options):
        assert options['slot_count'] == 2

        def ring(state, parents, generators, central, zobrist, counts, scores,
                 bases, depth, beam, force, neutral, **tables):
            values = state.solved
            for slot in range(2):
                idx = bases[slot, 0].astype(jnp.int32)
                values = values.at[0, idx].set(counts[0, slot] + 1)
                values = values.at[1, idx].set(bases[slot, 0] + 1)
                values = values.at[2, idx].set(scores[slot, 0, 0] + 1)
            epoch = state.streams.epoch.at[0, 0].add(1)
            return state._replace(solved=values,
                streams=state.streams._replace(epoch=epoch)), jnp.zeros((1,), jnp.uint32)
        return ring

    monkeypatch.setattr(ring_module, 'make_ring_candidate_round_call', ring_factory)
    monkeypatch.setattr(module, 'make_s4_service_call', lambda mesh, **kw:
                        lambda pairs, epoch, slots: (pairs, epoch, jnp.zeros((1, 128), jnp.uint32), None))
    monkeypatch.setattr(module, 'make_final_depth_call', lambda mesh, **kw:
        lambda a, b, controls, threshold, beam, error, parents, generators, destination: (
            destination, jnp.zeros((4,), jnp.uint32), *(jnp.zeros((1, 128), jnp.uint32),) * 4,
            jnp.zeros((1,), jnp.uint32)))
    monkeypatch.setattr(module, '_resident_pairs', lambda streams, **kw: streams)
    monkeypatch.setattr(module, '_bank_arrays', lambda pairs, **kw: (pairs.a, pairs.b, pairs.controls))
    monkeypatch.setattr(module, '_pack_histograms', lambda pairs, **kw:
                        (pairs.hist_a, pairs.hist_b, pairs.hist_active))
    monkeypatch.setattr(module, 'capture_service_threshold', lambda slots, **kw: slots[0])
    args = list(fixed_score_inputs())
    # Three batches force one partly populated ring; rank 2 remains empty.
    args[1] = jnp.concatenate((args[1], args[1][:1]))
    args[5] = jnp.zeros((3, 1, 128), jnp.uint32).at[:, 0, 0].set(jnp.array([10, 11, 12], jnp.uint32))
    counts = jnp.array([[3], [1], [0], [2]], jnp.uint32)

    run = module.make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120,
        move_count=2, parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stream3_batch_candidates=4, recv_slot_capacity=4,
        interpret=True, experimental_live_schedule=True, experimental_ring_slots=2)

    def rank(count):
        values = list(args)
        values[6] = count
        result = run(*values)
        return result.candidates.streams.epoch[0, 0], result.candidates.solved[:3, :4]

    epochs, records = jax.device_get(jax.jit(jax.vmap(rank, axis_name='test_rank'))(counts))
    np.testing.assert_array_equal(epochs, [2, 2, 2, 2])
    np.testing.assert_array_equal(records[:, 0], [[2, 2, 2, 1], [2, 1, 1, 1],
                                                   [1, 1, 1, 1], [2, 2, 1, 1]])
    np.testing.assert_array_equal(records[:, 1], [[1, 2, 3, 4]] * 4)
    np.testing.assert_array_equal(records[:, 2], [[11, 12, 13, 1]] * 4)


@pytest.mark.parametrize('inference_batch', [1, 3, 4])
def test_ring_and_model_batches_have_independent_boundaries(monkeypatch, inference_batch):
    import tpu_beam_search.beam_fixed_score_depth as module
    import tpu_beam_search.beam_ring_candidate as ring_module

    monkeypatch.setattr(module, 'make_s5_request_call',
                        lambda mesh, **kw: lambda packet: jax.lax.pmax(packet, 'test_rank'))

    def ring_factory(mesh, **options):
        def ring(state, parents, generators, central, zobrist, counts, scores,
                 bases, depth, beam, force, neutral, **tables):
            records = state.solved
            for slot in range(2):
                idx = bases[slot, 0].astype(jnp.int32)
                records = records.at[0, idx].set(counts[0, slot] + 1)
                records = records.at[1, idx].set(scores[slot, 0, 0] + 1)
            epoch = state.streams.epoch.at[0, 0].add(1)
            return state._replace(solved=records,
                streams=state.streams._replace(epoch=epoch)), jnp.zeros((1,), jnp.uint32)
        return ring

    monkeypatch.setattr(ring_module, 'make_ring_candidate_round_call', ring_factory)
    monkeypatch.setattr(module, 'make_s4_service_call', lambda mesh, **kw:
                        lambda pairs, epoch, slots: (pairs, epoch, jnp.zeros((1, 128), jnp.uint32), None))
    monkeypatch.setattr(module, 'make_final_depth_call', lambda mesh, **kw:
        lambda a, b, controls, threshold, beam, error, parents, generators, destination: (
            destination, jnp.zeros((4,), jnp.uint32), *(jnp.zeros((1, 128), jnp.uint32),) * 4,
            jnp.zeros((1,), jnp.uint32)))
    monkeypatch.setattr(module, '_resident_pairs', lambda streams, **kw: streams)
    monkeypatch.setattr(module, '_bank_arrays', lambda pairs, **kw: (pairs.a, pairs.b, pairs.controls))
    monkeypatch.setattr(module, '_pack_histograms', lambda pairs, **kw:
                        (pairs.hist_a, pairs.hist_b, pairs.hist_active))
    monkeypatch.setattr(module, 'capture_service_threshold', lambda slots, **kw: slots[0])

    def score(chunk, generators, weights):
        return jnp.broadcast_to(chunk[:, None, :1].astype(jnp.uint32), (inference_batch, 1, 128))

    args = list(fixed_score_inputs())
    args[1] = jnp.tile(args[1][:1], (5, 1)).at[:, 0].set(jnp.arange(10, 15, dtype=jnp.uint8))
    args[5] = jnp.zeros((1,), jnp.uint32)  # Score callback input, not precomputed scores.
    counts = jnp.array([[5], [2], [0], [3]], jnp.uint32)
    run = module.make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120,
        move_count=2, parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stream3_batch_candidates=4, recv_slot_capacity=4,
        interpret=True, experimental_live_schedule=True, experimental_ring_slots=2,
        score_batch_fn=score, inference_batch=inference_batch)

    def rank(count):
        values = list(args)
        values[6] = count
        result = run(*values)
        return result.candidates.streams.epoch[0, 0], result.candidates.solved[:2, :6]

    epochs, records = jax.device_get(jax.jit(jax.vmap(rank, axis_name='test_rank'))(counts))
    np.testing.assert_array_equal(epochs, [3] * 4)
    np.testing.assert_array_equal(records[:, 0], [[2, 2, 2, 2, 2, 1], [2, 2, 1, 1, 1, 1],
                                                  [1, 1, 1, 1, 1, 1], [2, 2, 2, 1, 1, 1]])
    for rank, count in enumerate([5, 2, 0, 3]):
        np.testing.assert_array_equal(records[rank, 1, :count], np.arange(11, 11 + count))
    assert records[0, 1, 5] == 1  # Incomplete ring slot has no score.
    if inference_batch == 3:
        # A group crossing two rings is scored once, not once per ring.
        scored = []
        def instrumented(chunk, generators, weights):
            jax.debug.callback(lambda value: scored.append(int(value)), chunk[0, 0], ordered=True)
            return score(chunk, generators, weights)
        monkeypatch.setattr(module, 'make_s5_request_call', lambda mesh, **kw: lambda packet: packet)
        instrumented_run = module.make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120,
            move_count=2, parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
            dirty_trigger=1, stream3_batch_candidates=4, recv_slot_capacity=4,
            interpret=True, experimental_ring_slots=2, score_batch_fn=instrumented,
            inference_batch=inference_batch)
        def single(count):
            values = list(args)
            values[6] = count
            return instrumented_run(*values).candidates.solved
        evaluate = jax.jit(single)
        jax.block_until_ready(evaluate(jnp.array([5], jnp.uint32)))
        assert scored == [10, 13]
        scored.clear()
        jax.block_until_ready(evaluate(jnp.array([0], jnp.uint32)))
        assert scored == []


def test_ring_grouping_uses_real_model_score_order(monkeypatch):
    import tpu_beam_search.beam_fixed_score_depth as module
    import tpu_beam_search.beam_ring_candidate as ring_module
    from test_stream1_inference import tiny_architecture, tiny_weights
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call, prepare_model_score_batches

    monkeypatch.setattr(module, 'make_s5_request_call', lambda mesh, **kw: lambda packet: packet)

    def ring_factory(mesh, **options):
        def ring(state, parents, generators, central, zobrist, counts, scores,
                 bases, depth, beam, force, neutral, **tables):
            records = state.solved
            for slot in range(2):
                batch = (bases[slot, 0] // 2).astype(jnp.int32)
                for lane in range(6):
                    records = records.at[0, batch * 6 + lane].set(scores[slot, 0, lane])
            return state._replace(solved=records), jnp.zeros((1,), jnp.uint32)
        return ring

    monkeypatch.setattr(ring_module, 'make_ring_candidate_round_call', ring_factory)
    monkeypatch.setattr(module, 'make_s4_service_call', lambda mesh, **kw:
                        lambda pairs, epoch, slots: (pairs, epoch, jnp.zeros((1, 128), jnp.uint32), None))
    monkeypatch.setattr(module, 'make_final_depth_call', lambda mesh, **kw:
        lambda a, b, controls, threshold, beam, error, parents, generators, destination: (
            destination, jnp.zeros((4,), jnp.uint32), *(jnp.zeros((1, 128), jnp.uint32),) * 4,
            jnp.zeros((1,), jnp.uint32)))
    monkeypatch.setattr(module, '_resident_pairs', lambda streams, **kw: streams)
    monkeypatch.setattr(module, '_bank_arrays', lambda pairs, **kw: (pairs.a, pairs.b, pairs.controls))
    monkeypatch.setattr(module, '_pack_histograms', lambda pairs, **kw:
                        (pairs.hist_a, pairs.hist_b, pairs.hist_active))
    monkeypatch.setattr(module, 'capture_service_threshold', lambda slots, **kw: slots[0])
    arch, weights = tiny_architecture(), tiny_weights()
    parents = jnp.array([[0, 2, 0, 0], [2, 1, 0, 0], [1, 0, 0, 0], [1, 2, 0, 0],
                         [2, 0, 0, 0], [0, 1, 0, 0], [2, 2, 0, 0], [0, 0, 0, 0],
                         [1, 1, 0, 0], [2, 0, 0, 0]], jnp.uint8)
    generators = jnp.tile(jnp.arange(4, dtype=jnp.int32), (3, 1))
    expected = prepare_model_score_batches(parents, weights, arch, generators=generators,
        parent_batch=2, score_scale=1, score_max_q=300, backend='reference')
    args = list(fixed_score_inputs())
    args[1], args[2], args[3], args[5], args[6] = (
        parents, generators, jnp.zeros((4,), jnp.uint8), weights, jnp.array([10], jnp.uint32))
    run = make_model_score_depth_call(SimpleNamespace(size=4), arch, parent_batch=2,
        bins=301, period=1, clean_ready_threshold=120, dirty_trigger=1,
        stream3_batch_candidates=12, recv_slot_capacity=12, score_scale=1,
        score_max_q=300, backend='reference', inference_batch=6,
        experimental_ring_slots=2)
    actual = jax.jit(run)(*args).candidates.solved[0, :30].reshape((5, 6))
    np.testing.assert_array_equal(actual, expected[:, 0, :6])
