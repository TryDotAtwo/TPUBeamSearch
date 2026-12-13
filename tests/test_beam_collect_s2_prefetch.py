"""Collect-mode S2 speculation must respect a rank-common fatal boundary."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_beam_fixed_score_depth import fixed_score_inputs


@pytest.mark.parametrize(('failure_ring', 'ready_rings'),
                         [(-1, 1), (1, 1), (-1, 3), (1, 3)])
def test_collect_prefetch_continues_after_hits_but_never_after_common_error(
        monkeypatch, failure_ring, ready_rings):
    """A rejected S3 ring leaves stale speculative payload; it must not be admitted."""
    import tpu_beam_search.beam_fixed_score_depth as depth
    import tpu_beam_search.beam_ring_candidate as ring
    import tpu_beam_search.beam_stream2_batch as stream2

    def agreement(mesh, **options):
        return lambda packet: jax.lax.pmax(packet, 'test_rank')

    def candidate_factory(mesh, **options):
        assert options['stop_on_found'] is False

        def candidate(state, parents, generators, central, zobrist, counts, scores,
                      bases, depth_value, beam, force, neutral, *, work_fn,
                      work_value, prebuilt_batches, **tables):
            index = bases[0, 0] // jnp.uint32(2)
            # The fake producer embeds the parent offset, making stale reuse visible.
            seen = state.solved.at[0, index].set(prebuilt_batches[0])
            local_error = (jnp.uint32(0) if failure_ring < 0 else
                           ((index == jnp.uint32(failure_ring)) &
                            (jax.lax.axis_index('test_rank') == 2)).astype(jnp.uint32))
            common_error = jax.lax.pmax(local_error, 'test_rank')
            error = state.error.at[0, 0].max(common_error)
            # A hit/stop alone cannot interrupt collection of later rings.
            stop = state.stop.at[0, 0].set(jnp.uint32(1))
            output = state._replace(solved=seen, error=error, stop=stop)
            # A denied reservation returns the old cache without running work_fn.
            next_work = jax.lax.cond(common_error != 0, lambda _: work_value,
                                      lambda _: work_fn(work_value), None)
            return output, jnp.zeros((1,), jnp.uint32), next_work
        return candidate

    def batch(parents, generators, central, zobrist, counts, scores, bases, payload, **options):
        return bases[0] + jnp.uint32(1)

    def drain_factory(mesh, **options):
        return lambda pairs, epoch, slots: (pairs, epoch, jnp.zeros((1, 128), jnp.uint32), None)

    def final_factory(mesh, **options):
        return lambda a, b, controls, threshold, beam, error, parents, generators, destination, **kw: (
            destination, jnp.zeros((4,), jnp.uint32), *(jnp.zeros((1, 128), jnp.uint32),) * 4,
            jnp.zeros((1,), jnp.uint32))

    monkeypatch.setattr(depth, 'make_s5_request_call', agreement)
    monkeypatch.setattr(ring, 'make_ring_candidate_round_call', candidate_factory)
    monkeypatch.setattr(stream2, 'pallas_stream2_batch', batch)
    monkeypatch.setattr(depth, 'make_s4_service_call', drain_factory)
    monkeypatch.setattr(depth, 'make_final_depth_call', final_factory)
    monkeypatch.setattr(depth, '_resident_pairs', lambda streams, **kw: streams)
    monkeypatch.setattr(depth, '_bank_arrays', lambda pairs, **kw: (pairs.a, pairs.b, pairs.controls))
    monkeypatch.setattr(depth, '_pack_histograms', lambda pairs, **kw:
                        (pairs.hist_a, pairs.hist_b, pairs.hist_active))
    monkeypatch.setattr(depth, 'capture_service_threshold', lambda slots, **kw: slots[0])

    inputs = list(fixed_score_inputs())
    inputs[1] = jnp.tile(inputs[1], (4, 1))
    counts = jnp.asarray([8, 5, 0, 7], jnp.uint32)[:, None]

    def score(chunk, generators, weights):
        return jnp.zeros((4, 1, 128), jnp.uint32).at[:, 0, 0].set(chunk[:, 0])

    call = depth.make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120,
        move_count=2, parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stream3_batch_candidates=4, recv_slot_capacity=8,
        score_batch_fn=score, inference_batch=4, stop_on_found=False,
        experimental_depth_stop=False, experimental_ring_slots=2,
        experimental_tiled_transport=True, experimental_split_peer_transport=True,
        experimental_prefetch_score_groups=True, experimental_split_peer_score_overlap=True,
        experimental_independent_s2=True, experimental_split_peer_s2_overlap=True,
        experimental_s2_ready_rings=ready_rings,
        experimental_live_schedule=True)

    def rank(count):
        args = list(inputs)
        args[6] = count
        attempt = call(*args)
        return attempt.candidates.solved[0, :4], attempt.candidates.error[0, 0]

    seen, errors = map(np.asarray, jax.jit(jax.vmap(rank, axis_name='test_rank'))(counts))
    expected = [1, 3, 5, 7] if failure_ring < 0 else [1, 3, 0, 0]
    np.testing.assert_array_equal(seen, np.broadcast_to(expected, (4, 4)))
    np.testing.assert_array_equal(errors, [int(failure_ring >= 0)] * 4)


@pytest.mark.parametrize(('shards', 'ready_rings'), [(1, 1), (4, 3)])
def test_collect_s2_prefetch_abstractly_lowers_for_four_v5e(shards, ready_rings):
    """Trace real collect stages and split peer operations, without running TPU code."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call

    inputs = list(fixed_score_inputs())
    inputs[1] = jnp.tile(inputs[1], (4, 1))
    inputs[10] = jnp.zeros((8, 256), jnp.uint32).at[6].set(jnp.uint32(0xffffffff))
    if shards == 4:
        stream = inputs[0].streams
        stream = stream._replace(a=jnp.tile(stream.a, (4, 1, 1)),
            b=jnp.tile(stream.b, (4, 1, 1)), controls=jnp.tile(stream.controls, (4, 1, 1)),
            hist_a=jnp.tile(stream.hist_a, (4, 1)), hist_b=jnp.tile(stream.hist_b, (4, 1)))
        inputs[0] = inputs[0]._replace(streams=stream)
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, inputs[0])
    final_specs = jax.tree.map(lambda _: part, inputs[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)

    def score(chunk, generators, weights):
        return jnp.zeros((4, 1, 128), jnp.uint32)

    with jax.sharding.use_abstract_mesh(mesh):
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=4, recv_slot_capacity=8, score_batch_fn=score,
            inference_batch=4, stop_on_found=False, experimental_depth_stop=False,
            experimental_live_schedule=True, experimental_bounded_live_loop=True,
            experimental_ring_slots=2, experimental_tiled_transport=True,
            experimental_split_peer_transport=True, experimental_prefetch_score_groups=True,
            experimental_split_peer_score_overlap=True, experimental_independent_s2=True,
            experimental_split_peer_s2_overlap=True,
            experimental_s2_ready_rings=ready_rings)

        def local(*values):
            return jax.tree.map(lambda value: value[None], run(*jax.tree.map(lambda value: value[0], values)))

        mapped = jax.shard_map(local, mesh=mesh,
            in_specs=(state_specs, *(part,) * (len(inputs) - 2), final_specs),
            out_specs=result_specs, check_vma=False)
        structs = jax.tree.map(lambda value: jax.ShapeDtypeStruct((4, *value.shape), value.dtype,
            sharding=NamedSharding(mesh, part)), inputs)
        ir = jax.jit(mapped).trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir and 'stablehlo.while' in ir
