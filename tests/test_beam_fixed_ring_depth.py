"""Exercise complete depths that use the experimental whole S3 ring."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from test_beam_fixed_score_depth import fixed_score_inputs
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call


@pytest.mark.parametrize('grouped_model', [False, True])
@pytest.mark.parametrize('tiled_transport', [False, True])
@pytest.mark.parametrize('scatter', [False, True], ids=['sorted-hist', 'scatter-hist'])
def test_two_rank_whole_ring_materializes_unique_children(grouped_model, tiled_transport, scatter, capsys):
    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    values = list(fixed_score_inputs())
    central, generators = map(np.asarray, (values[3], values[2]))
    parent = central[generators[0]]
    # The same two parents enter different S2 slots. The center cannot be a
    # child, so all work proceeds through final selection and materialization.
    values[1] = jnp.asarray(np.stack((parent, parent)))
    values[3] = jnp.full_like(values[3], 255)
    values[5] = jnp.zeros_like(values[5])
    values[8] = values[8].at[0, 0].set(4)
    values[9] = jnp.zeros_like(values[9])
    values[10] = jnp.zeros((8, 256), jnp.uint32).at[6].set(0xffffffff)
    if grouped_model:
        from tpu_beam_search.beam_model_depth import make_model_score_depth_call
        from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Architecture, Stream1Weights

        arch = Stream1Architecture(STATE_LEN=120, STATE_STORAGE_LEN=128, NUM_CLASSES=5,
            HIDDEN1=4, HIDDEN2=4, RESIDUAL_COUNT=0, MOVE_COUNT=2)
        dense = lambda n, m: DenseWeights(jnp.zeros((n, m), jnp.bfloat16),
                                           jnp.zeros((m,), jnp.bfloat16))
        values[5] = Stream1Weights(dense(600, 4), dense(4, 4), (), dense(4, 2))

    state_specs = jax.tree.map(lambda _: part, values[0])
    final_specs = jax.tree.map(lambda _: part, values[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    common = dict(parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stream3_batch_candidates=4, recv_slot_capacity=4,
        experimental_ring_slots=2, experimental_tiled_transport=tiled_transport,
        experimental_scatter_histogram=scatter,
        interpret=pltpu.InterpretParams(detect_races=True))
    if grouped_model:
        run = make_model_score_depth_call(mesh, arch, **common, backend='reference',
            score_scale=1, score_max_q=7, inference_batch=3)
    else:
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2, **common)

    def local(*args):
        result = run(*jax.tree.map(lambda x: x[0], args))
        return jax.tree.map(lambda x: x[None], result)

    call = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=tuple(jax.tree.map(lambda _: part, values)),
        out_specs=result_specs, check_vma=False))
    sharded = list(jax.tree.map(lambda x: np.broadcast_to(np.asarray(x), (2, *x.shape)).copy(), values))
    sharded[6][1, 0] = 0  # An empty peer still participates in all collectives.
    attempt = jax.device_get(call(*sharded))
    assert not attempt.candidates.error.any()
    assert not attempt.final.error.any()
    assert not attempt.response_error.any()
    assert not attempt.history_error.any()
    np.testing.assert_array_equal(attempt.target_counts[0], attempt.target_counts[1])
    counts = attempt.target_counts[0]
    assert int(counts.sum()) == 2
    actual = {bytes(row) for rank, count in enumerate(counts)
              for row in attempt.final.frontier[rank, :int(count)]}
    expected = {bytes(parent[generator]) for generator in generators}
    assert len(expected) == 2 and actual == expected
    assert 'RACE DETECTED' not in capsys.readouterr().out


@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('tiled_transport', [False, True])
@pytest.mark.parametrize('prefetch', [False, True])
@pytest.mark.parametrize('scatter', [False, True], ids=['sorted-hist', 'scatter-hist'])
def test_whole_ring_depth_lowers_for_four_abstract_v5e(grouped, tiled_transport, prefetch, scatter):
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec

    if prefetch and not grouped:
        pytest.skip('score prefetch requires grouped model scores')
    values = list(fixed_score_inputs())
    values[10] = jnp.zeros((8, 256), jnp.uint32).at[6].set(0xffffffff)
    if grouped:
        values[5] = jnp.zeros((1,), jnp.uint32)

    def score(chunk, generators, weights):
        return jnp.broadcast_to(chunk[:, None, :1].astype(jnp.uint32),
                                (4 if prefetch else 3, 1, 128))
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, values[0])
    final_specs = jax.tree.map(lambda _: part, values[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    with jax.sharding.use_abstract_mesh(mesh):
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=4, recv_slot_capacity=12, stop_on_found=True,
            experimental_live_schedule=True, experimental_depth_stop=True,
            experimental_ring_slots=2, score_batch_fn=score if grouped else None,
            inference_batch=(4 if prefetch else 3) if grouped else None,
            experimental_tiled_transport=tiled_transport,
            experimental_prefetch_score_groups=prefetch,
            experimental_scatter_histogram=scatter)

        def local(*args):
            result = run(*jax.tree.map(lambda x: x[0], args))
            return jax.tree.map(lambda x: x[None], result)

        mapped = jax.shard_map(local, mesh=mesh,
            in_specs=(state_specs, *(part,) * (len(values) - 2), final_specs),
            out_specs=result_specs, check_vma=False)
        structs = jax.tree.map(lambda x: jax.ShapeDtypeStruct((4, *x.shape), x.dtype,
            sharding=NamedSharding(mesh, part)), values)
        ir = jax.jit(mapped).trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir


@pytest.mark.parametrize('bounded_live_loop', [False, True])
@pytest.mark.parametrize('s2_overlap', [False, True])
@pytest.mark.parametrize('overlap_local', [False, True])
def test_score_prefetch_with_split_peer_lowers_through_complete_ring_depth(bounded_live_loop, s2_overlap, overlap_local):
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec

    values = list(fixed_score_inputs())
    values[10] = jnp.zeros((8, 256), jnp.uint32).at[6].set(0xffffffff)
    values[5] = jnp.zeros((1,), jnp.uint32)
    def score(chunk, generators, weights):
        return jnp.broadcast_to(chunk[:, None, :1].astype(jnp.uint32), (4, 1, 128))
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, values[0])
    final_specs = jax.tree.map(lambda _: part, values[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    with jax.sharding.use_abstract_mesh(mesh):
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=4, recv_slot_capacity=12, stop_on_found=True,
            experimental_live_schedule=True, experimental_depth_stop=True,
            experimental_bounded_live_loop=bounded_live_loop,
            experimental_ring_slots=2, score_batch_fn=score, inference_batch=4,
            experimental_tiled_transport=True, experimental_prefetch_score_groups=True,
            experimental_split_peer_transport=True, experimental_split_peer_score_overlap=True,
            experimental_overlap_local_transport=overlap_local,
            experimental_independent_s2=s2_overlap, experimental_split_peer_s2_overlap=s2_overlap)
        def local(*args):
            result = run(*jax.tree.map(lambda x: x[0], args))
            return jax.tree.map(lambda x: x[None], result)
        mapped = jax.shard_map(local, mesh=mesh,
            in_specs=(state_specs, *(part,) * (len(values) - 2), final_specs),
            out_specs=result_specs, check_vma=False)
        structs = jax.tree.map(lambda x: jax.ShapeDtypeStruct((4, *x.shape), x.dtype,
            sharding=NamedSharding(mesh, part)), values)
        ir = jax.jit(mapped).trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'beam_split_peer_start' in ir and 'beam_split_peer_done' in ir
    assert 'optimization_barrier' in ir


def test_s2_peer_prefetch_requires_coordinated_error_stop():
    with pytest.raises(ValueError, match='coordinated error stop'):
        make_fixed_score_depth_call(None, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=4, experimental_depth_stop=True,
            experimental_ring_slots=2, score_batch_fn=lambda *args: None, inference_batch=4,
            experimental_tiled_transport=True, experimental_prefetch_score_groups=True,
            experimental_split_peer_transport=True, experimental_split_peer_score_overlap=False,
            experimental_independent_s2=True, experimental_split_peer_s2_overlap=True)


@pytest.mark.parametrize('independent_s4', [False, True])
def test_s4_during_split_peer_dma_lowers_through_complete_ring_depth(independent_s4):
    """Exercise the opt-in pair service in both ring and final drain graphs."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec

    values = list(fixed_score_inputs())
    streams = values[0].streams
    streams = streams._replace(
        a=jnp.repeat(streams.a, 2, axis=0), b=jnp.repeat(streams.b, 2, axis=0),
        controls=jnp.repeat(streams.controls, 2, axis=0),
        hist_a=jnp.tile(streams.hist_a, (2, 1)), hist_b=jnp.tile(streams.hist_b, (2, 1)))
    values[0] = values[0]._replace(streams=streams)
    values[10] = jnp.zeros((8, 256), jnp.uint32).at[6].set(0xffffffff)
    values[5] = jnp.zeros((1,), jnp.uint32)
    def score(chunk, generators, weights):
        return jnp.broadcast_to(chunk[:, None, :1].astype(jnp.uint32), (4, 1, 128))
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs = jax.tree.map(lambda _: part, values[0])
    final_specs = jax.tree.map(lambda _: part, values[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    with jax.sharding.use_abstract_mesh(mesh):
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=4, recv_slot_capacity=12, stop_on_found=True,
            experimental_live_schedule=True, experimental_depth_stop=True,
            experimental_ring_slots=2, score_batch_fn=score, inference_batch=4,
            experimental_tiled_transport=True, experimental_prefetch_score_groups=True,
            experimental_split_peer_transport=True, experimental_split_peer_score_overlap=True,
            experimental_overlap_local_transport=True, experimental_independent_s2=True,
            experimental_split_peer_s2_overlap=True, experimental_independent_s4=independent_s4,
            experimental_s4_during_peer_dma=True)
        def local(*args):
            result = run(*jax.tree.map(lambda x: x[0], args))
            return jax.tree.map(lambda x: x[None], result)
        mapped = jax.shard_map(local, mesh=mesh,
            in_specs=(state_specs, *(part,) * (len(values) - 2), final_specs),
            out_specs=result_specs, check_vma=False)
        structs = jax.tree.map(lambda x: jax.ShapeDtypeStruct((4, *x.shape), x.dtype,
            sharding=NamedSharding(mesh, part)), values)
        ir = jax.jit(mapped).trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'beam_split_peer_start' in ir and 'beam_split_peer_done' in ir
    assert 'beam_claim_s4_ready' in ir and 'beam_s4_pair_completed_job' in ir
    assert ir.count('beam_claim_s4_ready') >= 2


def test_independent_s4_requires_a_ring():
    with pytest.raises(ValueError, match='independent S4 requires an S3 ring'):
        make_fixed_score_depth_call(None, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=2, experimental_independent_s4=True)


def test_s4_during_peer_dma_requires_split_local_overlap_ring():
    with pytest.raises(ValueError, match='S4 during peer DMA requires'):
        make_fixed_score_depth_call(None, state_len=120, move_count=2, parent_batch=1,
            bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            stream3_batch_candidates=2, experimental_s4_during_peer_dma=True)
