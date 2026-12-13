from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_sharded_final_depth_traces_rank_local_materialization_abi():
    from jax.sharding import Mesh
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs
    from tpu_beam_search.beam_final_depth import make_sharded_final_depth_call
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_runner import StreamRoundState

    ranks = len(jax.devices())
    mesh = Mesh(np.asarray(jax.devices()), ('core',))

    def ranked(shape, dtype=jnp.uint32):
        return jax.ShapeDtypeStruct((ranks,) + shape, dtype)

    stream_state = StreamRoundState(
        ranked((1, 8, 256)), ranked((1, 8, 256)), ranked((1, 8, 128)),
        ranked((2, 128)), ranked((2, 128)), ranked((1, 128)),
        ranked((4, 128)), ranked((2, 128)), ranked((2, 128)),
        ranked((1, 128)))
    candidate_state = CandidateRoundState(
        stream_state, ranked((10, 128)), ranked((4, 128)),
        ranked((1, 128)), ranked((1, 128)))

    def flush(state, beam):
        del beam
        return state, jnp.zeros((1, 128), jnp.uint32)

    stream_round = SimpleNamespace(flush_final_threshold=flush)
    final_state = FinalMaterializationState(
        ranked((128, 160), jnp.uint8), ranked((1, 5, 128)),
        ranked((1, 128)), ranked((2, 128)), ranked((1, 128)),
        ranked((2, 128)), ranked((1, 128)))
    call = make_sharded_final_depth_call(
        mesh, stream_round, state_specs=candidate_round_state_specs(),
        state_len=150, move_count=30)
    outputs = jax.eval_shape(
        call,
        candidate_state.streams,
        candidate_state.error,
        jax.ShapeDtypeStruct((2, 128), jnp.uint32),
        ranked((128, 160), jnp.uint8),
        jax.ShapeDtypeStruct((30, 160), jnp.int32),
        final_state)

    (result, target_counts, keep, counts, response_error, history_error,
     selection_error, delivery_error, exact_threshold, prior_error, flush_error,
     response_control, history_control) = outputs
    assert result.frontier.shape == (ranks, 128, 160)
    assert result.history.shape == (ranks, 1, 5, 128)
    assert target_counts.shape == (ranks,)
    assert keep.shape == (2, 128)
    assert counts.shape == (2, 128)
    assert response_error.shape == (ranks, 1, 128)
    assert history_error.shape == (ranks, 1, 128)
    assert selection_error.shape == (ranks, 1, 128)
    assert delivery_error.shape == (ranks, 1, 128)
    assert exact_threshold.shape == (ranks,)
    assert prior_error.shape == (ranks, 1, 128)
    assert flush_error.shape == (ranks, 1, 128)
    assert response_control.shape == (ranks, 2, 128)
    assert history_control.shape == (ranks, 2, 128)


@pytest.mark.parametrize("balanced", [True, False])
def test_sharded_birth_placement_publishes_exact_frontier_and_history(balanced, monkeypatch):
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search import beam_depth_driver, beam_final_depth, beam_final_materialization_round
    from tpu_beam_search.beam_candidate_round import CandidateRoundState
    from tpu_beam_search.beam_final_freeze import make_final_freeze_call
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore
    from tpu_beam_search.beam_runner import StreamRoundState
    from tpu_beam_search.beam_types import pack_candidates

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires two rank-local devices")
    mesh = Mesh(np.asarray(devices[:2], dtype=object), ("core",))
    sharding = NamedSharding(mesh, P("core"))

    def ranked(value):
        return jax.device_put(value, sharding)

    # Three below the cutoff on owner 0, three ties on owner 1. K=5 excludes
    # the last tie. The final owner-1 row has birth-1 before birth-0, so its
    # target indices distinguish original ordinal from birth-major order.
    births = [0, int(balanced), 0, 1, 0, 1]
    parent_ids = [0, 1, 2, 3, 4, 0]
    moves = [0, 0, 1, 1, 0, 0]
    routes = [(birth << 16) | ((i // 3) << 8) | move
              for i, (birth, move) in enumerate(zip(births, moves, strict=True))]
    capacity = 256
    banks = np.stack([
        pack_candidates(hashes, parent_ids[first:first + 3], keys,
                        routes[first:first + 3], capacity=capacity)[None]
        for hashes, first, keys in [([1, 2, 3], 0, [4, 4, 4]),
                                    ([4, 5, 6], 3, [5, 5, 5])]
    ])
    controls = np.zeros((2, 1, 8, 128), np.uint32)
    controls[:, 0, 0, 0] = 3
    if not balanced:
        # One rank alone exceeds the compact input span. The extra rows
        # are above the active cutoff, so both shapes must pick the same K.
        banks[0, 0, 0, 3:131] = np.arange(7, 135, dtype=np.uint32)
        banks[0, 0, 6, 3:131] = 6
        controls[0, 0, 0, 0] = 131
    pair = ranked(np.zeros((2, 2, 128), np.uint32))
    zero = ranked(np.zeros((2, 1, 128), np.uint32))
    threshold = pair.at[:, :, 0].set(jnp.array([5, 1], jnp.uint32))
    streams = StreamRoundState(
        ranked(banks), ranked(np.zeros_like(banks)), ranked(controls),
        pair, pair, zero, ranked(np.zeros((2, 4, 128), np.uint32)),
        threshold, pair, zero)

    parents = np.zeros((2, 128, 160), np.uint8)
    for rank in range(2):
        for slot in range(5):
            parents[rank, slot, :150] = np.arange(150) + 53 * rank + 9 * slot
    generators = np.tile(np.arange(256, dtype=np.int32), (2, 1))
    generators[1, :150] = np.roll(generators[1, :150], 1)
    scratch = FinalMaterializationState(
        ranked(np.zeros((2, 128, 160), np.uint8)),
        ranked(np.zeros((2, 1, 5, 128), np.uint32)), zero, pair, zero, pair, zero)
    beam = np.zeros((2, 128), np.uint32)
    beam[0, 0] = 5
    interpret = pltpu.InterpretParams(detect_races=True)
    freeze = make_final_freeze_call(mesh, bins=16, interpret=interpret)
    monkeypatch.setattr(beam_final_depth, '_COMPACT_FINAL_BANK_SPAN', 128)
    stream_round = SimpleNamespace(freeze_final_resident=freeze)
    final_options = dict(
        state_specs=candidate_round_state_specs(), state_len=150, move_count=2,
        max_beam_count=5, final_birth_placement=True, interpret=interpret)
    full_metadata = beam_final_depth.make_sharded_final_depth_call(
        mesh, stream_round, **final_options, compact_delivery_metadata=False)
    parent_array = ranked(parents)
    inputs = streams, zero, beam, parent_array, generators, scratch
    # Compile and run the original final path before forcing the wide shapes.
    reference = jax.block_until_ready(full_metadata(*inputs))
    if not balanced:
        # Exercise split and indexed delivery with the same tie/route and fatal oracle.
        monkeypatch.setattr(beam_final_depth, '_FUSED_FINAL_SELECTION_LIMIT', 64)
        monkeypatch.setattr(beam_final_materialization_round, '_ROW_DMA_FRONTIER_LIMIT', 64)
        def reject_full_parent_expand(*args, **kwargs):
            raise AssertionError("indexed final must pad only the bounded staged parents")

        monkeypatch.setattr(beam_final_depth, 'pallas_expand_state_rows', reject_full_parent_expand)
    final = beam_final_depth.make_sharded_final_depth_call(mesh, stream_round, **final_options)
    current = PublishedBeamDepth(
        0, tuple(shard.data[0] for shard in parent_array.addressable_shards),
        (5, 5), RankHistoryStore(world_size=2))
    if balanced:
        outputs = jax.block_until_ready(final(*inputs))
        published = final.publish(current, outputs)
    else:
        names = ('a', 'b', 'hist_a', 'hist_b')
        buffers = {name: jnp.copy(getattr(streams, name)) for name in names}
        owned = streams._replace(**buffers)
        template = CandidateRoundState(streams, ranked(np.zeros((2, 10, 128), np.uint32)),
                                       ranked(np.zeros((2, 4, 128), np.uint32)), zero, zero)
        initial = beam_depth_driver.initialize_candidate_round_state(
            template, defer_stream_scratch=True)
        assert isinstance(initial.streams.a, jax.ShapeDtypeStruct)

        def drain(calls, pool, state, *_args, **_kwargs):
            assert isinstance(state.streams.a, jax.Array)
            return state._replace(streams=owned), ()

        reset_final = beam_depth_driver.reset_final_materialization_state

        def allocate_final(value):
            assert all(buffer.is_deleted() for buffer in buffers.values())
            return reset_final(value)

        actual_publish = final.publish
        published_outputs = []

        def publish(old, result):
            published_outputs.append(result)
            return actual_publish(old, result)

        monkeypatch.setattr(beam_depth_driver, 'run_sharded_frontier_depth', drain)
        monkeypatch.setattr(beam_depth_driver, 'reset_final_materialization_state', allocate_final)
        final.publish = publish
        result = beam_depth_driver.run_sharded_beam_depth(
            current, SimpleNamespace(world_size=2, mesh=mesh), SimpleNamespace(rank_count=2),
            initial, final, scratch, None, generators, None, None,
            beam=beam, force=None, neutral=None, parents_per_slot=128, slot_count=1)
        published = result.published
        outputs, = published_outputs
        assert result.round_state.solved is initial.solved
        assert isinstance(result.round_state.streams.a, jax.ShapeDtypeStruct)
        np.testing.assert_array_equal(current.frontiers[0], parents[0])
    jax.tree.map(np.testing.assert_array_equal, outputs, reference)
    np.testing.assert_array_equal(outputs[1], [3, 2])
    assert not np.asarray(outputs[0].error).any()
    assert published.depth == 1 and published.counts == (3, 2)
    expected_order = ([0, 2, 4], [1, 3]) if balanced else ([0, 1, 2], [3, 4])
    moved = 0
    for target, selected in enumerate(expected_order):
        for slot, i in enumerate(selected):
            expected = parents[births[i], parent_ids[i], generators[moves[i], :150]]
            np.testing.assert_array_equal(published.frontiers[target][slot, :150], expected)
            assert published.history.read_entry(target, 0, slot) == HistoryEntry(
                parent_ids[i], routes[i])
            moved += births[i] != target
    assert moved == (0 if balanced else 1)

    if not balanced:
        # A single invalid live bank must suppress delivery on both ranks.
        invalid_controls = streams.controls.at[1, 0, 0, 0].set(capacity + 1)
        invalid_inputs = (streams._replace(controls=invalid_controls), *inputs[1:])
        rejected = jax.block_until_ready(final(*invalid_inputs))
        rejected_reference = jax.block_until_ready(full_metadata(*invalid_inputs))
        jax.tree.map(np.testing.assert_array_equal, rejected, rejected_reference)
        np.testing.assert_array_equal(rejected[0].error[:, 0, 0], [1, 1])
        np.testing.assert_array_equal(rejected[1], [0, 0])
        np.testing.assert_array_equal(rejected[0].frontier, scratch.frontier)
        np.testing.assert_array_equal(rejected[0].history, scratch.history)
