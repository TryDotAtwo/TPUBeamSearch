"""Complete cross-rank FINAL with the Mosaic DMA interpreter on two CPU devices."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tpu_beam_search.beam_final_depth import make_final_depth_call
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states
from tpu_beam_search.beam_history import RankHistoryStore


@pytest.mark.parametrize('state_len,storage_width,kernel_width', [(120, 128, 128), (150, 160, 256)],
                         ids=['120-128-128', '150-160-256'])
def test_two_rank_final_relocates_winners_and_publishes_matching_history(
        state_len, storage_width, kernel_width):
    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 to run the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    state_specs = FinalMaterializationState(*(part,) * 7)
    depth = make_final_depth_call(mesh, state_len=state_len, move_count=2, return_threshold=True,
                                  interpret=pltpu.InterpretParams(detect_races=True))

    def local(*inputs):
        output = depth(*jax.tree.map(lambda x: x[0], inputs))
        return jax.tree.map(lambda x: x[None], output)

    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(*(part,) * 8, state_specs),
                                 out_specs=(state_specs, *(part,) * 6), check_vma=False))
    a = np.zeros((2, 1, 8, 128), np.uint32)
    b = np.zeros_like(a)
    # Columns are hash, parent, score, route. B wins hash 1 by full parent order.
    for rank, rows in enumerate(([(4, 1, 2, 1), (1, 1, 0, 0)],
                                 [(8, 0, 2, 1 << 8), (7, 1, 0, (1 << 16) | (1 << 8) | 1)])):
        for slot, row in enumerate(rows):
            a[rank, 0, [0, 4, 6, 7], slot] = row
    b[0, 0, [0, 4, 6, 7], 0] = 1, 0, 0, 1 << 16
    controls = np.zeros_like(a)
    controls[:, 0, 0, 0] = 2
    controls[0, 0, 1, 0] = 1
    beam = np.zeros((2, 2, 128), np.uint32)
    beam[:, 0, 0] = 3
    zero = np.zeros((2, 1, 128), np.uint32)
    parents = np.zeros((2, 2, kernel_width), np.uint8)
    parents[:, :, :state_len] = np.arange(4 * state_len).reshape(2, 2, state_len) % 251
    generators = np.broadcast_to(np.arange(kernel_width, dtype=np.int32), (2, 2, kernel_width)).copy()
    generators[:, 1, :3] = [2, 0, 1]
    initial = FinalMaterializationState(np.zeros((2, 128, storage_width), np.uint8),
        np.zeros((2, 1, 5, 128), np.uint32), zero, np.zeros((2, 2, 128), np.uint32),
        zero, np.zeros((2, 2, 128), np.uint32), zero)
    inputs = (a, b, controls, np.ones((2, 1), np.uint32), beam, zero, parents, generators, initial)
    print('Lowering two-rank FINAL', flush=True)
    lowered = call.lower(*inputs)
    print('Compiling two-rank FINAL', flush=True)
    executable = lowered.compile()
    print('Executing two-rank FINAL', flush=True)
    state, targets, keep, counts, re, he, cutoff = jax.device_get(executable(*inputs))
    print('Checking publication and replay', flush=True)
    assert not any(x.any() for x in (state.error, re, he))
    np.testing.assert_array_equal(targets, [[2, 1], [2, 1]])
    np.testing.assert_array_equal(keep[:, :, 0], [[3, 0], [3, 0]])
    np.testing.assert_array_equal(counts[:, :, :2], np.ones((2, 2, 2), np.uint32))
    np.testing.assert_array_equal(cutoff[:, 0], [2, 2])
    current = PublishedBeamDepth(0, tuple(map(jnp.asarray, parents[:, :, :storage_width])), (2, 2),
                                 RankHistoryStore(world_size=2))
    local_states = tuple(jax.tree.map(lambda x: jnp.asarray(x[rank]), state) for rank in range(2))
    published = commit_final_epoch_states(current, states_by_rank=local_states,
        target_counts=targets[0], move_count=2, interpret=True)
    assert published.depth == 1 and published.counts == (2, 1)
    # source, parent, packed route. Two history entries cross rank boundaries.
    expected = [[(1, 0, 1 << 16), (1, 1, (1 << 16) | (1 << 8) | 1)], [(0, 1, 1)]]
    for dest, entries in enumerate(expected):
        for slot, (source, parent, route) in enumerate(entries):
            entry = published.history.read_entry(rank=dest, layer=0, index=slot)
            assert (entry.parent_idx, entry.route_packed) == (parent, route)
            row = np.asarray(published.frontiers[dest][slot])
            assert row.shape == (storage_width,)
            expected_child = parents[source, parent, generators[source, route & 255, :state_len]]
            np.testing.assert_array_equal(row[:state_len], expected_child)
            # The embedded return index, including the non-aligned offset
            # 150 in the production layout, must never enter persistent state.
            np.testing.assert_array_equal(row[state_len:], np.zeros(storage_width - state_len, np.uint8))
        assert not np.asarray(published.frontiers[dest][len(entries):]).any()
